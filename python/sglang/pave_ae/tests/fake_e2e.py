"""End-to-end test of the real backend without GPUs or models.

Two node agents on this machine stand in for the two nodes; workers run in fake mode (same control protocol,
data plane, prefetch, evacuation, pause/resume and PE abort/re-prefill; tiny tensors; stage times = the profile
prediction divided by --speed); the engine runs on a wall clock --speed times faster.

Checks for every finished request:
  video   the fake decode's SHA-256 equals that of an uninterrupted request (noise from the seed, 50 steps), so a
          DiT request paused and resumed elsewhere carried its latents and solver state exactly
  tokens  the PE output ids equal greedy generation without interruption, so abort + re-prefill asked for exactly
          the remaining tokens and continued the same sequence
plus no worker errors, and the run's SLO attainment next to the simulator's (close, not equal: wall-clock jitter).

PYTHONPATH=<dir with a pave_ae link> python -m pave_ae.tests.fake_e2e --cases HY_W21:pave:1.2 --speed 20
Several CPU TE replicas: rebase a copy of the inputs with --cpu-te-min N, point PAVE_AE_INPUTS at it and pass
--te-slots N (the slots alternate between the two nodes; the check reports how many TE workers served jobs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .. import PACKAGE_DIR
from ..backends.real import input_ids
from ..experiment import load_requests
from ..runner import run_name, run_one, shutdown_workers
from .fake_pe import next_token


def expected_video(seed: int) -> str:
    import torch
    g = torch.Generator().manual_seed(int(seed))
    lat = torch.randn([1, 16, 4, 8, 8], generator=g)
    for i in range(50):
        lat = lat + (i + 1) * 1e-3
    return hashlib.sha256(lat.contiguous().numpy().tobytes()).hexdigest()


def expected_tokens(prompt_seed: int, rid: int, n_in: int, n_out: int) -> str:
    ids = input_ids(prompt_seed, rid, n_in)
    out: list[int] = []
    for _ in range(n_out):
        out.append(next_token(ids + out))
    return hashlib.sha256(json.dumps(out).encode()).hexdigest()


def cluster_for(speed: float, shim: str, workdir: Path) -> dict:
    return {
        "name": "fake-local", "orchestrator_host": "127.0.0.1", "orchestrator_port": 7290,
        "nodes": {"a100_80g-01": {"host": "127.0.0.1", "agent_port": 7101},
                  "h100-01": {"host": "127.0.0.1", "agent_port": 7102}},
        "node_alias": {"a100_40g-01": "a100_80g-01"}, "cpu_te_node": "h100-01",
        "python": sys.executable, "module_prefix": "pave_ae", "env": {"PYTHONPATH": shim, "OMP_NUM_THREADS": "1"},
        "models": {k: {"path": f"/fake/{k}"} for k in ("pe7b", "qwen2.5-14b", "wan2.1-t2v-1.3b", "wan2.2-ti2v-5b")},
        "video": {"W21": {"height": 480, "width": 832, "num_frames": 81, "num_inference_steps": 50, "fps": 16},
                  "W22": {"height": 704, "width": 1280, "num_frames": 121, "num_inference_steps": 50, "fps": 24}},
        "fake_speed": speed, "weights_in_shm": False, "transport": "tcp", "pool_mb": 64, "regen_noise": True,
        "cache_const": True, "save_samples": 0, "sample_dir": str(workdir / "samples"),
        "agent_log_dir": str(workdir / "agent"), "gpu_sample_ms": 0, "ready_timeout_s": 600, "kill_grace_s": 2.0,
        "prompt_seed": 0,
    }


def check_run(run_dir: Path, pipeline: str, rate: float, seed: int, prompt_seed: int) -> dict:
    req = load_requests(pipeline, rate, seed)
    rows = {r[0]: r for r in req.plan.rows}
    videos, tokens, kinds, te_workers = {}, {}, {}, {}
    for line in open(run_dir / "backend" / "jobs.jsonl"):
        rec = json.loads(line)
        kinds[rec["kind"]] = kinds.get(rec["kind"], 0) + 1
        if rec["kind"] == "job" and rec.get("stage") == "TE":
            te_workers[rec["worker"]] = te_workers.get(rec["worker"], 0) + 1
        if rec["kind"] == "video" and isinstance(rec["request"], int):
            videos[rec["request"]] = rec["sha256"]
        elif rec["kind"] == "pe_tokens":
            tokens[rec["request"]] = rec["sha256"]
    bad_v = [r for r, h in videos.items() if h != expected_video(r)]
    bad_t = [r for r, h in tokens.items() if h != expected_tokens(prompt_seed, r, rows[r][2], rows[r][3])]
    summ = json.loads((run_dir / ("summary.json" if (run_dir / "summary.json").exists() else "summary_failed.json")).read_text())
    man = json.loads((run_dir / "run.json").read_text())
    bm = man.get("backend_manifest") or {}
    return {"videos_checked": len(videos), "videos_wrong": bad_v[:10], "tokens_checked": len(tokens), "tokens_wrong": bad_t[:10],
            "attain": summ.get("attain_main"), "sim_attain": (summ.get("sim") or {}).get("attain_main"),
            "flips": summ.get("flips"), "stop": summ.get("stop_reason"), "error": man.get("error"),
            "counts": bm.get("counts"), "moves": bm.get("moves"), "log_kinds": kinds, "te_jobs_by_worker": te_workers, "late_ms_max": (man.get("loop_stats") or {}).get("late_ns_max", 0) / 1e6}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=["HY_W21:pave:1.2"])
    ap.add_argument("--speed", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--workdir", default="/tmp/pave_fake")
    ap.add_argument("--te-slots", type=int, default=1, help="CPU TE slots (te_workers), alternating between the nodes")
    ap.add_argument("--gpu-map", action="append", default=[], help="node=4,5,6,7: physical GPUs for that node's logical GPUs")
    ap.add_argument("--sp-smoke", default="", help="e.g. 2,4: first run smoke.py's sp step (n-GPU DiT+VAE worker: "
                                                   "full request, warm-up, VAE during a DiT, pause/resume) for each width, "
                                                   "and once its overlap step (one-GPU worker)")
    a = ap.parse_args(argv)
    work = Path(a.workdir)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    shim = os.environ.get("PYTHONPATH", "").split(":")[0] or str(Path(PACKAGE_DIR).parent)
    cluster = cluster_for(a.speed, shim, work)
    for spec in a.gpu_map:
        node, ids = spec.split("=", 1)
        cluster["nodes"][node]["gpu_map"] = [int(x) for x in ids.split(",")]
    if a.te_slots > 1:
        names = list(cluster["nodes"])
        cluster.pop("cpu_te_node")
        cluster["te_workers"] = [{"node": names[(i + 1) % len(names)], "cpus": None, "threads": 1} for i in range(a.te_slots)]
    (work / "cluster.json").write_text(json.dumps(cluster, indent=1))
    env = dict(os.environ, PYTHONPATH=shim)
    agents = [subprocess.Popen([sys.executable, "-m", "pave_ae.agent", "--port", str(n["agent_port"]),
                                "--log-dir", str(work / "agent" / name)], env=env,
                               stdout=open(work / f"agent_{name}.log", "w"), stderr=subprocess.STDOUT)
              for name, n in cluster["nodes"].items()]
    time.sleep(2)
    results = {}
    try:
        for i, n in enumerate(int(x) for x in a.sp_smoke.split(",") if x):
            t0 = time.time()
            steps = "overlap,sp" if i == 0 else "sp"          # the one-GPU overlap measurement once
            r = subprocess.run([sys.executable, "-m", "pave_ae.smoke", "--cluster", str(work / "cluster.json"), "--pipeline",
                                "HY_W21", "--steps", steps, "--node0", "a100_80g-01", "--sp-gpus", ",".join(map(str, range(n))),
                                "--out", str(work / f"smoke_sp{n}")], env=env, timeout=900, capture_output=True, text=True)
            ok = r.returncode == 0 and "sp ok" in r.stdout and ("overlap {" in r.stdout or i > 0)
            results[f"sp_smoke_{n}"] = {"ok": ok, "error": None if ok else (r.stdout[-3000:] + r.stderr[-3000:]),
                                        "videos_wrong": [], "tokens_wrong": []}
            print(f"{'OK  ' if ok else 'FAIL'} sp smoke, {n} GPUs, {time.time() - t0:.0f}s", flush=True)
            for line in r.stdout.splitlines():
                if line.startswith(("sp ", "overlap")):
                    print("     " + line[:400], flush=True)
            if not ok:
                print(results[f"sp_smoke_{n}"]["error"], flush=True)
        for case in a.cases:
            pipeline, policy, rate = case.split(":")
            t0 = time.time()
            try:
                run_one(pipeline, policy, float(rate), a.seed, work / "runs", "real", f"scaled:{a.speed}", cluster, force=True)
            except Exception as exc:
                print(f"{case}: run raised {exc!r}", flush=True)
            res = check_run(work / "runs" / run_name(pipeline, policy, float(rate), a.seed), pipeline, float(rate), a.seed, 0)
            res["wall_s"] = time.time() - t0
            results[case] = res
            ok = not res["videos_wrong"] and not res["tokens_wrong"] and not res["error"] and res["videos_checked"] > 0
            print(f"{'OK  ' if ok else 'FAIL'} {case}: videos {res['videos_checked']} wrong {len(res['videos_wrong'])}, "
                  f"tokens {res['tokens_checked']} wrong {len(res['tokens_wrong'])}, attain {res['attain']} (sim {res['sim_attain']}), "
                  f"flips {res['flips']}, stop {res['stop']}, wall {res['wall_s']:.0f}s", flush=True)
            print("     counts", res["counts"], "moves", res["moves"], "TE jobs by worker", res["te_jobs_by_worker"], flush=True)
            if res["error"]:
                print("     error:", res["error"][-1500:], flush=True)
    finally:
        shutdown_workers()
        for p in agents:
            p.terminate()
    (work / "fake_e2e_results.json").write_text(json.dumps(results, indent=1, default=str))
    return 0 if all(not r["videos_wrong"] and not r["tokens_wrong"] and not r["error"] for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
