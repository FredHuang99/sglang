"""Re-profile a cluster through the experiment's own workers and write a profile overlay for the simulator.

python -m sglang.pave_ae.profile_tool --cluster cluster.json --pipeline HY_W21 --out inputs_5090 \
    --hardware a100_80g=nodeA --hardware h100=nodeB [--reps 2] [--quick]

Measured as the live engine sees them (orchestrator clock: request sent -> tokens / result received):
  PE   TTFT and TPOT on the existing profile grid (input x output keys), for TP1 and TP2 workers
  DiT  one full 50-step denoise on a single-GPU worker;  VAE  one decode;  TE  one CPU encode
  startup of a PE worker (per width) and of a diffusion worker: agent spawn -> serving
The output is a copy of the inputs directory whose profiles.json has these tables replaced for each listed hardware
name (allocations, ladders and menus are unchanged), re-checksummed. Point PAVE_AE_INPUTS at it to get the
simulator's prediction for this cluster; requests_gen --c0-from-profiles then gives the matching request rates.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import time
from pathlib import Path

from . import INPUTS_DIR
from .backends.real import RealBackend, input_ids
from .clock import RealClock

from pave_ilp.profiles import digest  # noqa: E402
from pave_sim.osdi.run import PIPELINES  # noqa: E402

GEN_PREFIX = {"wan2.1-t2v-1.3b": "wan21_t2v_1_3b", "wan2.2-ti2v-5b": "wan22_ti2v_5b"}
PE_PREFIX = {"pe7b": "pe7b", "qwen2.5-14b": "qwen25_14b"}


async def measure_pe(be: RealBackend, w, inp: int, out: int) -> tuple[float, float]:
    body = {"input_ids": input_ids(12345, inp * 100000 + out, inp), "stream": True,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": out, "min_new_tokens": out, "ignore_eos": True}}
    t0 = time.perf_counter()
    first = last = None
    got = 0
    async with be.http.post(w.url + "/generate", json=body) as r:
        async for line in r.content:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            c = int(json.loads(line[5:]).get("meta_info", {}).get("completion_tokens", got))
            if c > got:
                now = time.perf_counter()
                first = first or now
                last, got = now, c
    if got != out:
        raise RuntimeError(f"PE returned {got} of {out} tokens")
    return (first - t0) * 1000, ((last - first) / (out - 1) * 1000) if out > 1 else 0.0


def raw_of(node, gpus, template, width, stages):
    return {"id": f"{node}:prof:{template}", "node": node, "gpu_ids": list(gpus), "hardware": "profile", "template": template,
            "bundle_size": width, "stages": {s: {} for s in stages}}


async def profile(a, cluster):
    P = PIPELINES[a.pipeline]
    out_dir = Path(a.out)
    be = RealBackend(RealClock(), cluster, out_dir / "_profile_backend", a.pipeline)
    await be._infra()
    be.wall_t0 = time.time()
    measured: dict = {"pipeline": a.pipeline, "hardware": {}, "started": time.time()}
    src = json.loads((Path(INPUTS_DIR) / P["ilp"] / "profiles.json").read_text())
    values = src["values"]
    pe_pre = PE_PREFIX[P["pe_model"]]
    gen_pre = GEN_PREFIX[P["generator"]]
    ref_hw = "a100_80g" if P["pe_model"] == "pe7b" else "a100_40g"
    grid = values[f"{pe_pre}_{ref_hw}_nvlink_ttft_ms"]
    points = [(int(i), int(o)) for i, outs in grid.items() for o in outs]
    if a.quick:
        points = [p for p in points if p[0] <= 512]
    for hw, node in a.hardware:
        m = {"node": node, "pe": {}, "pe_startup_ms": {}}
        for width in a.widths:
            w = be._new_handle(raw_of(node, range(width), f"PE_TP{width}_Only", width, ["PE"]))
            rec = await be._launch(w)
            m["pe_startup_ms"][width] = rec["startup_s"] * 1000
            for inp, out in points:
                reps = [await measure_pe(be, w, inp, out) for _ in range(a.reps)]
                m["pe"][f"{inp},{out},{width}"] = (statistics.mean(r[0] for r in reps), statistics.mean(r[1] for r in reps))
                print(f"{hw} PE TP{width} in={inp} out={out} ttft={m['pe'][f'{inp},{out},{width}'][0]:.1f}ms "
                      f"tpot={m['pe'][f'{inp},{out},{width}'][1]:.2f}ms", flush=True)
            await be._retire_worker(w)
        te = be._new_handle(raw_of(cluster["cpu_te_node"], [], "TE_CPU", 0, ["TE"]))
        dit = be._new_handle(raw_of(node, [a.dit_gpu], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
        recs = await asyncio.gather(be._launch(te), be._launch(dit))
        m["dit_startup_ms"] = recs[1]["startup_s"] * 1000
        te_t, dit_t, vae_t = [], [], []
        for k in range(a.reps + 1):              # first round is a warm-up, not recorded
            t0 = time.perf_counter()
            te_out = await be._job(te, "TE", {"request_id": f"prof{k}", "prompt": "a red fox runs through fresh snow at dawn",
                                              "seed": k, **be.video})
            t1 = time.perf_counter()
            dit_out = await be._job(dit, "DiT", {"request_id": f"prof{k}", "fields": te_out["header"]["fields"], "start_step": 0},
                                    base=te_out["frames"])
            t2 = time.perf_counter()
            await be._job(dit, "VAE", {"request_id": f"prof{k}", "fields": dit_out["header"]["fields"]}, base=dit_out["frames"])
            t3 = time.perf_counter()
            if k:
                te_t.append((t1 - t0) * 1000)
                dit_t.append((t2 - t1) * 1000)
                vae_t.append((t3 - t2) * 1000)
            print(f"{hw} TE {(t1 - t0):.2f}s DiT {(t2 - t1):.2f}s VAE {(t3 - t2):.2f}s", flush=True)
        m.update(te_ms=statistics.mean(te_t), dit_ms=statistics.mean(dit_t), vae_ms=statistics.mean(vae_t))
        await asyncio.gather(be._retire_worker(te), be._retire_worker(dit))
        measured["hardware"][hw] = m
    await be.stop_all()
    return measured, src


def write_overlay(a, measured, src):
    P = PIPELINES[a.pipeline]
    out_dir = Path(a.out)
    for sub in ("hunyuan_ilp", "qwen_ilp16"):
        if not (out_dir / sub).exists():
            shutil.copytree(Path(INPUTS_DIR) / sub, out_dir / sub)
    path = out_dir / P["ilp"] / "profiles.json"
    snap = json.loads(path.read_text())
    v = snap["values"]
    pe_pre = PE_PREFIX[P["pe_model"]]
    gen_pre = GEN_PREFIX[P["generator"]]
    for hw, m in measured["hardware"].items():
        for kind, idx in (("ttft", 0), ("tpot", 1)):
            table = v.setdefault(f"{pe_pre}_{hw}_nvlink_{kind}_ms", {})
            for key, val in m["pe"].items():
                inp, out, width = key.split(",")
                table.setdefault(inp, {}).setdefault(out, {})[width] = round(val[idx], 3)
        for width, ms in m["pe_startup_ms"].items():
            for mode in ("optimized", "non_optimized"):
                v.setdefault(f"{pe_pre}_{hw}_nvlink_init_time_{mode}_ms", {})[str(width)] = round(ms, 3)
                if pe_pre == "pe7b":     # Hunyuan PE startup is read from the A800 table when startup="archived"
                    v.setdefault(f"pe7b_a800_nvlink_init_time_{mode}_old_s", {})[str(width)] = round(ms / 1000, 3)
        v.setdefault(f"{gen_pre}_{hw}_nvlink_denoiser_duration_ms", {})["1"] = round(m["dit_ms"], 3)
        v.setdefault(f"{gen_pre}_{hw}_nvlink_decoder_duration_ms", {})["1"] = round(m["vae_ms"], 3)
        for mode in ("optimized", "non_optimized"):
            v.setdefault(f"{gen_pre}_{hw}_nvlink_init_time_{mode}_ms", {})["1"] = round(m["dit_startup_ms"], 3)
    te_ms = statistics.mean(m["te_ms"] for m in measured["hardware"].values())
    v[f"{gen_pre}_aws_h100_cpu_encoder_duration_ms"] = round(te_ms, 3)
    snap["values_sha256"] = digest(v)
    where = ",".join("%s=%s" % (h, m["node"]) for h, m in measured["hardware"].items())
    snap["source_name"] = "pave_ae profile_tool %s on %s" % (time.strftime("%Y-%m-%d %H:%M"), where)
    path.write_text(json.dumps(snap, indent=1))
    (out_dir / "profile_measured.json").write_text(json.dumps(measured, indent=1))
    print("profile overlay ->", path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--pipeline", required=True, choices=list(PIPELINES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--hardware", action="append", required=True, help="hardware_name=node (repeat)")
    ap.add_argument("--widths", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--dit-gpu", type=int, default=0)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="PE grid inputs <= 512 only")
    a = ap.parse_args(argv)
    a.hardware = [tuple(x.split("=", 1)) for x in a.hardware]
    cluster = json.loads(Path(a.cluster).read_text())
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    measured, src = loop.run_until_complete(profile(a, cluster))
    write_overlay(a, measured, src)
    loop.run_until_complete(RealBackend.shutdown_all())


if __name__ == "__main__":
    main()
