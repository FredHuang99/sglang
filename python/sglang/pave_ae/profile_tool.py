"""Re-profile a cluster through the experiment's own workers and write a profile overlay for the simulator.

python -m sglang.pave_ae.profile_tool --cluster cluster.json --pipeline HY_W21 --out inputs_here \
    --hardware a100_80g=a100_80g-01 --hardware h100=h100-01 [--reps 1] [--quick]

Measured as the live engine sees them (orchestrator clock):
  PE    TTFT and TPOT on the existing profile grid (input x output keys) for TP1 and TP2 workers
  DiT   one full 50-step denoise on a single-GPU worker (inputs already on the worker, as after a prefetch)
  VAE   one decode;  TE  one CPU encode (on the dedicated TE cores)
  startup  agent spawn -> serving, for a PE worker of each width and for a diffusion worker
  interference (reported, not written into the profiles): DiT time while the same GPU's VAE lane decodes
Per node, the PE TP1 / PE TP2 / DiT measurements run concurrently on different GPUs, and the nodes run in parallel.
The output is a copy of the inputs directory whose profiles.json has these tables replaced for each listed hardware
name (allocations, ladders and menus unchanged), re-checksummed. PAVE_AE_INPUTS=<out> gives the simulator's
prediction for this cluster; requests_gen --c0-from-profiles gives the matching request rates.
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
from .backends.real import RealBackend, input_ids, te_slots
from .clock import RealClock
from .smoke import raw_of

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


async def profile_pe(be, node, gpus, width, points, reps, hw):
    w = be._new_handle(raw_of(node, gpus, f"PE_TP{width}_Only", width, ["PE"]))
    rec = await be._launch(w)
    for inp in sorted({i for i, _ in points}):          # warm-up: the first request of each prefill size is slower
        await measure_pe(be, w, inp, 8)
    res = {}
    for inp, out in points:
        r = [await measure_pe(be, w, inp, out) for _ in range(reps)]
        res[f"{inp},{out},{width}"] = (statistics.mean(x[0] for x in r), statistics.mean(x[1] for x in r))
        print(f"{hw} PE TP{width} in={inp} out={out} ttft={res[f'{inp},{out},{width}'][0]:.1f}ms "
              f"tpot={res[f'{inp},{out},{width}'][1]:.2f}ms", flush=True)
    await be._retire_worker(w, evacuate=False)
    return rec["startup_s"] * 1000, res


async def profile_generator(be, te, node, gpu, reps, hw, te_lock):
    dit = be._new_handle(raw_of(node, [gpu], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
    rec = await be._launch(dit)
    te_t, dit_t, vae_t = [], [], []
    for k in range(reps + 1):                      # round 0 is a warm-up, not recorded
        rid = f"prof-{hw}-{k}"
        async with te_lock:                        # one TE serves all nodes: time the encode, not the queue
            t0 = time.perf_counter()
            res = await be._job(te, "TE", be._te_header(rid, "a red fox runs through fresh snow at dawn", k))
            t1 = time.perf_counter()
        be._note_te(rid, te, res)
        await be._ensure_inputs(rid, "DiT", dit)
        t2 = time.perf_counter()
        out = await be._job(dit, "DiT", be._dit_header(rid, dit, 0, "p"))
        be._note_dit(rid, dit, out)
        t3 = time.perf_counter()
        r = be.req[rid]
        keep = k == reps                            # the last DiT output feeds the interference test
        await be._job(dit, "VAE", {"request_id": rid, "fields": r["dit_fields"],
                                   "inputs": [{"key": r["dit"], "manifest": be.loc[r["dit"]]["manifest"],
                                               "free": "never" if keep else "always"}]})
        t4 = time.perf_counter()
        if k:
            te_t.append((t1 - t0) * 1000)
            dit_t.append((t3 - t2) * 1000)
            vae_t.append((t4 - t3) * 1000)
        print(f"{hw} TE {(t1 - t0):.2f}s DiT {(t3 - t2):.2f}s VAE {(t4 - t3):.2f}s", flush=True)
    # interference: DiT on the same GPU while its VAE lane decodes back to back
    r = be.req[f"prof-{hw}-{reps}"]
    vkey, vman, vfields = r["dit"], be.loc[r["dit"]]["manifest"], r["dit_fields"]
    rid2 = f"prof-{hw}-intf"
    async with te_lock:
        res = await be._job(te, "TE", be._te_header(rid2, "a red fox runs through fresh snow at dawn", 99))
    be._note_te(rid2, te, res)
    await be._ensure_inputs(rid2, "DiT", dit)
    stop = asyncio.Event()

    async def vae_loop():
        n = 0
        while not stop.is_set():
            await be._job(dit, "VAE", {"request_id": f"{rid2}-v{n}", "fields": vfields,
                                       "inputs": [{"key": vkey, "manifest": vman, "free": "never"}]})
            n += 1
        return n
    vt = asyncio.ensure_future(vae_loop())
    t0 = time.perf_counter()
    out = await be._job(dit, "DiT", be._dit_header(rid2, dit, 0, "i"))
    dit_busy = (time.perf_counter() - t0) * 1000
    stop.set()
    n_vae = await vt
    be._note_dit(rid2, dit, out)
    for x in (f"prof-{hw}-{reps}", rid2):
        be._drop_request(x)
    await be._retire_worker(dit, evacuate=False)
    return {"dit_startup_ms": rec["startup_s"] * 1000, "te_ms": statistics.mean(te_t), "dit_ms": statistics.mean(dit_t),
            "vae_ms": statistics.mean(vae_t), "dit_with_vae_ms": dit_busy, "vae_during_dit": n_vae,
            "dit_slowdown_with_vae": dit_busy / statistics.mean(dit_t) - 1}


async def profile(a, cluster):
    P = PIPELINES[a.pipeline]
    be = RealBackend(RealClock(), cluster, Path(a.out) / "_profile_backend", a.pipeline)
    await be._infra()
    await be.stage_weights()
    be.wall_t0 = time.time()
    src = json.loads((Path(INPUTS_DIR) / P["ilp"] / "profiles.json").read_text())
    pe_pre = PE_PREFIX[P["pe_model"]]
    ref_hw = "a100_80g" if P["pe_model"] == "pe7b" else "a100_40g"
    grid = src["values"][f"{pe_pre}_{ref_hw}_nvlink_ttft_ms"]
    points = [(int(i), int(o)) for i, outs in grid.items() for o in outs]
    if a.quick:
        points = [p for p in points if p[0] <= 512]
    te = be._new_handle(raw_of(te_slots(cluster)[0]["node"], [], "TE_CPU", 0, ["TE"]))
    await be._launch(te)
    te_lock = asyncio.Lock()

    async def per_node(hw, node):
        g = a.gpus
        pe1, pe2 = await asyncio.gather(profile_pe(be, node, [g[0]], 1, points, a.reps, hw),
                                        profile_pe(be, node, [g[1], g[2]], 2, points, a.reps, hw))
        gen = await profile_generator(be, te, node, g[3], a.reps, hw, te_lock)
        return hw, {"node": node, "pe": {**pe1[1], **pe2[1]}, "pe_startup_ms": {1: pe1[0], 2: pe2[0]}, **gen}
    t0 = time.time()
    results = await asyncio.gather(*(per_node(hw, node) for hw, node in a.hardware))
    await be._retire_worker(te, evacuate=False)
    await be.stop_all()
    return {"pipeline": a.pipeline, "hardware": dict(results), "minutes": (time.time() - t0) / 60, "reps": a.reps}, src


def write_overlay(a, measured, src=None):
    """Measured tables -> <out>/<ilp>/profiles.json, then every stored layout re-evaluated against it (rebase.py)."""
    P = PIPELINES[a.pipeline]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("hunyuan_ilp", "qwen_ilp16", "menus"):
        if not (out_dir / sub).exists():
            shutil.copytree(Path(INPUTS_DIR) / sub, out_dir / sub)
    measured = json.loads(json.dumps(measured))
    for spec in getattr(a, "copy_hardware", None) or []:  # e.g. a100_40g=h100: that node was down, same GPU model
        dst, srchw = spec.split("=", 1)
        measured["hardware"][dst] = dict(json.loads(json.dumps(measured["hardware"][srchw])), copied_from=srchw)
    for spec in getattr(a, "startup_from", None) or []:  # e.g. h100=a100_80g: that node was busy with other jobs
        dst, srchw = spec.split("=", 1)
        for k in ("pe_startup_ms", "dit_startup_ms"):
            measured["hardware"][dst][k] = measured["hardware"][srchw][k]
        measured.setdefault("startup_from", {})[dst] = srchw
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
    (out_dir / f"profile_measured_{a.pipeline}.json").write_text(json.dumps(measured, indent=1))
    print("profile overlay ->", path)
    from .rebase import rebase_inputs
    same_dir = [p for p, q in PIPELINES.items() if q["ilp"] == P["ilp"]]
    for note in rebase_inputs(out_dir, same_dir, getattr(a, "cpu_te_min", 0)):
        print("rebase:", note)
    for hw, m in measured["hardware"].items():
        print(f"{hw}: TE {m['te_ms']:.0f} ms, DiT {m['dit_ms'] / 1000:.1f} s, VAE {m['vae_ms'] / 1000:.2f} s, "
              f"DiT with concurrent VAE +{100 * m['dit_slowdown_with_vae']:.1f}% ({m['vae_during_dit']} decodes)")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster")
    ap.add_argument("--pipeline", required=True, choices=list(PIPELINES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--hardware", action="append", default=[], help="hardware_name=node (repeat)")
    ap.add_argument("--from-measured", help="skip measuring: build the overlay from a profile_measured_*.json")
    ap.add_argument("--patch", action="append", default=[], help="JSON merged into the cluster file (as in smoke.py)")
    ap.add_argument("--startup-from", action="append", default=[],
                    help="DST=SRC: use SRC's startup times for DST (DST's node was slowed by other jobs)")
    ap.add_argument("--copy-hardware", action="append", default=[],
                    help="DST=SRC: DST gets all of SRC's measured tables (DST's node is down; same GPU model)")
    ap.add_argument("--cpu-te-min", type=int, default=0, help="at least this many CPU TE replicas in the rebased inputs")
    ap.add_argument("--gpus", type=int, nargs=4, default=[0, 1, 2, 3], help="PE TP1, PE TP2 (two), DiT")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--quick", action="store_true", help="PE grid inputs <= 512 only")
    a = ap.parse_args(argv)
    if a.from_measured:
        write_overlay(a, json.loads(Path(a.from_measured).read_text()))
        return
    if not a.cluster or not a.hardware:
        ap.error("--cluster and --hardware are required unless --from-measured is given")
    a.hardware = [tuple(x.split("=", 1)) for x in a.hardware]
    cluster = json.loads(Path(a.cluster).read_text())
    from .smoke import merge
    for patch in a.patch:
        merge(cluster, json.loads(patch))
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        measured, src = loop.run_until_complete(profile(a, cluster))
    finally:
        loop.run_until_complete(RealBackend.shutdown_all())
    write_overlay(a, measured, src)


if __name__ == "__main__":
    main()
