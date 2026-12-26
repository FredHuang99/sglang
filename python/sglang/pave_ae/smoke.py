"""Smoke test of the real backend, in the order a bring-up needs it.

python -m sglang.pave_ae.smoke --cluster cluster.json --pipeline HY_W21 [--steps agents,diffusion,noise,warmup,migrate,pe]
       [--node0 a100_80g-01 --node1 h100-01 --gpu0 0 --gpu1 1]

agents     every agent answers; preflight summary (GPUs busy with other users' processes are listed)
diffusion  CPU TE -> DiT (all steps) -> VAE on one GPU; times, video hash; DiT->VAE stays on the GPU
noise      the DiT worker's regenerated initial noise equals the encoder's (SHA-256 of the latents)
warmup     the run start-up's warm-up on these workers (TE, 2 DiT steps and a decode on each DiT+VAE worker)
migrate    the same request, DiT paused at step 10 on gpu0 of node0 and resumed on gpu1 of node1 (another machine
           when node1 differs: RDMA path); the video hash must equal the uninterrupted run's
pe         PE TP1 streams 64 tokens; a second request is aborted after ~16 tokens and re-prefilled on a TP2 server
           with prompt + produced tokens, asking for exactly the rest
Writes smoke_<time>.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from .backends.real import RealBackend, input_ids, te_slots
from .clock import RealClock


def raw_of(node, gpus, template, width, stages):
    return {"id": f"{node}:test:{template}:{'_'.join(map(str, gpus))}", "node": node, "gpu_ids": list(gpus),
            "hardware": "test", "template": template, "bundle_size": width, "stages": {s: {} for s in stages}}


async def full_request(be, rid, te, dit, vae, seed=7, prompt="a small boat sails across a calm lake at sunset", pause_at=None,
                       resume_on=None, timings=None):
    """TE on te -> DiT on dit (optionally paused at step `pause_at` and resumed on `resume_on`) -> VAE on vae."""
    timings = {} if timings is None else timings
    t0 = time.time()
    res = await be._job(te, "TE", be._te_header(rid, prompt, seed))
    be._note_te(rid, te, res)
    t1 = time.time()
    await be._ensure_inputs(rid, "DiT", dit)
    t2 = time.time()
    hd = be._dit_header(rid, dit, 0, "a0")
    if pause_at:
        hd["stop_after_steps"] = pause_at     # deterministic pause point (pause latency is measured by overhead.py)
    out = await be._job(dit, "DiT", hd)
    be._note_dit(rid, dit, out)
    t3 = time.time()
    timings.update(te_s=t1 - t0, te_to_dit_move_s=t2 - t1, dit_s=t3 - t2)
    if pause_at:
        if out["op"] != "paused" or int(out["step"]) != pause_at:
            raise RuntimeError(f"DiT did not pause at step {pause_at}: {out.get('op')} {out.get('step')}")
        k = int(out["step"])
        timings.update(paused_at=k, state_bytes=out["out"]["size"])
        m0 = time.time()
        await be._ensure_inputs(rid, "DiT", resume_on)
        m1 = time.time()
        out = await be._job(resume_on, "DiT", be._dit_header(rid, resume_on, k, "a1"))
        be._note_dit(rid, resume_on, out)
        timings.update(state_move_s=m1 - m0, resumed_dit_s=time.time() - m1)
    v0 = time.time()
    await be._ensure_inputs(rid, "VAE", vae)
    v1 = time.time()
    r = be.req[rid]
    fut = asyncio.get_running_loop().create_future()
    be.hashes.pop(rid, None)
    res = await be._job(vae, "VAE", {"request_id": rid, "fields": r["dit_fields"], "save_sample": True,
                                     "inputs": [{"key": r["dit"], "manifest": be.loc[r["dit"]]["manifest"], "free": "always"}]})
    be.loc.pop(r["dit"], None)
    timings.update(dit_to_vae_move_s=v1 - v0, vae_s=time.time() - v1, shape=res.get("shape"))
    for _ in range(600):
        if rid in be.hashes:
            break
        await asyncio.sleep(0.1)
    timings["sha256"] = be.hashes.get(rid)
    return timings


async def run(a, cluster):
    out = {"started": time.time(), "pipeline": a.pipeline}
    be = RealBackend(RealClock(), cluster, Path(a.out) / "smoke_backend", a.pipeline)
    await be._infra()
    await be.stage_weights()
    be.wall_t0 = time.time()
    steps = a.steps.split(",")
    nodes = list(cluster["nodes"])
    node0 = a.node0 or nodes[0]
    node1 = a.node1 or node0
    if "agents" in steps:
        res = {}
        for n in nodes:
            t0 = time.time()
            pf = await be.agent(n).call("preflight", timeout=900, python=cluster.get("python", "python3"))
            res[n] = {"rtt_s": time.time() - t0, "gpu_processes": pf["gpu_processes"], "python": pf["python"],
                      "mooncake": pf["mooncake"], "rdma": pf["rdma"]}
        out["agents"] = res
        print("agents", json.dumps(res, indent=1), flush=True)
    if any(s in steps for s in ("diffusion", "noise", "warmup", "migrate")):
        te = be._new_handle(raw_of(te_slots(cluster)[0]["node"], [], "TE_CPU", 0, ["TE"]))
        d0 = be._new_handle(raw_of(node0, [a.gpu0], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
        d1 = be._new_handle(raw_of(node1, [a.gpu1], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
        recs = await asyncio.gather(be._launch(te), be._launch(d0), be._launch(d1))
        out["startup_s"] = {"te": recs[0]["startup_s"], "dit_vae0": recs[1]["startup_s"], "dit_vae1": recs[2]["startup_s"]}
        out["data_plane"] = {w.id: w.data for w in (te, d0, d1)}
        print("startup", out["startup_s"], {w.id: (w.data or {}).get("transport") for w in (te, d0, d1)}, flush=True)
        if "diffusion" in steps or "migrate" in steps:
            out["diffusion"] = await full_request(be, "smoke1", te, d0, d0)
            print("diffusion", json.dumps(out["diffusion"]), flush=True)
        if "noise" in steps:
            h = be._te_header("smoke-noise", "a small boat sails across a calm lake at sunset", 7)
            h.update(regen_noise=False, return_latents_hash=True)
            r1 = await be._job(te, "TE", h)
            be._note_te("smoke-noise", te, r1)
            be.req["smoke-noise"]["te"] = None
            be.loc.pop(r1["out"]["key"], None)
            be._ctl_send(te, {"op": "free", "keys": [r1["out"]["key"]]})
            r2 = await be._job(te, "TE", be._te_header("smoke-noise2", "a small boat sails across a calm lake at sunset", 7))
            be._note_te("smoke-noise2", te, r2)
            await be._ensure_inputs("smoke-noise2", "DiT", d0)
            hd = be._dit_header("smoke-noise2", d0, 0, "n0")
            hd.update(stop_after_steps=1, return_latents_hash=True)
            r3 = await be._job(d0, "DiT", hd)
            be._note_dit("smoke-noise2", d0, r3)
            out["noise"] = {"encoder_sha": r1.get("latents_sha"), "regenerated_sha": r3.get("latents_sha"),
                            "identical": r1.get("latents_sha") == r3.get("latents_sha") and r1.get("latents_sha") is not None}
            print("noise", json.dumps(out["noise"]), flush=True)
            be._drop_request("smoke-noise2")
        if "warmup" in steps:          # the run start-up's warm-up (TE + 2-step DiT + decode on every worker)
            import types
            phys = [types.SimpleNamespace(uid=f"smoke-{w.id}") for w in (te, d0, d1)]
            for p_, w in zip(phys, (te, d0, d1)):
                be.by_physical[p_.uid] = w
            t0 = time.time()
            await be._warmup(phys)
            for p_ in phys:
                be.by_physical.pop(p_.uid, None)
            out["warmup_s"] = time.time() - t0
            print("warmup", out["warmup_s"], flush=True)
        if "migrate" in steps:
            out["migrate"] = await full_request(be, "smoke2", te, d0, d1, pause_at=10, resume_on=d1)
            out["migrate"]["same_video_as_uninterrupted"] = out["migrate"]["sha256"] == out["diffusion"]["sha256"]
            out["migrate"]["cross_machine"] = node0 != node1
            print("migrate", json.dumps(out["migrate"]), flush=True)
        await asyncio.gather(*(be._retire_worker(w, evacuate=False) for w in (te, d0, d1)))
    if "pe" in steps:
        w1 = be._new_handle(raw_of(node0, [a.gpu0], "PE_TP1_Only", 1, ["PE"]))
        w2 = be._new_handle(raw_of(node0, [a.gpu1, a.gpu1 + 1], "PE_TP2_Only", 2, ["PE"]))
        r = await asyncio.gather(be._launch(w1), be._launch(w2))
        out["pe_startup_s"] = {"tp1": r[0]["startup_s"], "tp2": r[1]["startup_s"]}
        print("pe_startup_s", json.dumps(out["pe_startup_s"]), flush=True)
        ids = input_ids(0, 1, be.P["inp"])

        async def stream(w, ids, n, rid, abort_after=None):
            body = {"input_ids": ids, "rid": rid, "stream": True,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": n, "min_new_tokens": n, "ignore_eos": True}}
            got, out_ids, t0, first = 0, [], time.time(), None
            async with be.http.post(w.url + "/generate", json=body) as resp:
                async for line in resp.content:
                    line = line.strip()
                    if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                        continue
                    ch = json.loads(line[5:])
                    c = int(ch.get("meta_info", {}).get("completion_tokens", got))
                    if c > got:
                        got = c
                        first = first or time.time()
                    out_ids = ch.get("output_ids", out_ids)
                    if abort_after and got >= abort_after:
                        await be._abort_pe(w, rid)
                        abort_after = None
            return got, list(out_ids)[:got], (first - t0) if first else None, time.time() - t0
        g, toks, ttft, dur = await stream(w1, ids, 64, "smoke-pe-1")
        out["pe"] = {"tokens": g, "ttft_s": ttft, "total_s": dur, "tpot_s": (dur - ttft) / max(1, g - 1)}
        g2, toks2, _, _ = await stream(w1, ids, 64, "smoke-pe-2", abort_after=16)
        g3, toks3, ttft3, _ = await stream(w2, ids + toks2, 64 - g2, "smoke-pe-3")
        merged = toks2 + toks3
        same = next((i for i, (x, y) in enumerate(zip(merged, toks)) if x != y), min(len(merged), len(toks)))
        # ok = the new worker produced exactly the remaining tokens. Token identity with the uninterrupted run is
        # reported, not required: TP1 and TP2 reduce in a different order, so greedy decoding may diverge later.
        out["pe_migrate"] = {"before_abort": g2, "after_reprefill": g3, "total": g2 + g3, "reprefill_ttft_s": ttft3,
                             "ok": g2 + g3 == 64 and 0 < g2 < 64,
                             "same_tokens_as_uninterrupted": merged == toks, "identical_prefix_tokens": same}
        print("pe", json.dumps(out["pe"]), "pe_migrate", json.dumps(out["pe_migrate"]), flush=True)
        await asyncio.gather(be._retire_worker(w1, evacuate=False), be._retire_worker(w2, evacuate=False))
    await be.stop_all()
    out["finished"] = time.time()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--pipeline", default="HY_W21")
    ap.add_argument("--steps", default="agents,diffusion,noise,warmup,migrate,pe")
    ap.add_argument("--node0", default=None)
    ap.add_argument("--node1", default=None)
    ap.add_argument("--gpu0", type=int, default=0)
    ap.add_argument("--gpu1", type=int, default=1)
    ap.add_argument("--out", default="/tmp/pave_ae")
    a = ap.parse_args(argv)
    cluster = json.loads(Path(a.cluster).read_text())
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        res = loop.run_until_complete(run(a, cluster))
    finally:
        loop.run_until_complete(RealBackend.shutdown_all())
    path = Path(a.out) / f"smoke_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", path)


if __name__ == "__main__":
    main()
