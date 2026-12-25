"""Smoke test of the real backend's pieces, in the order a bring-up needs them.

python -m sglang.pave_ae.smoke --cluster cluster.json --pipeline HY_W21 [--steps agents,diffusion,migrate,pe]

agents     every node agent answers; nvidia-smi sampler starts and stops
diffusion  CPU TE -> DiT (all steps) -> VAE on one GPU of the first node; prints times and the video hash
migrate    the same request again, DiT paused at step 10 on GPU 0 and resumed on GPU 1 (a second worker);
           the decoded video's hash is compared with the uninterrupted run (equal = state moved exactly)
pe         PE TP1 server: stream 64 tokens; then a second request aborted after ~16 tokens and re-prefilled on a TP2
           server with prompt + produced tokens to finish the remaining ones
Writes smoke_<time>.json next to the cluster file.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from .backends.real import RealBackend, input_ids
from .clock import RealClock
from .profile_tool import raw_of


async def run(a, cluster):
    out = {"started": time.time(), "pipeline": a.pipeline}
    be = RealBackend(RealClock(), cluster, Path(a.out) / "smoke_backend", a.pipeline)
    await be._infra()
    be.wall_t0 = time.time()
    steps = a.steps.split(",")
    nodes = list(cluster["nodes"])
    node0 = nodes[0]
    if "agents" in steps:
        res = {}
        for n in nodes:
            t0 = time.time()
            st = await be.agent(n).call("status", timeout=10)
            port = await be.agent(n).call("free_port", timeout=10)
            s1 = await be.agent(n).call("gpu_sampler_start", path=f"/tmp/pave_ae/smoke_gpu_{n}.csv", interval_ms=500, timeout=10)
            await asyncio.sleep(1.5)
            s2 = await be.agent(n).call("gpu_sampler_stop", timeout=10)
            res[n] = {"rtt_s": time.time() - t0, "procs": len(st["procs"]), "free_port": port["port"], "sampler": s1.get("error") or "ok"}
        out["agents"] = res
        print("agents", json.dumps(res), flush=True)
    if "diffusion" in steps or "migrate" in steps:
        te = be._new_handle(raw_of(cluster["cpu_te_node"], [], "TE_CPU", 0, ["TE"]))
        d0 = be._new_handle(raw_of(node0, [a.gpu0], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
        recs = await asyncio.gather(be._launch(te), be._launch(d0))
        out["startup"] = {"te_s": recs[0]["startup_s"], "dit_vae_s": recs[1]["startup_s"]}
        print("startup", out["startup"], flush=True)
        hdr = {"request_id": "smoke", "prompt": "a small boat sails across a calm lake at sunset", "seed": 7, **be.video}
        t0 = time.time()
        te_out = await be._job(te, "TE", hdr)
        t1 = time.time()
        steps_seen = []
        dit_out = await be._job(d0, "DiT", {"request_id": "smoke", "fields": te_out["header"]["fields"], "start_step": 0},
                                base=te_out["frames"], on_step=lambda h: steps_seen.append(h["step"]))
        t2 = time.time()
        vae = await be._job(d0, "VAE", {"request_id": "smoke", "fields": dit_out["header"]["fields"], "save_sample": True},
                            base=dit_out["frames"])
        t3 = time.time()
        out["diffusion"] = {"te_s": t1 - t0, "dit_s": t2 - t1, "vae_s": t3 - t2, "steps_reported": len(steps_seen),
                            "sha256": vae["header"]["sha256"], "shape": vae["header"]["shape"], "sample": vae["header"]["sample"]}
        print("diffusion", json.dumps(out["diffusion"]), flush=True)
        if "migrate" in steps:
            d1 = be._new_handle(raw_of(node0, [a.gpu1], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
            await be._launch(d1)
            jid = "smoke-mig.DiT.a0"
            pause_sent = {}

            def on_step(h, jid=jid):
                if h["step"] >= 10 and not pause_sent:
                    pause_sent["t"] = time.time()
                    be._send(d0, [json.dumps({"op": "pause", "job": jid}).encode()])
            p0 = time.time()
            paused = await be._start_job(d0, "DiT", {"request_id": "smoke-mig", "fields": te_out["header"]["fields"], "start_step": 0},
                                         base=te_out["frames"], job_id=jid, on_step=on_step)
            p1 = time.time()
            if paused["header"]["op"] != "paused":
                raise RuntimeError("DiT did not pause")
            k = int(paused["header"]["step"])
            resumed = await be._job(d1, "DiT", {"request_id": "smoke-mig", "fields": te_out["header"]["fields"], "start_step": k,
                                                "sched_scalars": paused["header"]["sched_scalars"]},
                                    base=te_out["frames"], extra=paused["frames"])
            p2 = time.time()
            vae2 = await be._job(d1, "VAE", {"request_id": "smoke-mig", "fields": resumed["header"]["fields"]}, base=resumed["frames"])
            out["migrate"] = {"paused_at_step": k, "pause_latency_s": p1 - pause_sent.get("t", p1), "first_part_s": p1 - p0,
                              "resumed_part_s": p2 - p1, "state_bytes": sum(len(bytes(f)) for f in paused["frames"][1:]),
                              "sha256": vae2["header"]["sha256"], "same_video_as_uninterrupted": vae2["header"]["sha256"] == out["diffusion"]["sha256"]}
            print("migrate", json.dumps(out["migrate"]), flush=True)
            await be._retire_worker(d1)
        await asyncio.gather(be._retire_worker(te), be._retire_worker(d0))
    if "pe" in steps:
        w1 = be._new_handle(raw_of(node0, [a.gpu0], "PE_TP1_Only", 1, ["PE"]))
        w2 = be._new_handle(raw_of(node0, [a.gpu1, a.gpu1 + 1], "PE_TP2_Only", 2, ["PE"]))
        r = await asyncio.gather(be._launch(w1), be._launch(w2))
        out["pe_startup_s"] = {"tp1": r[0]["startup_s"], "tp2": r[1]["startup_s"]}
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
            return got, list(out_ids)[:got], first - t0 if first else None, time.time() - t0
        g, toks, ttft, dur = await stream(w1, ids, 64, "smoke-pe-1")
        out["pe"] = {"tokens": g, "ttft_s": ttft, "total_s": dur, "tpot_s": (dur - ttft) / max(1, g - 1)}
        g2, toks2, _, _ = await stream(w1, ids, 64, "smoke-pe-2", abort_after=16)
        g3, _, ttft3, _ = await stream(w2, ids + toks2, 64 - g2, "smoke-pe-3")
        out["pe_migrate"] = {"before_abort": g2, "after_reprefill": g3, "total": g2 + g3, "reprefill_ttft_s": ttft3,
                             "ok": g2 + g3 == 64 and 0 < g2 < 64}
        print("pe", json.dumps(out["pe"]), "pe_migrate", json.dumps(out["pe_migrate"]), flush=True)
        await asyncio.gather(be._retire_worker(w1), be._retire_worker(w2))
    await be.stop_all()
    out["finished"] = time.time()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--pipeline", default="HY_W21")
    ap.add_argument("--steps", default="agents,diffusion,migrate,pe")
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
    path.write_text(json.dumps(res, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
