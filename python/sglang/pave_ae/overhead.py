"""Overheads of PAVE's runtime mechanisms on this cluster: 3 warm-up rounds, then 5 measured rounds, mean (and spread).

python -m sglang.pave_ae.overhead --cluster cluster.json --pipeline HY_W21 --node0 A --node1 B [--gpus 0 1 2 3]

  dit_pause_s          pause request -> the worker stopped at a step boundary and staged latents + solver state
  dit_state_bytes      size of that state
  move_same_host_s     state copied to another worker on the same machine (pinned shared memory)
  move_cross_host_s    state copied to a worker on the other machine (RDMA, or TCP)
  resume_first_step_s  resume job sent -> first denoising step finished on the destination (vs a normal step)
  pe_abort_s           abort sent -> the PE stream closed
  pe_reprefill_ttft_s  first token of the re-prefilled request (prompt + produced tokens) on another PE worker
  convert_dit_to_pe_s  stop a DiT worker + start a PE worker on the same GPU until it serves
  convert_pe_to_dit_s  the reverse
Writes overhead_<pipeline>_<time>.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

from .backends.real import RealBackend, input_ids, te_slots
from .clock import RealClock
from .smoke import raw_of

WARMUP, MEASURED = 3, 5


def summarize(values: list[float]) -> dict:
    m = values[WARMUP:]
    return {"mean": statistics.mean(m), "stdev": statistics.stdev(m) if len(m) > 1 else 0.0, "n": len(m),
            "warmup": values[:WARMUP]}


async def run(a, cluster):
    be = RealBackend(RealClock(), cluster, Path(a.out) / "overhead_backend", a.pipeline)
    await be._infra()
    await be.stage_weights()
    be.wall_t0 = time.time()
    g = a.gpus
    node0, node1 = a.node0, a.node1 or a.node0
    te = be._new_handle(raw_of(te_slots(cluster)[0]["node"], [], "TE_CPU", 0, ["TE"]))
    d0 = be._new_handle(raw_of(node0, [g[0]], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
    d1 = be._new_handle(raw_of(node0, [g[1]], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
    d2 = be._new_handle(raw_of(node1, [g[2]], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
    await asyncio.gather(*(be._launch(w) for w in (te, d0, d1, d2)))
    res: dict[str, list] = {k: [] for k in ("dit_pause_s", "dit_state_bytes", "move_same_host_s", "move_cross_host_s",
                                            "resume_first_step_s", "normal_step_s")}
    for r in range(WARMUP + MEASURED):
        rid = f"ovh{r}"
        out = await be._job(te, "TE", be._te_header(rid, "a lighthouse on a cliff during a storm", r))
        be._note_te(rid, te, out)
        await be._ensure_inputs(rid, "DiT", d0)
        jid, sent, steps = f"{rid}.DiT.a0", {}, []

        def on_step(h, jid=jid, sent=sent, steps=steps):
            steps.append(time.time())
            if h["step"] >= 10 and not sent:
                sent["t"] = time.time()
                be._ctl_send(d0, {"op": "pause", "job": jid})
        p = await be._start_job(d0, "DiT", be._dit_header(rid, d0, 0, "a0"), job_id=jid, on_step=on_step)
        t_paused = time.time()
        be._note_dit(rid, d0, p)
        res["dit_pause_s"].append(t_paused - sent["t"])
        res["dit_state_bytes"].append(p["out"]["size"])
        res["normal_step_s"].append(statistics.median(b - a_ for a_, b in zip(steps, steps[1:])))
        k = int(p["step"])
        skey = be.req[rid]["resume"]
        t0 = time.time()
        await be._move(skey, d1)
        res["move_same_host_s"].append(time.time() - t0)
        t0 = time.time()
        await be._move(skey, d2)
        res["move_cross_host_s"].append(time.time() - t0 if node1 != node0 else float("nan"))
        await be._ensure_inputs(rid, "DiT", d2)
        first = {}
        t0 = time.time()
        jid2 = f"{rid}.DiT.a1"

        def on_step2(h, first=first, jid2=jid2):
            if not first:
                first["t"] = time.time()
                be._ctl_send(d2, {"op": "pause", "job": jid2})     # one step is enough
        p2 = await be._start_job(d2, "DiT", be._dit_header(rid, d2, k, "a1"), job_id=jid2, on_step=on_step2)
        res["resume_first_step_s"].append(first["t"] - t0)
        be._note_dit(rid, d2, p2)
        be._drop_request(rid)
        print(f"round {r}: pause {res['dit_pause_s'][-1]:.3f}s state {res['dit_state_bytes'][-1] / 1e6:.1f}MB "
              f"move same {res['move_same_host_s'][-1] * 1000:.1f}ms cross {res['move_cross_host_s'][-1] * 1000:.1f}ms "
              f"resume first step {res['resume_first_step_s'][-1]:.3f}s (normal step {res['normal_step_s'][-1]:.3f}s)", flush=True)
    await asyncio.gather(*(be._retire_worker(w, evacuate=False) for w in (d1, d2)))
    # PE abort + re-prefill
    w1 = be._new_handle(raw_of(node0, [g[1]], "PE_TP1_Only", 1, ["PE"]))
    w2 = be._new_handle(raw_of(node0, [g[2], g[3]], "PE_TP2_Only", 2, ["PE"]))
    await asyncio.gather(be._launch(w1), be._launch(w2))
    res.update(pe_abort_s=[], pe_reprefill_ttft_s=[], pe_normal_ttft_s=[])
    from .experiment import settings_file
    n_out = int(settings_file()["trace"]["long_len"]["HY" if a.pipeline.startswith("HY") else "QW"])   # long-phase rewrite
    for r in range(WARMUP + MEASURED):
        ids = input_ids(99, r, be.P["inp"])
        got, out_ids, t_abort, t_closed = 0, [], None, None
        body = {"input_ids": ids, "rid": f"ovh-pe-{r}", "stream": True,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": n_out, "min_new_tokens": n_out, "ignore_eos": True}}
        async with be.http.post(w1.url + "/generate", json=body) as resp:
            async for line in resp.content:
                line = line.strip()
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                ch = json.loads(line[5:])
                got = int(ch.get("meta_info", {}).get("completion_tokens", got))
                out_ids = ch.get("output_ids", out_ids)
                if got >= n_out // 2 and t_abort is None:
                    t_abort = time.time()
                    await be._abort_pe(w1, f"ovh-pe-{r}")
        t_closed = time.time()
        res["pe_abort_s"].append(t_closed - t_abort)
        for key, inp in (("pe_reprefill_ttft_s", ids + list(out_ids)[:got]), ("pe_normal_ttft_s", ids)):
            # only the first token is timed; its latency does not depend on how many tokens follow
            body = {"input_ids": inp, "stream": True, "sampling_params": {"temperature": 0.0, "max_new_tokens": 2,
                                                                         "min_new_tokens": 2, "ignore_eos": True}}
            t0 = time.time()
            async with be.http.post(w2.url + "/generate", json=body) as resp:
                first = None
                async for line in resp.content:
                    if first is None and line.strip().startswith(b"data:"):
                        first = time.time()
            res[key].append(first - t0)
        print(f"round {r}: PE abort {res['pe_abort_s'][-1] * 1000:.1f}ms, re-prefill TTFT {res['pe_reprefill_ttft_s'][-1] * 1000:.1f}ms "
              f"(normal TTFT {res['pe_normal_ttft_s'][-1] * 1000:.1f}ms)", flush=True)
    await asyncio.gather(be._retire_worker(w1, evacuate=False), be._retire_worker(w2, evacuate=False))
    # conversions on one GPU
    res.update(convert_dit_to_pe_s=[], convert_pe_to_dit_s=[])
    cur = d0
    for r in range(WARMUP + MEASURED):
        t0 = time.time()
        await be._retire_worker(cur, evacuate=False)
        pe = be._new_handle(raw_of(node0, [g[0]], "PE_TP1_Only", 1, ["PE"]))
        await be._launch(pe)
        res["convert_dit_to_pe_s"].append(time.time() - t0)
        t0 = time.time()
        await be._retire_worker(pe, evacuate=False)
        cur = be._new_handle(raw_of(node0, [g[0]], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
        await be._launch(cur)
        res["convert_pe_to_dit_s"].append(time.time() - t0)
        print(f"round {r}: DiT->PE {res['convert_dit_to_pe_s'][-1]:.1f}s, PE->DiT {res['convert_pe_to_dit_s'][-1]:.1f}s", flush=True)
    await be._retire_worker(cur, evacuate=False)
    await be._retire_worker(te, evacuate=False)
    await be.stop_all()
    return {k: summarize(v) for k, v in res.items()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--pipeline", default="HY_W21")
    ap.add_argument("--node0", required=True)
    ap.add_argument("--node1", default=None)
    ap.add_argument("--gpus", type=int, nargs=4, default=[0, 1, 2, 3])
    ap.add_argument("--out", default="/tmp/pave_ae")
    a = ap.parse_args(argv)
    cluster = json.loads(Path(a.cluster).read_text())
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        res = loop.run_until_complete(run(a, cluster))
    finally:
        loop.run_until_complete(RealBackend.shutdown_all())
    path = Path(a.out) / f"overhead_{a.pipeline}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"{k:24s} mean {v['mean']:.4g}  stdev {v['stdev']:.3g}  (n={v['n']})")
    print("wrote", path)


if __name__ == "__main__":
    main()
