"""Smoke test of the real backend, in the order a bring-up needs it.

python -m sglang.pave_ae.smoke --cluster cluster.json --pipeline HY_W21 [--steps agents,diffusion,noise,warmup,migrate,pe]
       [--node0 a100_80g-01 --node1 h100-01 --gpu0 0 --gpu1 1]

agents     every agent answers; preflight summary (GPUs busy with other users' processes are listed)
diffusion  CPU TE -> DiT (all steps) -> VAE on one GPU; times, video hash; DiT->VAE stays on the GPU
noise      the DiT worker's regenerated initial noise equals the encoder's (SHA-256 of the latents)
warmup     the run start-up's warm-up on these workers (TE, 2 DiT steps and a decode on each DiT+VAE worker), in each
           of --warmup-modes (parallel: the DiT workers at the same time, as in a run; serial: one after another), with
           more workers on --warmup-gpus
migrate    the same request, DiT paused at step 10 on gpu0 of node0 and resumed on gpu1 of node1 (another machine
           when node1 differs: RDMA path); the video hash must equal the uninterrupted run's
pe         PE TP1 streams 64 tokens; a second request is aborted after ~16 tokens and re-prefilled on a TP2 server
           with prompt + produced tokens, asking for exactly the rest
overlap    a one-GPU DiT+VAE worker on node0's --gpu0: DiT and VAE alone, then twice a VAE job sent at step 10 of a DiT
           job on the same worker: how much of the VAE's time is hidden (vae_hidden 1: all; 0: the DiT got slower by as
           much as the VAE takes alone) and how long the VAE took. The worker runs the VAE at the next step boundary,
           so expect vae_hidden about 0 and the VAE about as fast as alone
sp         a DiT+VAE worker over the GPUs --sp-gpus of node0 (DiT_VAE_Comb_SP<n>_Only, sequence parallel): a full
           request (times, video hash), the warm-up, a VAE job sent while another request's DiT runs on the same
           worker (it must finish at a step boundary, before that DiT), a DiT paused at step 10 and resumed on the
           same worker, and one paused by the engine's pause message and resumed; every video must equal the first
split      DiT on a DiT-only worker (--gpu0 of node0), VAE on a DiT+VAE worker (--gpu1 of node1), as Qwen-W22 places
           them on A100s: the video must equal the same request run entirely on the DiT+VAE worker
uwm        a one-GPU PE worker started normally on --gpu0, then from the Unified Weight Manager: on --gpu0 with nothing
           cached (host load into the manager's buffer), on --gpu0 again (local: mapped, nothing read) and on --gpu1
           (peer: copied from --gpu0's buffer); startup, weight-load time, path, and 64 greedy tokens equal to the first
spload     the same n-GPU worker started once per --load-modes (default: every GPU reads the weights; rank0-broadcast:
           one GPU reads them and broadcasts them to the others): startup and load time, the mode in effect on each
           rank (from the worker log), and one full request each; the videos must be the same
Writes smoke_<time>.json.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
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
    timings.update(dit_to_vae_move_s=v1 - v0, vae_s=time.time() - v1, shape=res.get("shape"),
                   **{k: v for k, v in res.items() if k.startswith("gpu_")})
    for _ in range(600):
        if rid in be.hashes:
            break
        await asyncio.sleep(0.1)
    timings["sha256"] = be.hashes.get(rid)
    return timings


async def vae_job(be, rid, w, save=True):
    """VAE of a request whose DiT output is on w; returns (reply, video sha256)."""
    r = be.req[rid]
    be.hashes.pop(rid, None)
    res = await be._job(w, "VAE", {"request_id": rid, "fields": r["dit_fields"], "save_sample": save,
                                   "inputs": [{"key": r["dit"], "manifest": be.loc[r["dit"]]["manifest"], "free": "always"}]})
    be.loc.pop(r["dit"], None)
    for _ in range(600):
        if rid in be.hashes:
            break
        await asyncio.sleep(0.1)
    return res, be.hashes.get(rid)


def overlap_metrics(steps, vres, vae_alone_s) -> dict:
    """A VAE job ran while a DiT job ran on the same worker. steps: (step, worker time when the GPU finished it) of the
    DiT. Extra DiT time = what the DiT's steps that overlapped the VAE took beyond its usual (median) step time.
    vae_hidden = 1 - extra / (VAE time alone)."""
    v0, v1 = vres["t_start"], vres["t_end"]
    iv = [(steps[i - 1][1], steps[i][1]) for i in range(1, len(steps))]
    base = [b - a for a, b in iv if b < v0 or a > v1]
    over = [b - a for a, b in iv if not (b < v0 or a > v1)]
    med = statistics.median(base) if base else None
    extra = sum(x - med for x in over) if med is not None else None
    return {"vae_alone_s": vae_alone_s, "vae_during_dit_s": v1 - v0, "dit_step_s": med, "dit_steps_overlapped": len(over),
            "dit_extra_s": extra,
            "vae_hidden": None if extra is None or not vae_alone_s else round(1 - extra / vae_alone_s, 3)}


async def dit_with_vae(be, w, rid, vae_rid, after_steps, slow):
    """Start rid's DiT on w; when it has made after_steps steps, run vae_rid's VAE (its DiT output is on w)."""
    steps = []
    fut = be._start_job(w, "DiT", dict(be._dit_header(rid, w, 0, "c0"), **slow),
                        on_step=lambda h: steps.append((h["step"], h["t"])))
    while len(steps) < after_steps and not fut.done():
        await asyncio.sleep(0.02)
    sent_at = len(steps)
    vres, sha = await vae_job(be, vae_rid, w, save=False)
    res = await fut
    be._note_dit(rid, w, res)
    return steps, sent_at, vres, sha, res


async def overlap_checks(be, a, cluster, node0) -> dict:
    """One-GPU DiT+VAE worker: what a VAE job that arrives during a DiT costs that DiT, and how long the VAE takes."""
    te = be._new_handle(raw_of(te_slots(cluster)[0]["node"], [], "TE_CPU", 0, ["TE"]))
    w = be._new_handle(raw_of(node0, [a.gpu0], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
    await asyncio.gather(be._launch(te), be._launch(w))
    import types
    phys = [types.SimpleNamespace(uid=f"smoke-{x.id}") for x in (te, w)]
    for p_, x in zip(phys, (te, w)):
        be.by_physical[p_.uid] = x
    await be._warmup(phys)
    for p_ in phys:
        be.by_physical.pop(p_.uid, None)
    prompt, seed = "a small boat sails across a calm lake at sunset", 7
    slow = {"fake_step_s": 0.05} if cluster.get("fake_speed") else {}
    rids = ["ov1", "ov2", "ov3", "ov4"]
    for rid in rids:
        res = await be._job(te, "TE", be._te_header(rid, prompt, seed))
        be._note_te(rid, te, res)
        await be._ensure_inputs(rid, "DiT", w)
    dit_alone, vae_alone, shas = [], [], []
    res = await be._job(w, "DiT", dict(be._dit_header("ov1", w, 0, "a0"), **slow))
    be._note_dit("ov1", w, res)
    dit_alone.append(res["t_end"] - res["t_start"])
    vres, sha = await vae_job(be, "ov1", w, save=False)
    vae_alone.append(vres["t_end"] - vres["t_start"])
    shas.append(sha)
    res = await be._job(w, "DiT", dict(be._dit_header("ov2", w, 0, "a0"), **slow))
    be._note_dit("ov2", w, res)
    dit_alone.append(res["t_end"] - res["t_start"])
    runs = []
    for vae_rid, rid in (("ov2", "ov3"), ("ov3", "ov4")):
        runs.append(await dit_with_vae(be, w, rid, vae_rid, 10, slow))
        shas.append(runs[-1][3])
    vres, sha = await vae_job(be, "ov4", w, save=False)
    vae_alone.append(vres["t_end"] - vres["t_start"])
    shas.append(sha)
    v_alone = statistics.mean(vae_alone)
    out = {"node": node0, "gpu": a.gpu0, "physical_gpu": be.phys_gpus(node0, [a.gpu0]), "dit_alone_s": dit_alone,
           "vae_alone_s": vae_alone, "same_video": len(set(shas)) == 1 and shas[0] is not None, "runs": []}
    for steps, sent_at, vres, _, res in runs:
        m = overlap_metrics(steps, vres, v_alone)
        m.update(vae_sent_after_dit_steps=sent_at, dit_s=res["t_end"] - res["t_start"])
        out["runs"].append(m)
        print("overlap run", json.dumps(m), flush=True)
    hidden = [m["vae_hidden"] for m in out["runs"] if m["vae_hidden"] is not None]
    out["vae_hidden_mean"] = round(statistics.mean(hidden), 3) if hidden else None
    await asyncio.gather(*(be._retire_worker(x, evacuate=False) for x in (te, w)))
    print("overlap", json.dumps({k: out[k] for k in ("physical_gpu", "dit_alone_s", "vae_alone_s", "vae_hidden_mean",
                                                       "same_video")}), flush=True)
    return out


async def spload_checks(be, a, cluster, node0) -> dict:
    """n-GPU DiT+VAE worker started with each weight-load mode: startup, load time, which mode took effect on each
    rank (from the worker log), and the video of one full request (must be the same in both modes)."""
    gpus = [int(x) for x in a.sp_gpus.split(",")]
    n = len(gpus)
    tmpl = f"DiT_VAE_Comb_SP{n}_Only"
    te = be._new_handle(raw_of(te_slots(cluster)[0]["node"], [], "TE_CPU", 0, ["TE"]))
    await be._launch(te)
    out = {"template": tmpl, "node": node0, "physical_gpus": be.phys_gpus(node0, gpus), "modes": {}}
    for i, mode in enumerate(a.load_modes.split(",")):
        be.cfg["dit_weight_load"] = mode
        w = be._new_handle(raw_of(node0, gpus, tmpl, n, ["DiT", "VAE"]))
        rec = await be._launch(w)
        log = (await be.agent(w.node).call("tail", id=w.id, bytes=4_000_000))["text"]
        eff = sorted(set(re.findall(r"Diffusion weight load mode requested=(\S+) effective=(\S+) component=(\S+) "
                                    r"sp_rank=(\d+)", log)))
        r = {"startup_s": rec["startup_s"], "worker_load_s": rec["worker_load_s"],
             "effective": [f"{c}@rank{k}:{e}" for _, e, c, k in eff]}
        r["full"] = await full_request(be, f"spload{i}", te, w, w)
        out["modes"][mode] = r
        print("spload", mode, json.dumps({k: v for k, v in r.items() if k != "full"}), "video", r["full"]["sha256"],
              "dit_s", round(r["full"]["dit_s"], 2), flush=True)
        await be._retire_worker(w, evacuate=False)
    shas = {m: r["full"]["sha256"] for m, r in out["modes"].items()}
    out["same_video"] = len(set(shas.values())) == 1
    # the DiT's weights must come by broadcast on every rank; the VAE's too on GPUs (a CPU-resident VAE falls back)
    out["broadcast_took_effect"] = all(
        sum(x.startswith("transformer@") and x.endswith(":rank0-broadcast") for x in r["effective"]) == n
        and (be.cfg.get("diffusion_device") == "cpu"
             or sum(x.startswith("vae@") and x.endswith(":rank0-broadcast") for x in r["effective"]) == n)
        for m, r in out["modes"].items() if m == "rank0-broadcast")
    await be._retire_worker(te, evacuate=False)
    print("spload ok" if out["same_video"] and out["broadcast_took_effect"] else "spload FAIL",
          json.dumps({"same_video": out["same_video"], "broadcast_took_effect": out["broadcast_took_effect"]}), flush=True)
    return out


async def split_checks(be, a, cluster, node0, node1) -> dict:
    """The layout Qwen-W22 uses on A100s: DiT on a DiT-only worker (DiT_SP1_Only, --gpu0 of node0) and VAE on a DiT+VAE
    worker (--gpu1 of node1). The video must equal the same request run entirely on the DiT+VAE worker."""
    te = be._new_handle(raw_of(te_slots(cluster)[0]["node"], [], "TE_CPU", 0, ["TE"]))
    dn = be._new_handle(raw_of(node0, [a.gpu0], "DiT_SP1_Only", 1, ["DiT"]))
    dv = be._new_handle(raw_of(node1, [a.gpu1], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
    recs = await asyncio.gather(be._launch(te), be._launch(dn), be._launch(dv))
    out = {"startup_s": {"te": recs[0]["startup_s"], "dit_only": recs[1]["startup_s"], "dit_vae": recs[2]["startup_s"]}}
    out["split"] = await full_request(be, "split1", te, dn, dv)
    out["combined"] = await full_request(be, "split2", te, dv, dv)
    out["same_video"] = out["split"]["sha256"] == out["combined"]["sha256"] and out["split"]["sha256"] is not None
    print("split", json.dumps({k: out["split"].get(k) for k in ("dit_s", "dit_to_vae_move_s", "vae_s", "sha256")}),
          "combined", json.dumps({k: out["combined"].get(k) for k in ("dit_s", "vae_s", "sha256")}), flush=True)
    print("split ok" if out["same_video"] else "split FAIL", flush=True)
    await asyncio.gather(*(be._retire_worker(w, evacuate=False) for w in (te, dn, dv)))
    return out


async def pe_tokens(be, w, ids, n, rid) -> list:
    """n greedy tokens from PE worker w for the prompt token ids."""
    body = {"input_ids": ids, "rid": rid, "stream": True,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": n, "min_new_tokens": n, "ignore_eos": True}}
    out, got = [], 0
    async with be.http.post(w.url + "/generate", json=body) as resp:
        async for line in resp.content:
            line = line.strip()
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            ch = json.loads(line[5:])
            ids_ = list(ch.get("output_ids") or [])
            c = int(ch.get("meta_info", {}).get("completion_tokens", got + len(ids_)))
            out = ids_ if len(ids_) >= c else out + ids_      # cumulative (SGLang's default) or incremental chunks
            got = c
    return out[:n]


async def uwm_checks(be, a, cluster, node0) -> dict:
    """One-GPU PE worker started from the Unified Weight Manager (uwm.py): a normal start on --gpu0 (reference), then
    with the UWM on --gpu0 (nothing cached: host load into the UWM's buffer), again on --gpu0 (local: mapped, nothing
    loaded) and on --gpu1 (peer: the UWM copies --gpu0's buffer first). Startup, SGLang's weight-load time, the path
    taken, and 64 greedy tokens, which must equal the reference."""
    be.cfg["pe_log_level"] = "info"           # SGLang's "Load weight end. elapsed=..." line
    uwm_cfg = dict(cluster.get("uwm") or {}, prefetch=False)
    ids = input_ids(0, 1, be.P["inp"])
    out = {"node": node0, "starts": []}
    ref = None
    for mode, want, g in (("default", None, a.gpu0), ("uwm", "host", a.gpu0), ("uwm", "local", a.gpu0),
                          ("uwm", "peer", a.gpu1)):
        be.cfg["uwm"] = uwm_cfg if mode == "uwm" else None
        if mode == "uwm":
            await be._uwm_start()
        w = be._new_handle(raw_of(node0, [g], "PE_TP1_Only", 1, ["PE"]))
        rec = await be._launch(w)
        toks = await pe_tokens(be, w, ids, 64, f"uwm-check-{len(out['starts'])}")
        log = (await be.agent(w.node).call("tail", id=w.id, bytes=4_000_000))["text"]
        um = re.search(r"PAVE UWM: path=(\S+) .*?load_s=([\d.]+) total_s=([\d.]+)", log)
        lw = re.search(r"Load weight end\. elapsed=([\d.]+) s", log)
        ref = toks if ref is None else ref
        r = {"mode": mode, "want": want, "physical_gpu": be.phys_gpus(node0, [g])[0], "startup_s": rec["startup_s"],
             "weight_load_s": float(lw.group(1)) if lw else None, "uwm_path": um.group(1) if um else None,
             "uwm_read_s": float(um.group(2)) if um else None, "tokens": len(toks), "tokens_equal": toks == ref}
        out["starts"].append(r)
        print("uwm", json.dumps(r), flush=True)
        await be._retire_worker(w, evacuate=False)
    out["status"] = (await be._uwm_call(node0, "status"))["entries"]
    print("uwm layouts", json.dumps([{k: e[k] for k in ("phys", "tp", "rank", "bytes", "valid")} for e in out["status"]]),
          flush=True)
    await be._uwm_stop()
    be.cfg["uwm"] = None
    out["ok"] = (all(r["tokens_equal"] and r["tokens"] == 64 for r in out["starts"])
                 and [r["uwm_path"] for r in out["starts"]] == [None, "host", "local", "peer"])
    print("uwm ok" if out["ok"] else "uwm FAIL", flush=True)
    return out


async def sp_checks(be, a, cluster, node0) -> dict:
    gpus = [int(x) for x in a.sp_gpus.split(",")]
    n = len(gpus)
    tmpl = f"DiT_VAE_Comb_SP{n}_Only"
    te = be._new_handle(raw_of(te_slots(cluster)[0]["node"], [], "TE_CPU", 0, ["TE"]))
    sp = be._new_handle(raw_of(node0, gpus, tmpl, n, ["DiT", "VAE"]))
    recs = await asyncio.gather(be._launch(te), be._launch(sp))
    out = {"template": tmpl, "node": node0, "gpus": gpus, "physical_gpus": be.phys_gpus(node0, gpus),
           "startup_s": recs[1]["startup_s"], "worker_load_s": recs[1]["worker_load_s"]}
    print("sp startup", json.dumps(out), flush=True)
    out["full"] = await full_request(be, "sp1", te, sp, sp)
    ref = out["full"]["sha256"]
    print("sp full request", json.dumps(out["full"]), flush=True)

    import types
    phys = [types.SimpleNamespace(uid=f"smoke-{w.id}") for w in (te, sp)]
    for p_, w in zip(phys, (te, sp)):
        be.by_physical[p_.uid] = w
    t0 = time.time()
    await be._warmup(phys)
    for p_ in phys:
        be.by_physical.pop(p_.uid, None)
    out["warmup_s"] = time.time() - t0
    print("sp warmup", out["warmup_s"], flush=True)

    # A VAE job arriving while a DiT job runs on the same n-GPU worker runs at the next step boundary.
    prompt, seed = "a small boat sails across a calm lake at sunset", 7
    for rid in ("sp2", "sp3"):
        res = await be._job(te, "TE", be._te_header(rid, prompt, seed))
        be._note_te(rid, te, res)
        await be._ensure_inputs(rid, "DiT", sp)
    res = await be._job(sp, "DiT", be._dit_header("sp2", sp, 0, "b0"))
    be._note_dit("sp2", sp, res)
    slow = {"fake_step_s": 0.05} if cluster.get("fake_speed") else {}     # fake workers: a DiT long enough to interleave
    steps, sent_at, vres, sha2, res3 = await dit_with_vae(be, sp, "sp3", "sp2", 3, slow)
    v3, sha3 = await vae_job(be, "sp3", sp, save=False)                  # the same VAE alone
    n_steps = int(be.video["num_inference_steps"])
    # worker clock: the VAE's compute ended before the DiT's, i.e. it ran at a step boundary of that DiT
    out["vae_during_dit"] = {"vae_sent_after_dit_steps": sent_at, "dit_s": res3["t_end"] - res3["t_start"],
                             "dit_steps_done_when_vae_ended": sum(1 for _, t in steps if t <= vres["t_end"]),
                             "vae_before_dit_end": sent_at < n_steps and vres["t_end"] < res3["t_end"],
                             "same_video": sha2 == ref and sha3 == ref}
    out["vae_during_dit"].update(overlap_metrics(steps, vres, v3["t_end"] - v3["t_start"]))
    print("sp vae during dit", json.dumps(out["vae_during_dit"]), flush=True)

    out["pause_resume"] = await full_request(be, "sp4", te, sp, sp, pause_at=10, resume_on=sp)
    out["pause_resume"]["same_video"] = out["pause_resume"]["sha256"] == ref
    print("sp pause/resume", json.dumps(out["pause_resume"]), flush=True)

    # The engine's pause message (end of a run; PAVE's migration): every rank stops at the next step boundary.
    res = await be._job(te, "TE", be._te_header("sp5", prompt, seed))
    be._note_te("sp5", te, res)
    await be._ensure_inputs("sp5", "DiT", sp)
    steps5 = []
    fut = be._start_job(sp, "DiT", dict(be._dit_header("sp5", sp, 0, "p0"), **slow), job_id="sp5.DiT.p0",
                        on_step=lambda h: steps5.append(h["step"]))
    while len(steps5) < 3 and not fut.done():
        await asyncio.sleep(0.02)
    asked_at = len(steps5)
    be._ctl_send(sp, {"op": "pause", "job": "sp5.DiT.p0"})
    res5 = await fut
    be._note_dit("sp5", sp, res5)
    k = int(res5["step"]) if res5["op"] == "paused" else None
    if k is not None:
        await be._ensure_inputs("sp5", "DiT", sp)
        res5 = await be._job(sp, "DiT", be._dit_header("sp5", sp, k, "p1"))
        be._note_dit("sp5", sp, res5)
    _, sha5 = await vae_job(be, "sp5", sp, save=False)
    out["pause_message"] = {"asked_after_steps": asked_at, "paused_at": k, "same_video": sha5 == ref}
    print("sp pause message", json.dumps(out["pause_message"]), flush=True)
    out["ok"] = bool(ref) and out["vae_during_dit"]["vae_before_dit_end"] and out["vae_during_dit"]["same_video"] \
        and out["pause_resume"]["same_video"] and k is not None and out["pause_message"]["same_video"]
    await asyncio.gather(*(be._retire_worker(w, evacuate=False) for w in (te, sp)))
    print("sp ok" if out["ok"] else "sp FAILED", flush=True)
    return out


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
            taken = {a.gpu0} | ({a.gpu1} if node1 == node0 else set())
            extra = [be._new_handle(raw_of(node0, [g], "DiT_VAE_Comb_SP1_Only", 1, ["DiT", "VAE"]))
                     for g in dict.fromkeys(int(x) for x in a.warmup_gpus.split(",") if x.strip()) if g not in taken]
            if extra:
                await asyncio.gather(*(be._launch(w) for w in extra))
            ws = [te, d0, d1, *extra]
            phys = [types.SimpleNamespace(uid=f"smoke-{w.id}") for w in ws]
            for p_, w in zip(phys, ws):
                be.by_physical[p_.uid] = w
            modes = a.warmup_modes.split(",")
            if len(modes) > 1:          # compare on warm workers: one untimed round first
                await be._warmup(phys)
            out["warmup_s"] = {}
            for mode in modes:
                be.cfg["warmup"] = mode
                t0 = time.time()
                await be._warmup(phys)
                out["warmup_s"][mode] = round(time.time() - t0, 3)
                print("warmup", mode, f"dit_workers={len(ws) - 1}", out["warmup_s"][mode], flush=True)
            for p_ in phys:
                be.by_physical.pop(p_.uid, None)
            if extra:
                await asyncio.gather(*(be._retire_worker(w, evacuate=False) for w in extra))
        if "migrate" in steps:
            out["migrate"] = await full_request(be, "smoke2", te, d0, d1, pause_at=10, resume_on=d1)
            out["migrate"]["same_video_as_uninterrupted"] = out["migrate"]["sha256"] == out["diffusion"]["sha256"]
            out["migrate"]["cross_machine"] = node0 != node1
            print("migrate", json.dumps(out["migrate"]), flush=True)
        await asyncio.gather(*(be._retire_worker(w, evacuate=False) for w in (te, d0, d1)))
    if "overlap" in steps:
        out["overlap"] = await overlap_checks(be, a, cluster, node0)
    if "sp" in steps:
        out["sp"] = await sp_checks(be, a, cluster, node0)
    if "spload" in steps:
        out["spload"] = await spload_checks(be, a, cluster, node0)
    if "uwm" in steps:
        out["uwm"] = await uwm_checks(be, a, cluster, node0)
    if "split" in steps:
        out["split"] = await split_checks(be, a, cluster, node0, node1)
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


def merge(base: dict, patch: dict) -> dict:
    """Merge patch into base: nested dicts key by key, anything else replaced."""
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            merge(base[k], v)
        else:
            base[k] = v
    return base


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", required=True)
    ap.add_argument("--patch", action="append", default=[], help="JSON merged into the cluster file (dicts merge "
                    "key by key), e.g. '{\"env\": {\"PYTORCH_CUDA_ALLOC_CONF\": \"expandable_segments:True\"}}'")
    ap.add_argument("--pipeline", default="HY_W21")
    ap.add_argument("--steps", default="agents,diffusion,noise,warmup,migrate,pe")
    ap.add_argument("--node0", default=None)
    ap.add_argument("--node1", default=None)
    ap.add_argument("--gpu0", type=int, default=0)
    ap.add_argument("--gpu1", type=int, default=1)
    ap.add_argument("--sp-gpus", default="0,1", help="step sp: GPUs of node0 (cluster numbering) for the n-GPU worker")
    ap.add_argument("--load-modes", default="default,rank0-broadcast", help="step spload: weight-load modes to start "
                    "the n-GPU worker with, in this order")
    ap.add_argument("--warmup-gpus", default="", help="step warmup: more one-GPU DiT+VAE workers on these GPUs of node0 "
                    "(cluster numbering), besides the ones on --gpu0 and --gpu1")
    ap.add_argument("--warmup-modes", default="parallel", help="step warmup: comma list of parallel, serial; with two "
                    "or more, one untimed round runs first so each mode is timed on warm workers")
    ap.add_argument("--out", default="/tmp/pave_ae")
    a = ap.parse_args(argv)
    cluster = json.loads(Path(a.cluster).read_text())
    for patch in a.patch:
        merge(cluster, json.loads(patch))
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
