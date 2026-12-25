"""Check 6.2: invariants on the raw outputs of a run (independent of the engine's own runtime checks)."""
from __future__ import annotations

from collections import defaultdict

STAGE_ORDER = ("PE", "TE", "DiT", "VAE")
EPS = 1e-9


def check(result: dict, gpu_total: int | None = 16) -> dict:
    errors = []
    reqs = {r["id"]: r for r in result["requests"]}
    # 1. conservation: every request completes exactly once, after arriving
    for r in reqs.values():
        if r["finished_s"] is None or r["finished_s"] + EPS < r["arrival_s"]:
            errors.append(f"request {r['id']} not finished or finished before arrival")
    by_req = defaultdict(list)
    for a in result["attempts"]:
        by_req[a["request_id"]].append(a)
    if set(by_req) != set(reqs):
        errors.append("attempts do not cover exactly the arrived requests")
    # 2. stage order, monotone timestamps, non-negative waits, progress conservation
    for rid, atts in by_req.items():
        r = reqs[rid]
        atts = sorted(atts, key=lambda a: a["attempt_id"])
        last_done, stage_pos, gen, steps = r["arrival_s"], 0, 0, 0
        done_stages = []
        for a in atts:
            if a["enter_s"] + EPS < last_done:
                errors.append(f"req {rid}: {a['stage']} entered before previous stage ended")
            if a["start_s"] is not None and a["start_s"] + EPS < a["enter_s"]:
                errors.append(f"req {rid}: negative wait at {a['stage']}")
            if a["exit_s"] is not None and a["start_s"] is not None and a["exit_s"] + EPS < a["start_s"]:
                errors.append(f"req {rid}: exit before start at {a['stage']}")
            if STAGE_ORDER.index(a["stage"]) != len(done_stages):
                errors.append(f"req {rid}: stage {a['stage']} out of order")
            if a["stage"] == "PE":
                if a.get("generated_on_enter", 0) < gen:
                    errors.append(f"req {rid}: PE progress went backwards")
                gen = a.get("generated_on_exit", gen) if a.get("exit_reason") else gen
            if a["stage"] == "DiT":
                if a.get("steps_on_enter", 0) < steps:
                    errors.append(f"req {rid}: DiT steps went backwards")
                steps = a.get("steps_on_exit", steps) if a.get("exit_reason") else steps
            if a.get("exit_reason") == "completed":
                done_stages.append(a["stage"])
                last_done = a["exit_s"]
        if done_stages != list(STAGE_ORDER):
            errors.append(f"req {rid}: completed stages {done_stages}")
        if abs(last_done - r["finished_s"]) > 1e-6:
            errors.append(f"req {rid}: finish time != VAE completion")
        pe_work = sum(a.get("executed_work", 0) for a in atts if a["stage"] == "PE")
        dit_work = sum(a.get("executed_work", 0) for a in atts if a["stage"] == "DiT")
        if pe_work != r["output_tokens"]:
            errors.append(f"req {rid}: PE executed {pe_work} tokens of {r['output_tokens']}")
        if abs(dit_work - 50) > 1e-9:
            errors.append(f"req {rid}: DiT executed {dit_work} steps")
    # 3. batch size 1: executions on one lane never overlap
    lanes = defaultdict(list)
    for a in result["attempts"]:
        if a["start_s"] is not None and a["exit_s"] is not None:
            lanes[a["lane_uid"]].append((a["start_s"], a["exit_s"], a["request_id"]))
    for uid, iv in lanes.items():
        iv.sort()
        for (s1, e1, r1), (s2, e2, r2) in zip(iv, iv[1:]):
            if s2 + EPS < e1:
                errors.append(f"lane {uid}: requests {r1} and {r2} overlap")
    # 4. GPU ownership: at any time each GPU has at most one live instance; GPU count constant
    events = []
    for inst in result["instances"]:
        if inst["raw"]["hardware"] == "CPU":
            continue
        end = inst["retired_s"] if inst["retired_s"] is not None else float("inf")
        for g in inst["raw"]["gpu_ids"]:
            events.append(((inst["raw"]["node"], g), inst["created_s"], end, inst["uid"]))
    per_gpu = defaultdict(list)
    for gpu, s, e, uid in events:
        per_gpu[gpu].append((s, e, uid))
    for gpu, iv in per_gpu.items():
        iv.sort()
        for (s1, e1, u1), (s2, e2, u2) in zip(iv, iv[1:]):
            if s2 + EPS < e1:
                errors.append(f"GPU {gpu}: {u1} and {u2} overlap")
    if gpu_total is not None and len(per_gpu) != gpu_total:
        errors.append(f"{len(per_gpu)} GPUs used, expected {gpu_total}")
    final = sum(1 for gpu, iv in per_gpu.items() if any(e == float('inf') for _, e, _ in iv))
    if gpu_total is not None and final != gpu_total:
        errors.append(f"{final} GPUs owned at the end, expected {gpu_total}")
    # diagnostic (not an invariant under bind-at-entry routing): waiting while a same-stage instance sat idle
    return {"ok": not errors, "errors": errors[:20], "error_count": len(errors), "requests": len(reqs),
            "attempts": len(result["attempts"]), "flips": len(result["flips"])}


def idle_while_waiting(result: dict) -> dict:
    """Total request-seconds spent waiting in a queue while another ready instance of the same stage was idle.
    Bind-at-entry routing (all policies here) can produce this; we report it, we do not forbid it."""
    busy = defaultdict(list)
    for a in result["attempts"]:
        if a["start_s"] is not None and a["exit_s"] is not None:
            busy[(a["stage"], a["lane_uid"])].append((a["start_s"], a["exit_s"]))
    alive = {}
    for inst in result["instances"]:
        alive[inst["uid"]] = (inst["ready_s"] if inst["ready_s"] is not None else float("inf"), inst["retired_s"] if inst["retired_s"] is not None else float("inf"))
    total, worst = 0.0, 0.0
    for a in result["attempts"]:
        if a["start_s"] is None or a["start_s"] - a["enter_s"] <= 1e-6:
            continue
        lo, hi = a["enter_s"], a["start_s"]
        idle_any = 0.0
        for (stage, lane), iv in busy.items():
            if stage != a["stage"] or lane == a["lane_uid"]:
                continue
            inst = lane.split("/")[0]
            r0, r1 = alive.get(inst, (0, float("inf")))
            w0, w1 = max(lo, r0), min(hi, r1)
            if w1 <= w0:
                continue
            busy_t = sum(max(0.0, min(e, w1) - max(s, w0)) for s, e in iv)
            idle_any = max(idle_any, (w1 - w0) - busy_t)
        total += idle_any
        worst = max(worst, idle_any)
    return {"request_seconds": total, "worst_single_s": worst}
