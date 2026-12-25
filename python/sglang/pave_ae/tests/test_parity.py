"""Parity: LiveEngine + ProfileBackend on the virtual clock must reproduce OsdiSimulator exactly.

python -m sglang.pave_ae.tests.test_parity [--quick]   (orchestrator-only machines: PYTHONPATH=<dir with a pave_ae link> python -m pave_ae.tests.test_parity)

Compared per run: every request's finish time and stage progress, every attempt (lane, enter/start/exit times,
exit reason, progress on exit), every configuration change (detected/launch/ready/completed times, levels,
migrated requests), and the summary metrics (attainment at 5x the idle latency, p50/p99, flips).
"""
from __future__ import annotations

import argparse
import sys
import time

from ..backends.profile import ProfileBackend
from ..clock import run_virtual
from ..engine import LiveEngine
from ..experiment import (POLICIES, build_policy, case_of, load_requests, make_spec, simulate_reference,
                                       slo_of)
from ..journal import NullJournal
from pave_sim.osdi.run import summarize

ATTEMPT_KEYS = ("request_id", "stage", "lane_uid", "placement_id", "enter_s", "start_s", "exit_s", "exit_reason",
                "generated_on_exit", "steps_on_exit", "queue_insertion")


def run_live(pipeline, policy, rate, seed, journal=None, stop_rule=False):
    settings, case, ladder = case_of(pipeline)
    req = load_requests(pipeline, rate, seed)
    pol = build_policy(pipeline, policy)
    spec = make_spec(pipeline, pol, req.rate_req_min, seed)

    async def go(clock):
        backend = ProfileBackend(clock)
        kwargs = {}
        if stop_rule:
            from ..experiment import stop_time_s
            from pave_sim.timing import ticks
            scored = [i for i, t, *_ in req.plan.rows if req.measure_start_s <= t / 1e9 < req.measure_end_s]
            kwargs = dict(scored_ids=scored, stop_tick=ticks(stop_time_s(req)))
        eng = LiveEngine(settings, spec, case, req.plan, journal or NullJournal(), run_id=f"live-{pipeline}-{policy}-{rate:g}-s{seed}",
                         controller=pol.controller, initial_instances=pol.initial_instances, ladder=ladder,
                         weight_fn=pol.weight_fn, max_events=20_000_000, backend=backend, **kwargs)
        result = await eng.run_async()
        return eng, result
    return run_virtual(go), req


def diff(a, b, path="", out=None, limit=20):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            diff(a.get(k), b.get(k), f"{path}.{k}", out, limit)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def flip_view(f):
    return {"direction": f["direction"], "detected_s": f["detected_s"], "completed_s": f["completed_s"],
            "from": f.get("from_level"), "to": f.get("to_level"),
            "groups": [{"sources": g["source_uids"], "launch": g["launch_started_s"], "ready": g["ready_s"],
                        "running": g["migrated_running"], "waiting": g["migrated_waiting"],
                        "targets": [t["instance_uid"] for t in g["targets"]]} for g in f["groups"]]}


def compare(pipeline, policy, rate, seed=8):
    t0 = time.perf_counter()
    sim, ref, req = simulate_reference(pipeline, policy, rate, seed)
    t1 = time.perf_counter()
    (eng, live), _ = run_live(pipeline, policy, rate, seed)
    t2 = time.perf_counter()
    problems = []
    problems += diff([(r["id"], r["finished_s"], r["generated"], r["steps"]) for r in ref["requests"]],
                     [(r["id"], r["finished_s"], r["generated"], r["steps"]) for r in live["requests"]], "requests")
    problems += diff([{k: a.get(k) for k in ATTEMPT_KEYS} for a in ref["attempts"]],
                     [{k: a.get(k) for k in ATTEMPT_KEYS} for a in live["attempts"]], "attempts")
    problems += diff([flip_view(f) for f in ref["flips"]], [flip_view(f) for f in live["flips"]], "flips")
    problems += diff(ref["level_log"], live["level_log"], "level_log")
    slo = slo_of(pipeline)
    s_ref, _ = summarize(ref, req.plan, slo, sim.ladder)
    s_live, _ = summarize(live, req.plan, slo, eng.ladder)
    keys = ("attainment", "latency_p50_s", "latency_p99_s", "flips", "flips_total", "requests")
    problems += diff({k: s_ref[k] for k in keys}, {k: s_live[k] for k in keys}, "summary")
    return {"pipeline": pipeline, "policy": policy, "rate": rate, "ok": not problems, "problems": problems,
            "attain5": s_live["attainment"]["5"], "flips": s_live["flips_total"], "requests": len(live["requests"]),
            "attempts": len(live["attempts"]), "sim_s": t1 - t0, "live_s": t2 - t1, "loop": live["loop_stats"],
            "backend": eng.backend.manifest()}


CASES_QUICK = [("HY_W21", 1.2), ("QW_W22", 1.45)]
CASES_FULL = [("HY_W21", 1.05), ("HY_W21", 1.2), ("QW_W22", 1.25), ("QW_W22", 1.45)]


def test_parity_quick():
    for pipeline, rate in CASES_QUICK:
        for policy in POLICIES:
            r = compare(pipeline, policy, rate)
            assert r["ok"], r["problems"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--pipelines", nargs="*")
    ap.add_argument("--policies", nargs="*", default=list(POLICIES))
    ap.add_argument("--seed", type=int, default=8)
    a = ap.parse_args(argv)
    cases = CASES_QUICK if a.quick else CASES_FULL
    if a.pipelines:
        cases = [c for c in cases if c[0] in a.pipelines]
    bad = 0
    for pipeline, rate in cases:
        for policy in a.policies:
            r = compare(pipeline, policy, rate, a.seed)
            bad += not r["ok"]
            print(f"{'OK  ' if r['ok'] else 'FAIL'} {pipeline} {policy:<10} rate {rate:<5} attain@5x {r['attain5']:.4f} "
                  f"flips {r['flips']:>2} attempts {r['attempts']:>5} sim {r['sim_s']:.1f}s live {r['live_s']:.1f}s "
                  f"pauses {r['backend']['counts']['pause']}", flush=True)
            for p in r["problems"][:8]:
                print("     ", p)
    print("ALL OK" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
