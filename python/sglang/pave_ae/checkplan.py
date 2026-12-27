# SPDX-License-Identifier: Apache-2.0
"""A function-check plan: each policy once on one pipeline at one rate, with the simulator's predictions.

Uses the inputs and request files of PAVE_AE_INPUTS / PAVE_AE_REQUESTS (a re-profiled, resolved check cluster), so
the predicted columns match what the real runs on that cluster should give. Helix- and Cornserve-style need the
case's plans first (`resolve menu`).

    PAVE_AE_INPUTS=inQW74 PAVE_AE_REQUESTS=reqQW74 python -m sglang.pave_ae.checkplan --pipeline QW_W22 \\
        --rate 0.9 --note "RTX 5090 7+4" --out plans/rtx5090_7p4_QW_W22_all6.csv
"""
from __future__ import annotations

import argparse
import csv

from .experiment import POLICIES, case_of, settings_file, simulate_reference, slo_of, stop_time_s
from .summary import summarize_live

WHAT = {"static_low": "no flips",
        "pave": "flips DiT->PE with DiT request migration",
        "helix": "fixed plan for the trace mean rewrite length (the case's menu), no flips",
        "dynamollm": "flips DiT->PE without migration (drained)",
        "splitwise": "conversions both ways, PE->DiT of an idle PE included (drained, no migration)",
        "cornserve": "redeploys from the case's menu (drained; PE restarts)"}
COLS = ["run_no", "pipeline", "policy", "params", "rate_frac_C0", "rate_req_min", "seed", "request_file", "slo_s",
        "predicted_run_min", "cum_hours_in_pipeline", "sim_scored_requests", "sim_attain_m5", "sim_stop_s", "sim_flips",
        "sim_latency_p50_s", "sim_latency_p99_s", "real_scored_requests", "real_attain_m5", "real_stop_s", "real_flips",
        "real_latency_p50_s", "real_latency_p99_s", "notes"]


def rows_for(pipeline: str, rate: float, seed: int, policies, note: str) -> list[dict]:
    _, _, ladder = case_of(pipeline)
    slo = slo_of(pipeline)
    rows, cum = [], 0.0
    for i, pol in enumerate(policies, 1):
        sim, ref, req = simulate_reference(pipeline, pol, rate, seed)
        scored = {r for r, t, *_ in req.plan.rows if req.measure_start_s <= t / 1e9 < req.measure_end_s}
        fin = [r["finished_s"] for r in ref["requests"] if r["id"] in scored]
        stop = min(stop_time_s(req), max(fin)) if None not in fin else stop_time_s(req)
        s, _ = summarize_live({**ref, "stop_reason": "simulation"}, req, slo, ladder)
        run_min = stop / 60 + 2.0
        cum += run_min / 60
        rows.append({"run_no": i, "pipeline": pipeline, "policy": pol,
                     "params": settings_file()["best_params"].get(f"{pipeline}|{pol}", ""), "rate_frac_C0": rate,
                     "rate_req_min": req.rate_req_min, "seed": seed, "request_file": req.path.name,
                     "slo_s": round(5 * slo["L0_s"], 1), "predicted_run_min": round(run_min, 1),
                     "cum_hours_in_pipeline": round(cum, 2), "sim_scored_requests": s["scored_requests"],
                     "sim_attain_m5": round(s["attain_main"], 4), "sim_stop_s": round(stop, 1), "sim_flips": s["flips"],
                     "sim_latency_p50_s": round(s["latency_p50_s"], 1), "sim_latency_p99_s": round(s["latency_p99_s"], 1),
                     "notes": f"{note} function check of every policy: {WHAT[pol]}"
                              + ("" if pol in ("static_low", "helix") else
                                 f" (simulator: {s['flips']} flip{'' if s['flips'] == 1 else 's'})")})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--rate", type=float, default=0.9, help="multiple of C0 (one of the generated request rates)")
    ap.add_argument("--seed", type=int, default=8)
    ap.add_argument("--policies", nargs="*", default=["static_low", "pave", "helix", "dynamollm", "splitwise", "cornserve"],
                    choices=list(POLICIES))
    ap.add_argument("--note", default="check cluster")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = rows_for(a.pipeline, a.rate, a.seed, a.policies, a.note)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["policy"], "attain", r["sim_attain_m5"], "stop", r["sim_stop_s"], "flips", r["sim_flips"],
              "run min", r["predicted_run_min"])
    print(f"{len(rows)} runs, about {rows[-1]['cum_hours_in_pipeline']} h -> {a.out}")


if __name__ == "__main__":
    main()
