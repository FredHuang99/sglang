"""Job matrices for each step of the plan. Writes JSONL job files consumed by batch.py.

usage: python -m pave_sim.osdi.matrix step2 --inputs <inputs> --out jobs_step2.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .run import PIPELINES, azure, load_case
from .workload import vote_windows

STEP2_POLICIES = ("static_low", "helix", "static_peak", "pave")


def week_mean_length(inputs: str, pipeline: str, window_s: float = 60.0) -> float:
    az = azure(inputs)
    long_w = total = 0
    for h in range(168):
        rows = vote_windows(az, h, window_s)
        long_w += sum(r["resolved"] == "Long" for r in rows)
        total += len(rows)
    P = PIPELINES[pipeline]
    return P["lo"] + (P["hi"] - P["lo"]) * long_w / total


def start_capacity_req_min(inputs: str, pipeline: str) -> float:
    settings, case, ladder = load_case(inputs, pipeline, "hardware_matched", "interp")
    return 60 * ladder.caps(PIPELINES[pipeline]["lo"])[0]


def step2(inputs: str) -> list[dict]:
    jobs = []
    for p in PIPELINES:
        rate = round(0.8 * start_capacity_req_min(inputs, p), 2)
        L_week = round(week_mean_length(inputs, p))
        for h in range(168):
            for pol in STEP2_POLICIES:
                c = {"pipeline": p, "policy": pol, "rate": rate, "trace": {"kind": "vote", "hour": h, "window_s": 60},
                     "arrival": {"kind": "poisson", "seed": 0}}
                if pol == "helix":
                    c["params"] = {"plan_length": L_week}
                jobs.append(c)
    return jobs


STEP2B_FRACTIONS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6)  # W22 pipelines saturate above 1.2x at m=3 (local test, hours 56-57)


def step2b(inputs: str) -> list[dict]:
    """Per-hour goodput sweep for hour selection: 168 hours x 4 pipelines x 4 policies x 10 rates (fractions of start capacity), seed 0."""
    jobs = []
    for p in PIPELINES:
        cap = start_capacity_req_min(inputs, p)
        L_week = round(week_mean_length(inputs, p))
        for h in range(168):
            for pol in STEP2_POLICIES:
                for f in STEP2B_FRACTIONS:
                    c = {"pipeline": p, "policy": pol, "rate": round(f * cap, 2), "trace": {"kind": "vote", "hour": h, "window_s": 60},
                         "arrival": {"kind": "poisson", "seed": 0}}
                    if pol == "helix":
                        c["params"] = {"plan_length": L_week}
                    jobs.append(c)
    return jobs


STEP2C_ROUTING = (("static_low", "ec_routing", {"routing": "estimated_completion"}),
                  ("helix", "ec_routing", {"routing": "estimated_completion"}),
                  ("static_peak", "ec_routing", {"routing": "estimated_completion"}),
                  ("pave", "jsq_routing", {"routing": "shortest_queue"}))
STEP2C_WINDOWS = (28, 51, 52)   # consecutive 3-hour windows where low / Helix / peak each lead one hour (step 2b, m=3, 90%)
STEP2C_SEEDS = (0, 1, 2)


def step2c(inputs: str) -> list[dict]:
    """Two follow-ups agreed 12-02 after step 2b.
    A routing split: every hour, the three fixed setups with PAVE's routing and PAVE with shortest-queue routing (seed 0, 10 rates).
    B 3-hour check: the three rule windows as real 3-hour traces, 4 standard policies, 10 rates, seeds 0-2."""
    jobs = []
    for p in PIPELINES:
        cap = start_capacity_req_min(inputs, p)
        L_week = round(week_mean_length(inputs, p))
        for h in range(168):
            for pol, variant, ov in STEP2C_ROUTING:
                for f in STEP2B_FRACTIONS:
                    c = {"pipeline": p, "policy": pol, "variant": variant, "overrides": ov, "rate": round(f * cap, 2),
                         "trace": {"kind": "vote", "hour": h, "window_s": 60}, "arrival": {"kind": "poisson", "seed": 0}}
                    if pol == "helix":
                        c["params"] = {"plan_length": L_week}
                    jobs.append(c)
        for h in STEP2C_WINDOWS:
            for pol in STEP2_POLICIES:
                for f in STEP2B_FRACTIONS:
                    for sd in STEP2C_SEEDS:
                        c = {"pipeline": p, "policy": pol, "rate": round(f * cap, 2), "trace": {"kind": "vote", "hour": h, "window_s": 60, "hours": 3},
                             "arrival": {"kind": "poisson", "seed": sd}}
                        if pol == "helix":
                            c["params"] = {"plan_length": L_week}
                        jobs.append(c)
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    inputs = str(Path(a.inputs).resolve())
    jobs = {"step2": step2, "step2b": step2b, "step2c": step2c}[a.step](inputs)
    Path(a.out).write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs))
    print(len(jobs), "jobs ->", a.out)


if __name__ == "__main__":
    main()
