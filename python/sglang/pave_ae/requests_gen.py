"""Request lists for the real-machine trace (warm-up 10 min short, 5 min short, 20 min long; Poisson arrivals).

Bit-identical to the simulator's build_requests for the "shift" trace (checked against the exported CSVs).
After re-profiling a cluster, C0 (level-0 capacity at the typical length) changes, so the absolute rates change
while the allocations, rate fractions, seeds and lengths stay the same:

python -m sglang.pave_ae.requests_gen --seed 8 --pipelines HY_W21 QW_W22 --out <dir> [--c0-from-profiles]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from .experiment import case_of, settings_file

from pave_sim.osdi.run import PIPELINES, shift_labels  # noqa: E402
from pave_sim.osdi.workload import poisson_ticks, vote_requests  # noqa: E402

FAMILY = {"HY_W21": "HY", "HY_W22": "HY", "QW_W21": "QW", "QW_W22": "QW"}


def c0_from_profiles(pipeline: str) -> float:
    """C0 = level-0 capacity (req/min) at the typical PE length, from the current profiles (plan4.c0)."""
    _, _, ladder = case_of(pipeline)
    return round(60 * ladder.caps(PIPELINES[pipeline]["lo"])[0], 4)


def build(pipeline: str, rate_frac: float, seed: int, C0: float):
    tr = settings_file()["trace"]
    P = PIPELINES[pipeline]
    warm, short_s, long_s = float(tr["warmup_s"]), float(tr["short_s"]), float(tr["long_s"])
    dur = warm + short_s + long_s
    rate = round(rate_frac * C0, 4)
    times = poisson_ticks(rate, seed, dur)
    rows = shift_labels(dur, warm + short_s, window_s=10.0)
    meta = {"shift": {"short_s": short_s, "long_s": long_s}, "measure_start_s": warm, "measure_end_s": dur}
    long_len = int(tr["long_len"][FAMILY[pipeline]])
    return vote_requests(rows, times, P["inp"], P["lo"], long_len, rate, dur, meta)


def write(plan, path: Path) -> int:
    ms, me = plan.meta["measure_start_s"], plan.meta["measure_end_s"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["request_id", "arrival_ns", "arrival_s", "input_tokens", "pe_rewrite_tokens", "phase", "scored"])
        for i, t, inp, out, kind in plan.rows:
            a = t / 1e9
            w.writerow([i, t, f"{a:.9f}", inp, out, kind.lower(), int(ms <= a < me)])
    return sum(ms <= t / 1e9 < me for _, t, _, _, _ in plan.rows)


def main(argv=None):
    s = settings_file()
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=s["seed"])
    ap.add_argument("--pipelines", nargs="*", default=s["default_pipelines"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--c0-from-profiles", action="store_true", help="recompute C0 from the profiles in PAVE_AE_INPUTS")
    a = ap.parse_args(argv)
    out = Path(a.out) / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    index, c0s = [], {}
    for p in a.pipelines:
        C0 = c0_from_profiles(p) if a.c0_from_profiles else float(s["C0_req_min"][p])
        c0s[p] = C0
        for frac in s["rates_x_C0"][p]:
            plan = build(p, frac, a.seed, C0)
            name = f"{p}_rate{frac:g}xC0_seed{a.seed}.csv"
            scored = write(plan, out / name)
            index.append({"pipeline": p, "rate_frac": frac, "rate_req_min": plan.rate, "file": name,
                          "requests_total": len(plan.rows), "scored": scored})
    with open(out / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)
    (out / "c0.json").write_text(json.dumps({"C0_req_min": c0s, "inputs": os.environ.get("PAVE_AE_INPUTS", "assets/inputs"),
                                             "seed": a.seed}, indent=1))
    print(json.dumps(c0s), len(index), "files ->", out)


if __name__ == "__main__":
    main()
