"""Human-readable tables from raw run directories: runs.csv and goodput.csv (DistServe-style goodput).

usage: python -m pave_sim.osdi.aggregate --raw <raw/step dir> --out <summary/step dir> [--targets 0.9 0.99]
goodput = largest arrival rate whose SLO attainment is >= target. Rates are scanned upward; between the last passing
and the first failing grid point the crossing is linearly interpolated (goodput_interp); goodput_grid is the last passing
grid rate. Below the lowest rate -> 0 with flag 'below_grid'; all rates pass -> flag 'above_grid'.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

M_LIST = ("2", "2.5", "3", "5", "10")


def flat_trace(t):
    return f"{t['kind']}:h{t.get('hour')}" + (f":w{t['window_s']:g}" if "window_s" in t else "") + (f":L{t['long_len']}" if "long_len" in t else "") + (f":{t['mapping']}" if "mapping" in t else "") + (f":len{t['length']}" if "length" in t else "") + (f":H{t['hours']}" if "hours" in t else "")


def row_of(s):
    c = s["config"]
    r = {"run_id": s["run_id"], "pipeline": c["pipeline"], "policy": c["policy"], "variant": c.get("variant", ""),
         "trace": flat_trace(c["trace"]), "trace_kind": c["trace"]["kind"], "hour": c["trace"].get("hour"), "trace_hours": c["trace"].get("hours", 1),
         "window_s": c["trace"].get("window_s"), "long_len": c["trace"].get("long_len"), "mapping": c["trace"].get("mapping"),
         "rate_req_min": c["rate"], "seed": c["arrival"].get("seed"), "arrival": c["arrival"]["kind"],
         "params": json.dumps(c.get("params", {}), sort_keys=True), "overrides": json.dumps(c.get("overrides", {}), sort_keys=True),
         "routing": s["spec"]["routing"], "migrate": s["spec"]["migrate"], "source_selection": s["spec"]["source_selection"],
         "requests": s["requests"], "throughput_window_req_min": s["throughput_window_req_min"], "drain_end_s": s["drain_end_s"],
         "latency_mean_s": s["latency_mean_s"], "latency_p50_s": s["latency_p50_s"], "latency_p90_s": s["latency_p90_s"],
         "latency_p99_s": s["latency_p99_s"], "slo_base_s": s["slo_base_s"], "flips": s["flips"], "flips_add_pe": s["flips_add_pe"],
         "flips_remove_pe": s["flips_remove_pe"], "flips_redeploy": s["flips_redeploy"], "pe_length_mean": s["pe_length_mean"],
         "long_fraction": s["long_fraction"], "level_time_share": json.dumps(s["level_time_share"], sort_keys=True),
         "wait_PE_mean_s": s["stage_wait"]["PE"]["mean_s"], "wait_DiT_mean_s": s["stage_wait"]["DiT"]["mean_s"],
         "wall_s": s["wall_s"], "commit": c.get("code")}
    for m in M_LIST:
        r[f"attain_m{m}"] = s["attainment"][m]
    r["attainment_by_hour"] = json.dumps(s.get("attainment_by_hour", {}), sort_keys=True)
    return r


def goodput_max_passing(rates, att, target):
    """DistServe-style goodput: the maximum request rate at which attainment >= target.
    Takes the highest grid rate that passes (so an isolated dip at a lower rate does not zero the result),
    then interpolates linearly towards the next grid rate if that one fails."""
    order = np.argsort(rates)
    r, a = np.asarray(rates)[order], np.asarray(att)[order]
    ok = np.where(a >= target)[0]
    if len(ok) == 0:
        return 0.0, 0.0, "below_grid"
    i = ok[-1]
    if i == len(r) - 1:
        return float(r[-1]), float(r[-1]), "above_grid"
    g = r[i] + (a[i] - target) / (a[i] - a[i + 1]) * (r[i + 1] - r[i])
    return float(g), float(r[i]), ("dip_below" if (a[:i] < target).any() else "")


def goodput(rates, att, target):
    order = np.argsort(rates)
    r, a = np.asarray(rates)[order], np.asarray(att)[order]
    if a[0] < target:
        return 0.0, 0.0, "below_grid"
    for i in range(1, len(r)):
        if a[i] < target:
            g = r[i - 1] + (a[i - 1] - target) / (a[i - 1] - a[i]) * (r[i] - r[i - 1])
            return float(g), float(r[i - 1]), ""
    return float(r[-1]), float(r[-1]), "above_grid"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", nargs="*", type=float, default=[0.9, 0.99])
    ap.add_argument("--definition", choices=["max_passing", "first_crossing"], default="max_passing")
    ap.add_argument("--from-runs", help="recompute goodput.csv from an existing runs.csv instead of raw run folders")
    a = ap.parse_args(argv)
    raw, out = (Path(a.raw) if a.raw else None), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gfun = goodput_max_passing if a.definition == "max_passing" else goodput
    if a.from_runs:
        with open(a.from_runs, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            r["rate_req_min"] = float(r["rate_req_min"]); r["variant"] = r["variant"] or ""
            for m in M_LIST:
                r[f"attain_m{m}"] = float(r[f"attain_m{m}"])
    else:
        rows = []
        for f in sorted(raw.glob("*/summary.json")):
            rows.append(row_of(json.loads(f.read_text())))
        if not rows:
            raise SystemExit("no runs")
        keys = list(rows[0])
        with open(out / "runs.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["pipeline"], r["trace"], r["policy"], r["variant"], r["params"], r["overrides"])
        groups[key][r["seed"]].append(r)
    gp = []
    for key, seeds in sorted(groups.items()):
        for m in M_LIST:
            for t in a.targets:
                vals, grids, flags = [], [], []
                for seed, rs in sorted(seeds.items()):
                    if len(rs) < 2:
                        continue
                    g, gg, fl = gfun([x["rate_req_min"] for x in rs], [x[f"attain_m{m}"] for x in rs], t)
                    vals.append(g); grids.append(gg); flags.append(fl)
                if not vals:
                    continue
                gp.append({"pipeline": key[0], "trace": key[1], "policy": key[2], "variant": key[3], "params": key[4], "overrides": key[5],
                           "slo_multiple": m, "target": t, "seeds": len(vals), "goodput_interp_mean": float(np.mean(vals)),
                           "goodput_interp_min": float(np.min(vals)), "goodput_interp_max": float(np.max(vals)),
                           "goodput_grid_mean": float(np.mean(grids)), "flags": ";".join(sorted(set(f for f in flags if f))), "definition": a.definition})
    if gp:
        with open(out / "goodput.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(gp[0])); w.writeheader(); w.writerows(gp)
    print(f"{len(rows)} runs -> runs.csv; {len(gp)} goodput rows")


if __name__ == "__main__":
    main()
