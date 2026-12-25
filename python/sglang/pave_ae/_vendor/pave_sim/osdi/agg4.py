"""Plan v4 human-readable tables (plan section 10.3): runs.csv, goodput.csv, goodput_agg.csv, gains.csv.

usage: python -m pave_sim.osdi.agg4 --raw <raw/<exp> dir> --out <summary/<exp> dir> [--ref-runs <other runs.csv> ...]
goodput (DistServe): the largest arrival rate whose SLO attainment >= target (highest passing grid rate, linearly
interpolated towards the next one). Computed per seed on the grid G16 and, where all its rates were run, on GF.
goodput_pooled: the same on the attainment curve that merges the 5 seeds' requests at each rate.
gains: paired by seed, gain = goodput_a / goodput_b - 1 for each seed; mean and a 95% bootstrap interval over seeds.
--ref-runs adds rows from another experiment's runs.csv (E6 uses E1's full PAVE as its reference; only G16 rates)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .aggregate import goodput_max_passing
from .plan4 import G16, GF

M_LIST = (2.0, 2.5, 3.0, 5.0, 10.0)
M_EXTRA = (1.5, 4.0, 7.5)
TARGETS = (0.9, 0.99)
RUN_COLS = ["run_id", "experiment", "pipeline", "policy", "variant", "params", "trace", "start_idx10", "warmup_s", "vote_window_s",
            "long_len", "rate_frac", "rate_req_min", "seed", "log_tier", "measured_requests", "completed_requests", "attain_m2",
            "attain_m2_5", "attain_m3", "attain_m5", "attain_m10", "throughput_req_min", "latency_p50_s", "latency_p99_s",
            "flips_measured", "flips_total", "level_time_share", "wait_PE_mean_s", "status"]
EXTRA_COLS = ["label", "trace_kind", "mapping", "period_s", "long_share", "plan_length", "startup_scale", "requests_total",
              "attain_m1_5", "attain_m4", "attain_m7_5", "flips_add", "flips_remove", "flips_redeploy", "wait_DiT_mean_s",
              "latency_mean_s", "pe_length_mean", "long_fraction", "wall_s", "code"]
KEY_COLS = ["experiment", "pipeline", "policy", "variant", "params", "trace", "label"]


def params_str(pr: dict) -> str:
    """compact, unambiguous: 'alpha=0.05;plan_length=1098' (sorted keys); '' when there are none"""
    return ";".join(f"{k}={v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else f"{k}={v}" for k, v in sorted(pr.items()))


def mkey(m):
    return f"{m:g}".replace(".", "_")


def trace_label(t: dict) -> str:
    k = t["kind"]
    start = f"i{t['start_idx10']}" if "start_idx10" in t else f"h{t.get('hour')}"
    if k == "vote":
        s = f"vote:{start}:w{t['window_s']:g}:L{t.get('long_len')}"
    elif k == "mixed":
        s = f"mixed:{start}:w{t.get('window_s', 60):g}:L{t.get('long_len')}"
    elif k == "natural":
        s = f"natural:{t['mapping']}:{start}"
    elif k == "percentile":
        s = f"percentile:{start}"
    elif k == "square":
        s = f"square:p{t['period_s']:g}:s{t['long_share']:g}:L{t.get('long_len')}"
    else:
        s = f"{k}:{start}"
    return s + (f":warm{t['warmup_s']:g}" if t.get("warmup_s") else "")


def policy_label(c: dict) -> str:
    """policy[|variant][{non-default controller params}] -- plan_length (Helix) and nothing else is implied."""
    from .plan4 import DEFAULT_PARAMS, VARIANTS
    lab = c["policy"] + (f"|{c['variant']}" if c.get("variant") else "")
    pr = dict(c.get("params", {}))
    pr.pop("plan_length", None)
    base = dict(DEFAULT_PARAMS.get(c["policy"], {}))
    if c.get("variant") in VARIANTS:
        base.update(VARIANTS[c["variant"]][2])
    extra = {k: v for k, v in pr.items() if base.get(k) != v}
    if extra:
        lab += "{" + ",".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in sorted(extra.items())) + "}"
    return lab


def row_of(s: dict) -> dict:
    c = s["config"]
    t = c["trace"]
    att, fig = s["attainment"], s.get("attainment_fig", {})
    pr = c.get("params", {})
    r = {"run_id": s["run_id"], "experiment": c.get("experiment", ""), "pipeline": c["pipeline"], "policy": c["policy"],
         "variant": c.get("variant", ""), "params": params_str(pr), "trace": trace_label(t),
         "start_idx10": t.get("start_idx10", ""), "warmup_s": t.get("warmup_s", 0), "vote_window_s": t.get("window_s", ""),
         "long_len": t.get("long_len", ""), "rate_frac": c.get("rate_frac", ""), "rate_req_min": c["rate"], "seed": c["arrival"].get("seed"),
         "log_tier": c.get("log", "full"), "measured_requests": s["requests"], "completed_requests": s["completed"],
         "throughput_req_min": s["throughput_window_req_min"], "latency_p50_s": s["latency_p50_s"], "latency_p99_s": s["latency_p99_s"],
         "flips_measured": s["flips"], "flips_total": s.get("flips_total", s["flips"]),
         "level_time_share": json.dumps(s["level_time_share"], sort_keys=True), "wait_PE_mean_s": s["stage_wait"]["PE"]["mean_s"],
         "status": "ok" if s["completed"] == s["requests"] else "incomplete",
         "label": policy_label(c), "trace_kind": t["kind"], "mapping": t.get("mapping", ""), "period_s": t.get("period_s", ""),
         "long_share": t.get("long_share", ""), "plan_length": pr.get("plan_length", ""), "startup_scale": pr.get("startup_scale", 1.0),
         "requests_total": s.get("requests_total", s["requests"]), "flips_add": s["flips_add_pe"], "flips_remove": s["flips_remove_pe"],
         "flips_redeploy": s["flips_redeploy"], "wait_DiT_mean_s": s["stage_wait"]["DiT"]["mean_s"], "latency_mean_s": s["latency_mean_s"],
         "pe_length_mean": s["pe_length_mean"], "long_fraction": s["long_fraction"], "wall_s": s["wall_s"], "code": c.get("code", "")}
    for m in M_LIST:
        r[f"attain_m{mkey(m)}"] = att[f"{m:g}"]
    for m in M_EXTRA:
        r[f"attain_m{mkey(m)}"] = fig.get(f"{m:g}")
    return r


def read_runs(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["rate_frac"] = float(r["rate_frac"]); r["rate_req_min"] = float(r["rate_req_min"]); r["seed"] = int(r["seed"])
        r["measured_requests"] = int(r["measured_requests"])
        for m in M_LIST + M_EXTRA:
            v = r.get(f"attain_m{mkey(m)}")
            r[f"attain_m{mkey(m)}"] = float(v) if v not in (None, "") else np.nan
    return rows


def on_grid(fracs, grid):
    return all(any(abs(f - g) < 1e-9 for f in fracs) for g in grid)


def goodput_tables(rows):
    """per-seed goodput rows and aggregated rows"""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in KEY_COLS), []).append(r)
    per_seed, agg = [], []
    for key, rs in sorted(groups.items()):
        fracs = sorted({r["rate_frac"] for r in rs})
        for gname, grid in (("G16", G16), ("GF", GF)):
            if not on_grid(fracs, grid):
                continue
            sel = [r for r in rs if any(abs(r["rate_frac"] - g) < 1e-9 for g in grid)]
            seeds = sorted({r["seed"] for r in sel})
            for m in M_LIST:
                col = f"attain_m{mkey(m)}"
                for tgt in TARGETS:
                    vals = []
                    for sd in seeds:
                        ss = sorted((r for r in sel if r["seed"] == sd), key=lambda r: r["rate_frac"])
                        if len(ss) != len(grid):
                            continue
                        g, gg, fl = goodput_max_passing([r["rate_req_min"] for r in ss], [r[col] for r in ss], tgt)
                        vals.append(g)
                        per_seed.append({**dict(zip(KEY_COLS, key)), "m": m, "target": tgt, "seed": sd, "grid": gname, "goodput": g,
                                         "goodput_grid_rate": gg, "flags": fl if fl in ("below_grid", "above_grid") else "",
                                         "dip_below": int(fl == "dip_below")})
                    # pooled: merge seeds at each rate
                    rates = sorted({r["rate_req_min"] for r in sel})
                    pooled = []
                    for rt in rates:
                        rr = [r for r in sel if r["rate_req_min"] == rt]
                        n = sum(r["measured_requests"] for r in rr)
                        hit = sum(round(r[col] * r["measured_requests"]) for r in rr)
                        pooled.append(hit / n if n else np.nan)
                    gp, _, flp = goodput_max_passing(rates, pooled, tgt)
                    if vals:
                        agg.append({**dict(zip(KEY_COLS, key)), "m": m, "target": tgt, "grid": gname, "goodput_mean": float(np.mean(vals)),
                                    "goodput_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, "goodput_min": float(np.min(vals)),
                                    "goodput_max": float(np.max(vals)), "goodput_pooled": gp, "n_seeds": len(vals),
                                    "flags": ";".join(sorted({p["flags"] for p in per_seed[-len(vals):] if p["flags"]})),
                                    "pooled_vs_mean_pct": 100 * (gp / np.mean(vals) - 1) if np.mean(vals) > 0 else np.nan})
    return per_seed, agg


def bootstrap_ci(x, B=4000, seed=12345):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float(x.mean())
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def gains_table(per_seed, a_labels=None):
    """pairs (a, b) inside the same pipeline and trace: a = pave or any pave/oracle variant; b = every other label."""
    idx = {}
    for r in per_seed:
        idx.setdefault((r["pipeline"], r["trace"], r["m"], r["target"], r["grid"]), {}).setdefault(r["label"], {})[r["seed"]] = r["goodput"]
    out = []
    for (pipe, trace, m, tgt, grid), labs in sorted(idx.items()):
        for a in sorted(labs):
            if a_labels is not None:
                if a not in a_labels:
                    continue
            elif not (a == "pave" or a.startswith("pave|") or a.startswith("pave_v0") or a.startswith("oracle")):
                continue
            for b in sorted(labs):
                if b == a:
                    continue
                common = sorted(set(labs[a]) & set(labs[b]))
                g = [labs[a][s] / labs[b][s] - 1 for s in common if labs[b][s] > 0]
                if not g:
                    continue
                lo, hi = bootstrap_ci(g)
                out.append({"pipeline": pipe, "m": m, "target": tgt, "grid": grid, "policy_a": a, "policy_b": b,
                            "gain_mean_pct": 100 * float(np.mean(g)), "gain_ci_lo_pct": 100 * lo, "gain_ci_hi_pct": 100 * hi,
                            "n_seeds": len(g), "trace": trace, "n_zero_b": sum(labs[b][s] <= 0 for s in common)})
    return out


def write_csv(path, rows, cols=None):
    cols = cols or (list(rows[0]) if rows else [])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw")
    ap.add_argument("--runs", help="use an existing runs.csv instead of raw/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-runs", nargs="*", default=[])
    ap.add_argument("--ref-filter", default="pave", help="labels taken from --ref-runs (comma separated; 'all' keeps every label)")
    ap.add_argument("--gains-a", default="", help="only these labels as policy_a (comma separated); default pave, pave|*, pave_v0*, oracle*")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.raw:
        rows = [row_of(json.loads(f.read_text())) for f in sorted(Path(a.raw).glob("*/summary.json"))]
        if not rows:
            raise SystemExit("no runs")
        write_csv(out / "runs.csv", rows, RUN_COLS + EXTRA_COLS)
    runs = read_runs(out / "runs.csv" if a.raw else a.runs)
    ref = []
    keep = set(a.ref_filter.split(","))
    for p in a.ref_runs:
        ref += [r for r in read_runs(p) if "all" in keep or r["label"] in keep]
    if ref:
        # keep reference rows on the same pipelines and start windows (E1 / E0b main-window runs for E3, E4, E6, E7)
        starts = {(r["pipeline"], str(r["start_idx10"])) for r in runs}
        exp = runs[0]["experiment"]
        ref = [{**r, "experiment": exp} for r in ref if (r["pipeline"], str(r["start_idx10"])) in starts]
        seen = {r["run_id"] for r in runs}
        uniq = []
        for r in ref:                                   # the same config can sit in two reference experiments (E1 and E0b): keep the first
            if r["run_id"] not in seen:
                seen.add(r["run_id"]); uniq.append(r)
        ref = uniq
    per_seed, agg = goodput_tables(runs + ref)
    write_csv(out / "goodput.csv", per_seed)
    write_csv(out / "goodput_agg.csv", agg)
    gains = gains_table(per_seed, set(a.gains_a.split(",")) if a.gains_a else None)
    write_csv(out / "gains.csv", gains)
    print(json.dumps({"runs": len(runs), "ref_rows": len(ref), "goodput_rows": len(per_seed), "agg_rows": len(agg), "gains_rows": len(gains)}))


if __name__ == "__main__":
    main()
