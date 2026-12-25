"""K15 data validation of one campaign (plan section 7). Nothing is packed unless both stages pass.

usage: python -m pave_sim.osdi.k15 raw <campaign dir> <exp> --inputs <inputs>      (after the batch, before aggregation)
       python -m pave_sim.osdi.k15 summary <campaign dir> <exp>                     (after aggregation and figure_data)
Writes checks/k15_<stage>.json (and checks/k15_spot.json with 3 runs for a manual look); exit code 1 on failure."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np


def raw_stage(camp: Path, exp: str, inputs: str) -> dict:
    from .run import run_id_of
    jobs = [json.loads(l) for l in (camp / "inputs" / f"jobs_{exp}.jsonl").read_text().splitlines() if l.strip()]
    commit = (camp / "inputs" / "commit.txt").read_text().strip()
    ids = [run_id_of({**j, "code": commit}) for j in jobs]
    raw = camp / "raw" / exp
    have = {p.parent.name for p in raw.glob("*/summary.json")}
    dirs = {p.name for p in raw.iterdir() if p.is_dir()}
    fails = (raw / "_failures.jsonl")
    nfail = sum(1 for l in fails.read_text().splitlines() if l.strip()) if fails.exists() else 0
    res = {"expected": len(jobs), "unique_expected": len(set(ids)), "completed": len(have & set(ids)),
           "missing": sorted(set(ids) - have)[:20], "n_missing": len(set(ids) - have), "unexpected": sorted(have - set(ids))[:20],
           "n_unexpected": len(have - set(ids)), "dirs_without_summary": len(dirs - have), "failures_logged": nfail}
    bad, zs = [], []
    for rid in sorted(have & set(ids)):
        s = json.loads((raw / rid / "summary.json").read_text())
        inv = s.get("invariants", {})
        why = []
        if inv.get("gpus") != 16:
            why.append(f"gpus={inv.get('gpus')}")
        if not inv.get("all_completed") or s["completed"] != s["requests"]:
            why.append("incomplete")
        if not inv.get("unique_ids"):
            why.append("duplicate request ids")
        if inv.get("requests_planned") is not None and inv["requests_planned"] != inv["requests_simulated"]:
            why.append("requests lost or added")
        lam = inv.get("expected_measured_arrivals")
        if lam:
            z = (s["requests"] - lam) / np.sqrt(lam)
            zs.append(z)
            if abs(z) > 6:
                why.append(f"arrivals {s['requests']} vs {lam:.0f}")
        if s["config"].get("code") != commit:
            why.append("commit differs")
        if why:
            bad.append({"run_id": rid, "why": why})
    res.update(bad_runs=bad[:50], n_bad_runs=len(bad), arrival_z_mean=float(np.mean(zs)) if zs else None,
               arrival_z_sd=float(np.std(zs)) if zs else None)
    # spot check 3 runs: arrivals vs rate x 60 min, phase sequence vs the trace definition, flips vs level time shares
    rng = random.Random(15)
    spot = []
    for rid in rng.sample(sorted(have & set(ids)), min(3, len(have & set(ids)))):
        s = json.loads((raw / rid / "summary.json").read_text())
        meta = json.loads((raw / rid / "run.json").read_text())["trace_meta"]
        t = s["config"]["trace"]
        labels = [w.get("resolved") for w in meta.get("vote_windows", meta.get("windows", []))] if isinstance(meta, dict) else []
        ms, me = s["measure_start_s"], s["measure_end_s"]
        spot.append({"run_id": rid, "pipeline": s["config"]["pipeline"], "policy": s["config"]["policy"], "variant": s["config"].get("variant", ""),
                     "rate_req_min": s["config"]["rate"], "measured_arrivals": s["requests"], "rate_x_minutes": s["config"]["rate"] * (me - ms) / 60,
                     "trace": t, "phase_labels": labels, "long_fraction_measured": s["long_fraction"],
                     "flips_measured": s["flips"], "flips_total": s["flips_total"], "level_time_share": s["level_time_share"],
                     "transitions": [{k: x[k] for k in ("direction", "from", "to", "detected_s", "in_measured")} for x in s["transitions"]],
                     "consistent_flips_levels": (s["flips"] == 0) == (len([v for v in s["level_time_share"].values() if v > 1e-9]) <= 1)
                     or s["flips_total"] > s["flips"]})
    (camp / "checks" / "k15_spot.json").write_text(json.dumps(spot, indent=1, default=str))
    res["spot_consistent"] = all(x["consistent_flips_levels"] for x in spot)
    res["ok"] = (res["completed"] == res["expected"] == res["unique_expected"] and res["n_unexpected"] == 0 and res["failures_logged"] == 0
                 and res["n_bad_runs"] == 0 and res["spot_consistent"])
    return res


def summary_stage(camp: Path, exp: str) -> dict:
    import pandas as pd
    from .fig4 import FIG_COLS, ALLOW_EMPTY
    from .agg4 import RUN_COLS, M_LIST, TARGETS
    sd = camp / "summary" / exp
    res = {"files": {}}
    runs = pd.read_csv(sd / "runs.csv", keep_default_na=False, na_values=[""])
    raw = camp / "raw" / exp
    n_raw = sum(1 for _ in raw.glob("*/summary.json"))
    res["runs_rows"], res["raw_runs"] = len(runs), n_raw
    res["runs_cols_ok"] = list(runs.columns[:len(RUN_COLS)]) == RUN_COLS
    res["runs_dup_ids"] = int(runs["run_id"].duplicated().sum())
    res["runs_status_not_ok"] = int((runs["status"] != "ok").sum())
    gp = pd.read_csv(sd / "goodput.csv", keep_default_na=False, na_values=[""])
    seeds = runs.groupby(["pipeline", "label", "trace"])["seed"].nunique()
    exp_rows = int(seeds.sum()) * len(M_LIST) * len(TARGETS)
    res["goodput_rows"], res["goodput_rows_min_expected"] = len(gp), exp_rows
    # K7: 99% goodput <= 90% goodput; attainment non-decreasing in m
    g = gp.pivot_table(index=["pipeline", "label", "trace", "seed", "grid", "m"], columns="target", values="goodput")
    res["k7_goodput99_gt_90"] = int((g[0.99] > g[0.9] + 1e-9).sum()) if {0.9, 0.99} <= set(g.columns) else None
    att = runs[[f"attain_m{('%g' % m).replace('.', '_')}" for m in M_LIST]].to_numpy()
    res["k7_attain_decreasing_in_m"] = int((np.diff(att, axis=1) < -1e-12).any(axis=1).sum())
    fd = sd / "figure_data"
    for f in sorted(fd.glob("*.csv")) if fd.exists() else []:
        df = pd.read_csv(f, keep_default_na=False, na_values=[""])
        spec = FIG_COLS.get(f.name)
        explained = df["notes"].astype(object).fillna("").astype(str).str.len() > 0 if "notes" in df else pd.Series(False, index=df.index)
        empty = {c: int((df[c].isna() & ~explained).sum()) for c in df.columns if c not in ALLOW_EMPTY and (df[c].isna() & ~explained).any()}
        res["files"].setdefault(f.name, {})
        res["files"][f.name] = {"explained_empty_rows": int((explained & df.isna().any(axis=1)).sum()), "rows": len(df), "cols_ok": spec is None or list(df.columns[:len(spec)]) == spec, "in_spec": spec is not None,
                                "empty_cells": empty}
    from .fig4 import EXP_FILES
    res["missing_figure_files"] = [f for f in EXP_FILES.get(exp, []) if f not in res["files"]]
    res["ok"] = (not res["missing_figure_files"] and res["runs_rows"] == res["raw_runs"] and res["runs_cols_ok"] and res["runs_dup_ids"] == 0 and res["runs_status_not_ok"] == 0
                 and res["goodput_rows"] >= exp_rows and not res["k7_goodput99_gt_90"] and res["k7_attain_decreasing_in_m"] == 0
                 and all(v["cols_ok"] and v["in_spec"] and not v["empty_cells"] for v in res["files"].values()))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["raw", "summary"])
    ap.add_argument("campaign")
    ap.add_argument("exp")
    ap.add_argument("--inputs")
    a = ap.parse_args(argv)
    camp = Path(a.campaign)
    (camp / "checks").mkdir(exist_ok=True)
    res = raw_stage(camp, a.exp, a.inputs) if a.stage == "raw" else summary_stage(camp, a.exp)
    (camp / "checks" / f"k15_{a.stage}.json").write_text(json.dumps(res, indent=1, default=str))
    short = {k: v for k, v in res.items() if k not in ("bad_runs", "missing", "unexpected", "files")}
    if "files" in res:
        short["figure_files"] = {k: (v["rows"], v["cols_ok"], len(v["empty_cells"])) for k, v in res["files"].items()}
    print(json.dumps(short, default=str))
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
