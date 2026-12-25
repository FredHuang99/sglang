"""Hour selection by goodput (user decision 12-02 after step 2: per-hour goodput sweep).

usage: python -m pave_sim.osdi.step2b_select --goodput <summary/step2b/goodput.csv> --inputs <inputs> --out <summary/step2b> [--m 3 --target 0.9]
For each hour and pipeline: ratio_X = goodput(X) / goodput(PAVE) at (m, target), interpolated goodput.
X "does not lose" in an hour if the mean ratio over the 4 pipelines >= 0.98 (within 2 %).
Valid triple: each fixed config (static_low, helix, static_peak) does not lose in at most one of the 3 hours.
Rank: mean over hours and pipelines of goodput(PAVE)/goodput(static_low) - 1 (static_low goodput 0 -> capped at the lowest grid rate).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .run import azure
from .workload import AzureTrace, vote_stats, vote_windows

FIXED = ("static_low", "helix", "static_peak")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--goodput", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--m", default="3")
    ap.add_argument("--target", type=float, default=0.9)
    ap.add_argument("--tie", type=float, default=0.98)
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "figure_data").mkdir(parents=True, exist_ok=True)
    g = pd.read_csv(a.goodput)
    g = g[np.isclose(g.slo_multiple.astype(float), float(a.m)) & np.isclose(g.target, a.target)].copy()
    g["hour"] = g.trace.str.extract(r"vote:h(\d+)").astype(int)
    runs = pd.read_csv(a.runs)
    low_rate = runs.groupby("pipeline").rate_req_min.min().to_dict()
    piv = g.pivot_table(index=["hour", "pipeline"], columns="policy", values="goodput_interp_mean").reset_index()
    flags = g.pivot_table(index=["hour", "pipeline"], columns="policy", values="flags", aggfunc="first").reset_index()
    for f in FIXED:
        piv[f"ratio|{f}"] = piv[f] / piv["pave"].where(piv["pave"] > 0, np.nan)
    piv["gain_vs_low"] = piv["pave"] / piv.apply(lambda r: max(r["static_low"], low_rate[r["pipeline"]] * 0.5), axis=1) - 1
    piv.to_csv(out / f"goodput_by_hour_pipeline_m{a.m}_t{a.target}.csv", index=False)
    flags.to_csv(out / f"goodput_flags_by_hour_pipeline_m{a.m}_t{a.target}.csv", index=False)
    mean = piv.groupby("hour").mean(numeric_only=True).reset_index()
    az = azure(str(Path(a.inputs).resolve()))
    vs = []
    for h in range(168):
        st = vote_stats(vote_windows(az, h, 60))
        vs.append({"hour": h, "start_utc": AzureTrace.hour_label(h), "long_min_share": st["long_share"], "label_changes": st["changes"]})
    mean = mean.merge(pd.DataFrame(vs), on="hour")
    for f in FIXED:
        mean[f"notlose|{f}"] = mean[f"ratio|{f}"] >= a.tie
    mean.to_csv(out / f"goodput_by_hour_mean_m{a.m}_t{a.target}.csv", index=False)
    nl = {f: mean.set_index("hour")[f"notlose|{f}"].reindex(range(168)).fillna(True).to_numpy() for f in FIXED}
    gain = mean.set_index("hour")["gain_vs_low"].reindex(range(168)).fillna(-1e9).to_numpy()

    def valid(t):
        return all(nl[f][list(t)].sum() <= 1 for f in FIXED)

    def exact(t):
        return all(nl[f][list(t)].sum() == 1 for f in FIXED)

    def describe(t):
        rows = mean.set_index("hour").loc[list(t)]
        return {"hours": [int(h) for h in t], "start_utc": [AzureTrace.hour_label(int(h)) for h in t],
                "mean_gain_vs_static_low": float(gain[list(t)].mean()), "exactly_one_each": bool(exact(t)),
                "per_hour": {int(h): {"long_min_share": round(float(r["long_min_share"]), 3), "label_changes": int(r["label_changes"]),
                                      "goodput_ratio_to_pave": {f: round(float(r[f"ratio|{f}"]), 3) for f in FIXED},
                                      "not_losing": [f for f in FIXED if bool(r[f"notlose|{f}"])]} for h, r in rows.iterrows()}}
    cons = sorted([(h, h + 1, h + 2) for h in range(166) if valid((h, h + 1, h + 2))], key=lambda t: -gain[list(t)].mean())
    anyt = sorted([t for t in itertools.combinations(range(168), 3) if valid(t)], key=lambda t: -gain[list(t)].mean())
    cons_exact = [t for t in cons if exact(t)]
    any_exact = [t for t in anyt if exact(t)]
    sel = {"metric": f"goodput m={a.m} target={a.target}", "tie_ratio": a.tie, "valid_consecutive": len(cons), "valid_any": len(anyt),
           "valid_consecutive_exactly_one_each": len(cons_exact), "valid_any_exactly_one_each": len(any_exact),
           "top_consecutive": [describe(t) for t in cons[:3]], "top_nonconsecutive": [describe(t) for t in anyt[:3]],
           "top_consecutive_exact": [describe(t) for t in cons_exact[:3]], "top_nonconsecutive_exact": [describe(t) for t in any_exact[:3]],
           "fable_candidates": [describe(t) for t in ((56, 57, 58), (56, 57, 66)) if all(h in set(mean.hour) for h in t)],
           "flagged_cells": {k: int((flags.drop(columns=["hour", "pipeline"]) == k).sum().sum()) for k in ("above_grid", "below_grid")}}
    (out / f"hour_selection_goodput_m{a.m}_t{a.target}.json").write_text(json.dumps(sel, indent=1))
    keep = ["hour", "start_utc", "long_min_share", "label_changes"] + [c for c in mean.columns if c.startswith("ratio|")] + ["gain_vs_low"]
    mean[keep].to_csv(out / "figure_data" / f"step2b_goodput_ratio_by_hour_m{a.m}_t{a.target}.csv", index=False)
    print(json.dumps({k: sel[k] for k in ("metric", "valid_consecutive", "valid_any", "valid_consecutive_exactly_one_each", "valid_any_exactly_one_each", "flagged_cells")}))
    for k in ("top_consecutive", "top_nonconsecutive", "top_consecutive_exact", "top_nonconsecutive_exact"):
        for d in sel[k]:
            print(k, d["start_utc"], round(d["mean_gain_vs_static_low"], 3), [d["per_hour"][h]["not_losing"] for h in d["hours"]])


if __name__ == "__main__":
    main()
