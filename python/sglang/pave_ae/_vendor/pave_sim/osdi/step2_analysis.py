"""Step 2 (pre-run A): per-hour table, 3-hour selection, comparison with Fable's fluid table (check 6.6).

usage: python -m pave_sim.osdi.step2_analysis --runs <summary/step2/runs.csv> --inputs <inputs> --fluid <fable_prerun9_hours.csv> --out <summary/step2>
Selection (plan step 2): in the 3 chosen hours each fixed configuration (static_low, helix, static_peak) "does not lose"
to PAVE in at most one hour; "does not lose" = mean over the 4 pipelines of (PAVE attainment - its attainment) <= 2 pp at m=3.
Among valid triples, rank by the mean (over hours and pipelines) of PAVE - static_low attainment at m=3.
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
    ap.add_argument("--runs", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--fluid", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--m", default="3")
    ap.add_argument("--tie_pp", type=float, default=2.0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "figure_data").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.runs)
    col = f"attain_m{a.m}"
    az = azure(str(Path(a.inputs).resolve()))
    vs = []
    for h in range(168):
        st = vote_stats(vote_windows(az, h, 60))
        vs.append({"hour": h, "start_utc": AzureTrace.hour_label(h), "long_min_share": st["long_share"], "label_changes": st["changes"], "max_run_min": st["max_run_windows"]})
    vs = pd.DataFrame(vs)
    piv = df.pivot_table(index=["hour", "pipeline"], columns="policy", values=[col, "throughput_window_req_min", "flips", "latency_p99_s"], aggfunc="first")
    piv.columns = [f"{v}|{p}" for v, p in piv.columns]
    piv = piv.reset_index()
    per_hour_pipe = piv.merge(vs, on="hour")
    per_hour_pipe.to_csv(out / "per_hour_pipeline.csv", index=False)
    # pipeline-mean per hour
    mean = per_hour_pipe.groupby("hour").mean(numeric_only=True).reset_index()
    for f in FIXED:
        mean[f"gap_pp|{f}"] = 100 * (mean[f"{col}|pave"] - mean[f"{col}|{f}"])
        mean[f"notlose|{f}"] = mean[f"gap_pp|{f}"] <= a.tie_pp
    mean = mean.merge(vs[["hour", "start_utc"]], on="hour")
    mean.to_csv(out / "per_hour_mean.csv", index=False)
    nl = {f: mean.set_index("hour")[f"notlose|{f}"].reindex(range(168)).fillna(True).to_numpy() for f in FIXED}
    gain = mean.set_index("hour")[f"gap_pp|static_low"].reindex(range(168)).fillna(-1e9).to_numpy()

    def valid(tri):
        return all(nl[f][list(tri)].sum() <= 1 for f in FIXED)

    def exact(tri):
        return all(nl[f][list(tri)].sum() == 1 for f in FIXED)
    cons = [(h, h + 1, h + 2) for h in range(166) if valid((h, h + 1, h + 2))]
    cons = sorted(cons, key=lambda t: -gain[list(t)].mean())
    hours = np.arange(168)
    best = []
    for tri in itertools.combinations(hours, 3):
        if valid(tri):
            best.append((gain[list(tri)].mean(), tri))
    best.sort(key=lambda x: -x[0])

    def describe(tri):
        rows = mean.set_index("hour").loc[list(tri)]
        return {"hours": [int(h) for h in tri], "start_utc": [AzureTrace.hour_label(int(h)) for h in tri],
                "mean_gain_vs_static_low_pp": float(gain[list(tri)].mean()),
                "each_fixed_not_losing_in_exactly_one_hour": bool(exact(tri)),
                "per_hour": {int(h): {"long_min_share": float(r["long_min_share"]), "label_changes": float(r["label_changes"]),
                                      **{f"att_{p}": float(r[f"{col}|{p}"]) for p in ("static_low", "helix", "static_peak", "pave")}} for h, r in rows.iterrows()}}
    sel = {"metric": col, "tie_pp": a.tie_pp, "valid_consecutive": len(cons), "valid_any": len(best),
           "top_consecutive": [describe(t) for t in cons[:3]], "top_nonconsecutive": [describe(t) for _, t in best[:3]],
           "fluid_candidates": {name: describe(t) for name, t in (("consecutive_10-17_20-23", (56, 57, 58)), ("nonconsecutive_fable", (56, 57, 66)))
                                if all(h in set(mean["hour"]) for h in t)}}
    (out / "hour_selection.json").write_text(json.dumps(sel, indent=1))
    # 6.6 comparison with Fable's fluid table: PAVE vs static_low / static_peak throughput (%), HY_W21 and QW_W21
    fl = pd.read_csv(a.fluid)
    cmp = []
    for pipe, tag in (("HY_W21", "HY_W21"), ("QW_W21", "QW_W21")):
        sub = per_hour_pipe[per_hour_pipe.pipeline == pipe].set_index("hour")
        for h in range(168):
            if h not in sub.index:
                continue
            r = sub.loc[h]
            for base, fcol in (("static_low", f"{tag}_thr_vs_low_pct"), ("static_peak", f"{tag}_thr_vs_peak_pct")):
                sim = 100 * (r["throughput_window_req_min|pave"] / r[f"throughput_window_req_min|{base}"] - 1)
                flu = float(fl.loc[fl.h == h, fcol].iloc[0])
                sign_conflict = (sim > 3 and flu < -3) or (sim < -3 and flu > 3)
                big = abs(sim) > 5 and abs(flu) > 5 and (abs(sim) > 2 * abs(flu) or abs(flu) > 2 * abs(sim))
                cmp.append({"pipeline": pipe, "hour": h, "vs": base, "sim_pct": sim, "fluid_pct": flu, "opposite_direction": sign_conflict, "over_2x": big})
    cmp = pd.DataFrame(cmp)
    cmp.to_csv(out / "fluid_comparison.csv", index=False)
    summ = cmp.groupby(["pipeline", "vs"]).agg(hours=("hour", "count"), opposite=("opposite_direction", "sum"), over_2x=("over_2x", "sum"),
                                               corr=("sim_pct", lambda s: float(np.corrcoef(s, cmp.loc[s.index, "fluid_pct"])[0, 1]))).reset_index()
    summ.to_csv(out / "fluid_comparison_summary.csv", index=False)
    # figure data: attainment per hour per policy (pipeline mean) and long share
    fig = mean[["hour", "start_utc", "long_min_share", "label_changes"] + [f"{col}|{p}" for p in ("static_low", "helix", "static_peak", "pave")]]
    fig.columns = ["hour", "start_utc", "long_minute_share", "label_changes"] + [f"attainment_m{a.m}_{p}" for p in ("static_low", "helix", "static_peak", "pave")]
    fig.to_csv(out / "figure_data" / "step2_attainment_by_hour.csv", index=False)
    print(json.dumps({k: sel[k] for k in ("valid_consecutive", "valid_any")}, indent=1))
    for k in ("top_consecutive", "top_nonconsecutive"):
        for d in sel[k]:
            print(k, d["start_utc"], round(d["mean_gain_vs_static_low_pp"], 1), "exact:", d["each_fixed_not_losing_in_exactly_one_hour"])
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
