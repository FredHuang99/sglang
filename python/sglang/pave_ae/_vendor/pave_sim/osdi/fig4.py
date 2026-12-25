"""Plan v4 figure_data (plan section 8) from summary/<exp>/{runs,goodput,goodput_agg}.csv.

usage: python -m pave_sim.osdi.fig4 <exp> --summary <summary/<exp>> --inputs <inputs> [--ref <summary/e1>]
File names and the first columns follow plan section 8 exactly (FIG_COLS); extra columns are appended and documented in
DATA_DICTIONARY.md. Headline goodput uses the grid GF where the experiment ran it, cross-experiment comparisons use G16."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .agg4 import bootstrap_ci, M_LIST, TARGETS
from .plan4 import PIPES, c0

COMMON = ["pipeline", "policy", "variant", "params", "m", "target"]
FIG_COLS = {
    "window_choice.csv": ["start_idx10", "start_utc", "pipeline", "m", "target", "goodput_pave", "goodput_static", "goodput_helix",
                          "best_adaptive_name", "goodput_best_adaptive", "goodput_noswitch_peak", "goodput_oracle",
                          "gain_vs_static_pct", "gain_vs_helix_pct", "gain_vs_best_adaptive_pct", "gain_vs_noswitch_peak_pct",
                          "shortfall_vs_oracle_pct", "flips_mean"],
    "figB1_attainment_vs_rate.csv": COMMON + ["rate_req_min", "rate_frac", "attain_mean", "attain_std", "attain_pooled", "n_seeds"],
    "figB2_goodput_main.csv": COMMON + ["goodput_mean", "goodput_std", "goodput_min", "goodput_max", "goodput_pooled", "norm_to_oracle",
                                       "pave_gain_pct", "pave_gain_ci_lo_pct", "pave_gain_ci_hi_pct", "is_best_params", "flags"],
    "figB3_attainment_vs_slo.csv": COMMON + ["rate_frac", "attain_mean", "attain_std"],
    "tab3_adaptive_behavior.csv": ["pipeline", "policy", "params", "rate_frac", "flips_add", "flips_remove", "flips_redeploy", "pe_restarts",
                                   "wrong_flips", "level_time_share", "transition_total_s_p50", "detect_s_p50", "drain_s_p50", "startup_s_p50",
                                   "wait_PE_mean_s", "latency_p99_s", "attain"],
    "figB4_norm_goodput_by_longshare.csv": COMMON + ["long_windows", "n_hours", "norm_goodput_mean", "norm_goodput_p25", "norm_goodput_p75", "norm_goodput_min"],
    "figB5_shortfall_cells.csv": COMMON + ["hour", "hour_label_utc", "long_windows", "phase_changes", "goodput", "oracle_goodput", "shortfall_pct", "flags"],
    "tab4_shortfall_summary.csv": ["policy", "variant", "m", "target", "shortfall_median_pct", "shortfall_p90_pct", "shortfall_max_pct", "share_within_3pct"],
    "figB9b_noswitch_by_longshare.csv": COMMON + ["long_windows", "n_hours", "norm_goodput_mean", "norm_goodput_p25", "norm_goodput_p75", "norm_goodput_min"],
    "figB6a_vote_window.csv": COMMON + ["window_s", "goodput_mean", "goodput_std", "norm_to_oracle", "flips_mean"],
    "figB6b_other_traces.csv": COMMON + ["trace", "goodput_mean", "goodput_std", "norm_to_oracle", "flips_mean"],
    "figB7_long_level.csv": COMMON + ["long_len", "goodput_mean", "goodput_std", "norm_to_oracle", "pave_gain_pct", "pave_gain_ci_lo_pct",
                                      "pave_gain_ci_hi_pct", "flips_mean"],
    "figB7_anchors.csv": ["pe_model", "anchor", "long_len"],
    "figB8_oscillation.csv": COMMON + ["period_s", "long_share", "goodput_mean", "goodput_std", "norm_to_oracle", "flips_per_hour"],
    "figB9_ablation.csv": COMMON + ["variant_label", "design_part", "goodput_mean", "goodput_std", "delta_vs_full_pct", "delta_ci_lo_pct",
                                    "delta_ci_hi_pct", "flips_mean", "transition_total_s_p50", "migrated_requests_mean", "interrupted_extra_wait_s_mean"],
    "figB10_startup_sensitivity.csv": COMMON + ["startup_scale", "pe_startup_s", "gen_startup_s", "goodput_mean", "goodput_std"],
    "figA6_transition_breakdown.csv": ["pipeline", "variant", "direction", "n", "detect_s_p50", "detect_s_p90", "drain_s_p50", "drain_s_p90",
                                       "drain_s_max", "startup_s_p50", "total_s_p50", "total_s_p90", "pe_completions_per_min"],
}
FIG_COLS.update({
    "figA2_pe_length_hist.csv": ["pe_model", "bin_lo", "bin_hi", "count"],
    "figA2_pe_length_marks.csv": ["pe_model", "n", "mode", "median", "mean", "p10", "p25", "p75", "p90", "p99", "max", "typical_level", "long_level",
                                  "long_level_ci_lo", "long_level_ci_hi", "share_ge_long_level_pct"],
    "figA2_azure_hist.csv": ["bin_lo", "bin_hi", "count"], "figA2_azure_marks.csv": ["n", "median", "mean", "p10", "p90", "p99"],
    "figA3_ladder_capacity.csv": ["pipeline", "mean_len", "level", "pe_gpus", "capacity_req_min", "is_best", "indep_opt_capacity_req_min"],
    "figA3_change_points.csv": ["pipeline", "level", "from_len", "txt_mean", "txt_median"],
    "tab_ilp_stats.csv": ["pipeline", "plan_len", "plan_name", "indep_signature", "indep_cap_typical", "indep_cap_long", "same_as_ladder_level",
                          "ladder_best_level", "ladder_cap_at_len", "cap_gap_pct", "instances_changed_from_level0", "pe_restarted"],
    "figA4a_misconfig_loss.csv": ["pipeline", "under_loss_pct", "over_loss_pct", "cap_low_typical", "cap_low_long", "cap_top_typical", "cap_top_long"],
    "figA4b_headroom_vs_share.csv": ["pipeline", "long_share", "cap_low", "cap_helix", "cap_top", "cap_oracle", "headroom_vs_low_pct",
                                     "headroom_vs_helix_pct", "headroom_vs_top_pct"],
    "figA4c_ceiling_curve.csv": ["len_ratio", "a_typical", "ceiling_pct"],
    "figA4c_points.csv": ["pipeline", "a_typical", "a_long", "len_ratio", "ceiling_formula_pct", "ceiling_continuous_pct", "ceiling_16gpu_pct"],
    "figA5_window_median_hist.csv": ["window_min", "bin_lo", "bin_hi", "count"],
    "figA5_window_median_marks.csv": ["window_min", "peak1", "peak2", "valley", "valley_depth_pct"],
    "figA5_windows_10min.csv": ["idx10", "window_start_utc", "azure_requests", "long_share", "window_median", "window_mean", "voted_label"],
    "figA5_boundary.csv": ["boundary", "long_request_share_pct", "long_window_share_pct", "agreement_with_98_pct", "phases_per_week",
                           "median_phase_min", "n_main_shape_windows"],
    "figA5_top_apps.csv": ["app", "requests", "median", "p25", "p75", "active_window_share_pct"],
    "figA5_autocorr.csv": ["lag_min", "autocorr"], "figA5_phase_durations.csv": ["label", "duration_min"],
    "figA5_mean_len_percentile.csv": ["pe_model", "idx10", "window_start_utc", "mean_len"],
    "tab5_overhead.csv": ["item", "unit", "n", "mean", "p50", "p99", "source", "note"],
    "tab2_setup.csv": ["pipeline", "pe_model", "generator", "level", "signature", "cap_typical", "cap_long", "L0_s", "pe_startup_s", "gen_startup_s",
                       "typical_len", "long_len", "helix_plan_len", "helix_signature", "txt_median", "txt_mean", "C0"],
})
FIG_COLS.update({   # follow-up diagnostics after E5's stop condition (user decision 12-03); not in plan section 8, names chosen here
    "figB8b_oscillation_diagnosis.csv": COMMON + ["period_s", "long_share", "goodput_mean", "goodput_std", "norm_to_oracle", "flips_per_hour",
                                                 "delta_vs_pave_pct", "delta_vs_pave_ci_lo_pct", "delta_vs_pave_ci_hi_pct"],
    "figB8c_burst_response.csv": ["pipeline", "policy", "variant", "params", "label", "period_s", "long_share", "rate_frac", "n_runs",
                                  "long_time_low_share", "typical_time_high_share", "flips_add_mean", "flips_remove_mean", "add_delay_s_p50",
                                  "add_delay_s_p90", "add_after_burst_share", "remove_delay_s_p50", "op_point_m5_99"],
    "figB5b_worst_cells_seeds.csv": ["pipeline", "label", "hour", "hour_label_utc", "phases", "m", "target", "shortfall_seed0_pct", "shortfall_mean_pct",
                                     "shortfall_ci_lo_pct", "shortfall_ci_hi_pct", "shortfall_min_pct", "shortfall_max_pct", "n_seeds",
                                     "goodput_mean", "goodput_oracle_mean", "e0_seed0_shortfall_pct", "e0_seed0_runs_identical"],
    "figB6c_routing_check.csv": COMMON + ["trace", "goodput_mean", "goodput_std", "norm_to_oracle", "flips_mean", "gain_vs_static_pct",
                                         "gain_vs_static_ci_lo_pct", "gain_vs_static_ci_hi_pct", "gain_vs_noswitch_low_pct",
                                         "gain_vs_noswitch_low_ci_lo_pct", "gain_vs_noswitch_low_ci_hi_pct"],
})
FIG_COLS.update({   # E10 (user decision 12-03 evening): six continuous hours around the main window
    "figB11_goodput_6h.csv": COMMON + ["label", "goodput_mean", "goodput_std", "n_seeds", "is_best_params", "is_deployable_best_params",
                                      "norm_to_best_line", "best_line_label", "pave_gain_pct", "pave_gain_ci_lo_pct", "pave_gain_ci_hi_pct",
                                      "flips_per_hour"],
    "figB11_timeline.csv": ["pipeline", "policy", "variant", "params", "label", "rate_frac", "seed", "t_min", "pe_gpus"],
    "figB11_phases.csv": ["idx10", "window_start_utc", "t_start_min", "t_end_min", "label"],
    "figB11_by_hour.csv": ["pipeline", "policy", "variant", "params", "label", "rate_frac", "hour", "hour_start_utc", "phases", "m",
                           "attain_mean", "attain_min", "n_seeds"],
})
EXP_FILES = {"e0b": ["window_choice.csv"],
             "e0": ["figB4_norm_goodput_by_longshare.csv", "figB5_shortfall_cells.csv", "tab4_shortfall_summary.csv", "figB9b_noswitch_by_longshare.csv"],
             "e1": ["figB1_attainment_vs_rate.csv", "figB2_goodput_main.csv", "figB3_attainment_vs_slo.csv", "tab3_adaptive_behavior.csv",
                    "figA6_transition_breakdown.csv"],
             "e3": ["figB6a_vote_window.csv", "figB6b_other_traces.csv"], "e4": ["figB7_long_level.csv", "figB7_anchors.csv"],
             "e5": ["figB8_oscillation.csv"], "e6": ["figB9_ablation.csv", "figA6_transition_breakdown.csv"], "e7": ["figB10_startup_sensitivity.csv", "tab5_overhead.csv"],
             "e5d": ["figB8b_oscillation_diagnosis.csv", "figB8c_burst_response.csv"], "e0c": ["figB5b_worst_cells_seeds.csv"],
             "e3r": ["figB6c_routing_check.csv"],
             "e10": ["figB11_goodput_6h.csv", "figB11_timeline.csv", "figB11_phases.csv", "figB11_by_hour.csv"]}
ADAPTIVE = ("cornserve", "dynamollm", "splitwise")
ALLOW_EMPTY = {"variant", "params", "flags", "flags_pave", "flags_static", "flags_oracle", "notes"}
# a row may leave other cells empty only when its "notes" column says why (K15 checks this)
TRACE_T0 = pd.Timestamp("2024-10-15 12:00", tz="UTC")


def utc_of_idx10(idx: int) -> str:
    return (TRACE_T0 + pd.Timedelta(minutes=10 * int(idx))).strftime("%m-%d %H:%M")


def load(summary: Path):
    runs = pd.read_csv(summary / "runs.csv", keep_default_na=False, na_values=[""])
    gp = pd.read_csv(summary / "goodput.csv", keep_default_na=False, na_values=[""])
    agg = pd.read_csv(summary / "goodput_agg.csv", keep_default_na=False, na_values=[""])
    for df in (runs, gp, agg):
        for c in ("variant", "params", "flags"):
            if c in df:
                df[c] = df[c].astype(object).fillna("")
    return runs, gp, agg


def flips_at(runs: pd.DataFrame, sel: dict, goodput_rate: float) -> float:
    """mean flips_measured over seeds at the run rate nearest to the given goodput (req/min): flips at the operating point"""
    r = runs
    for k, v in sel.items():
        r = r[r[k] == v]
    if r.empty:
        return np.nan
    rates = np.array(sorted(r["rate_req_min"].unique()))
    rr = rates[np.argmin(np.abs(rates - goodput_rate))]
    return float(r[r["rate_req_min"] == rr]["flips_measured"].mean())


def paired(gp: pd.DataFrame, key: dict, a: str, b: str, grid: str):
    """per-seed gains a/b - 1 inside one (key, grid); returns (mean%, lo%, hi%, n, per-seed dict)"""
    g = gp[(gp["grid"] == grid)]
    for k, v in key.items():
        g = g[g[k] == v]
    A = g[g["label"] == a].set_index("seed")["goodput"]
    B = g[g["label"] == b].set_index("seed")["goodput"]
    common = sorted(set(A.index) & set(B.index))
    per = {s: A[s] / B[s] - 1 for s in common if B[s] > 0}
    if not per:
        return np.nan, np.nan, np.nan, 0, {}
    x = np.array(list(per.values()))
    lo, hi = bootstrap_ci(x)
    return 100 * x.mean(), 100 * lo, 100 * hi, len(x), per


def write(fd: Path, name: str, df: pd.DataFrame):
    cols = FIG_COLS[name]
    missing = [c for c in cols if c not in df]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    df = df[cols + [c for c in df.columns if c not in cols]]
    df.to_csv(fd / name, index=False)
    return len(df)


def azure_window_stats(inputs: str, idx: int):
    """measured hour [idx*10min, idx*10min+60min): real Azure long share (G >= 98) and median output length"""
    from .run import azure
    az = azure(str(Path(inputs).resolve()))
    a, b = idx * 600_000, idx * 600_000 + 3_600_000
    lo, hi = np.searchsorted(az.t_ms, a, "left"), np.searchsorted(az.t_ms, b, "left")
    g = az.generated[lo:hi]
    return 100 * float((g >= 98).mean()), float(np.median(g)), int(len(g))


def e0b(summary: Path, inputs: str, **_):
    runs, gp, agg = load(summary)
    C0 = c0(inputs)
    rows = []
    for idx in sorted(runs["start_idx10"].astype(int).unique()):
        trace_ids = runs[runs["start_idx10"].astype(int) == idx]["trace"].unique()
        long_pct, med, n_az = azure_window_stats(inputs, idx)
        for m in M_LIST:
            for tgt in TARGETS:
                per_pipe = {}
                for p in PIPES:
                    tr = [t for t in trace_ids if t in set(runs[(runs["pipeline"] == p)]["trace"])]
                    if not tr:
                        continue
                    key = {"pipeline": p, "trace": tr[0], "m": m, "target": tgt}
                    A = agg[(agg["grid"] == "GF") & (agg["pipeline"] == p) & (agg["trace"] == tr[0]) & (agg["m"] == m) & (agg["target"] == tgt)].set_index("label")
                    gm = A["goodput_mean"]
                    best = max(ADAPTIVE, key=lambda n: gm.get(n, -1))
                    r = {"start_idx10": idx, "start_utc": utc_of_idx10(idx), "pipeline": p, "m": m, "target": tgt,
                         "goodput_pave": gm["pave"], "goodput_static": gm["static_low"], "goodput_helix": gm["helix"],
                         "best_adaptive_name": best, "goodput_best_adaptive": gm[best], "goodput_noswitch_peak": gm["pave|noswitch_peak"],
                         "goodput_oracle": gm["oracle"]}
                    pers = {}
                    for col, b in (("static", "static_low"), ("helix", "helix"), ("best_adaptive", best), ("noswitch_peak", "pave|noswitch_peak")):
                        mu, lo, hi, n, per = paired(gp, key, "pave", b, "GF")
                        r[f"gain_vs_{col}_pct"], r[f"gain_vs_{col}_ci_lo_pct"], r[f"gain_vs_{col}_ci_hi_pct"] = mu, lo, hi
                        pers[col] = per
                    mu, _, _, _, per_o = paired(gp, key, "pave", "oracle", "GF")
                    r["shortfall_vs_oracle_pct"] = -mu
                    pers["oracle"] = per_o
                    r["flips_mean"] = flips_at(runs, {"pipeline": p, "trace": tr[0], "label": "pave"}, gm["pave"])
                    r.update({"goodput_unit": "req_min", "flags_pave": A.loc["pave", "flags"], "flags_static": A.loc["static_low", "flags"],
                              "flags_oracle": A.loc["oracle", "flags"], "azure_long_share_pct": long_pct, "azure_median": med,
                              "azure_requests": n_az, "C0_req_min": C0[p]})
                    per_pipe[p] = (r, pers)
                    rows.append(r)
                if len(per_pipe) == len(PIPES):
                    # ALL: goodputs as multiples of C0 averaged over pipelines; gains = per-seed mean over pipelines, then bootstrap
                    r = {"start_idx10": idx, "start_utc": utc_of_idx10(idx), "pipeline": "ALL", "m": m, "target": tgt}
                    for col in ("goodput_pave", "goodput_static", "goodput_helix", "goodput_best_adaptive", "goodput_noswitch_peak", "goodput_oracle"):
                        r[col] = float(np.mean([per_pipe[p][0][col] / C0[p] for p in PIPES]))
                    r["best_adaptive_name"] = "per_pipeline"
                    for col in ("static", "helix", "best_adaptive", "noswitch_peak", "oracle"):
                        seeds = sorted(set.intersection(*[set(per_pipe[p][1][col]) for p in PIPES]))
                        x = np.array([np.mean([per_pipe[p][1][col][s] for p in PIPES]) for s in seeds])
                        lo, hi = bootstrap_ci(x) if len(x) else (np.nan, np.nan)
                        if col == "oracle":
                            r["shortfall_vs_oracle_pct"] = -100 * x.mean() if len(x) else np.nan
                        else:
                            r[f"gain_vs_{col}_pct"], r[f"gain_vs_{col}_ci_lo_pct"], r[f"gain_vs_{col}_ci_hi_pct"] = 100 * x.mean(), 100 * lo, 100 * hi
                    r["flips_mean"] = float(np.mean([per_pipe[p][0]["flips_mean"] for p in PIPES]))
                    r.update({"goodput_unit": "x_C0", "flags_pave": ";".join(sorted({per_pipe[p][0]["flags_pave"] for p in PIPES} - {""})),
                              "flags_static": ";".join(sorted({per_pipe[p][0]["flags_static"] for p in PIPES} - {""})),
                              "flags_oracle": ";".join(sorted({per_pipe[p][0]["flags_oracle"] for p in PIPES} - {""})),
                              "azure_long_share_pct": long_pct, "azure_median": med, "azure_requests": n_az, "C0_req_min": 1.0})
                    rows.append(r)
    df = pd.DataFrame(rows)
    df["notes"] = [";".join(f"{c} empty: zero goodput of the comparison policy on every seed" for c in
                            ("gain_vs_static_pct", "gain_vs_helix_pct", "gain_vs_best_adaptive_pct", "gain_vs_noswitch_peak_pct") if pd.isna(r[c]))
                   for _, r in df.iterrows()]
    gcols = []
    for col in ("static", "helix", "best_adaptive", "noswitch_peak"):
        gcols += [f"gain_vs_{col}_ci_lo_pct", f"gain_vs_{col}_ci_hi_pct"]
    order = FIG_COLS["window_choice.csv"] + gcols
    df = df[order + [c for c in df.columns if c not in order]]
    fd = summary / "figure_data"
    fd.mkdir(exist_ok=True)
    return {"window_choice.csv": write(fd, "window_choice.csv", df)}



def hour_labels(inputs: str, idx: int):
    """vote labels of the 6 measured windows as the simulator builds them (90-min segment from the warm-up start)"""
    from .run import azure
    from .workload import vote_windows
    az = azure(str(Path(inputs).resolve()))
    rows = vote_windows(az, None, 600.0, 5400.0, start_ms=idx * 600_000 - 1_800_000)
    lab = ["L" if r["resolved"] == "Long" else "T" for r in rows]
    meas = lab[3:]
    changes = sum(1 for a, b in zip(lab[2:], lab[3:]) if a != b)
    return "".join(meas), meas.count("L"), changes


def by_longshare(cells: pd.DataFrame, labels) -> pd.DataFrame:
    rows = []
    for pipe in list(PIPES) + ["ALL"]:
        c = cells if pipe == "ALL" else cells[cells["pipeline"] == pipe]
        for (lab, m, tgt, lw), g in c[c["label"].isin(labels)].groupby(["label", "m", "target", "long_windows"]):
            x = g["norm"].dropna()
            if x.empty:
                continue
            f = g.iloc[0]
            rows.append({"pipeline": pipe, "policy": f["policy"], "variant": f["variant"], "params": f["params"] if pipe != "ALL" else "",
                         "m": m, "target": tgt, "long_windows": int(lw), "n_hours": int(len(x)), "norm_goodput_mean": float(x.mean()),
                         "norm_goodput_p25": float(x.quantile(0.25)), "norm_goodput_p75": float(x.quantile(0.75)), "norm_goodput_min": float(x.min()),
                         "label": lab})
    return pd.DataFrame(rows)


def e0(summary: Path, inputs: str, **_):
    runs, gp, agg = load(summary)
    g = gp[gp["grid"] == "G16"].copy()
    idxs = sorted(runs["start_idx10"].astype(int).unique())
    hl = {i: hour_labels(inputs, i) for i in idxs}
    tr_idx = runs.drop_duplicates("trace").set_index("trace")["start_idx10"].astype(int).to_dict()
    g["idx"] = g["trace"].map(tr_idx)
    g["hour"] = g["idx"] // 6
    g["long_windows"] = g["idx"].map(lambda i: hl[i][1])
    g["phase_changes"] = g["idx"].map(lambda i: hl[i][2])
    g["phases"] = g["idx"].map(lambda i: hl[i][0])
    orc = g[g["label"] == "oracle"].set_index(["pipeline", "trace", "m", "target"])["goodput"]
    g["oracle_goodput"] = [orc.get((r.pipeline, r.trace, r.m, r.target), np.nan) for r in g.itertuples()]
    g["norm"] = np.where(g["oracle_goodput"] > 0, g["goodput"] / g["oracle_goodput"], np.nan)
    g["shortfall_pct"] = 100 * (1 - g["norm"])
    fd = summary / "figure_data"
    fd.mkdir(exist_ok=True)
    hours = pd.DataFrame([{"hour": i // 6, "start_idx10": i, "hour_label_utc": utc_of_idx10(i), "phases": v[0], "long_windows": v[1],
                           "phase_changes": v[2]} for i, v in hl.items()])
    hours.to_csv(summary / "hours.csv", index=False)
    out = {}
    lines_b4 = ["static_low", "helix", "cornserve", "dynamollm", "splitwise", "pave"]
    out["figB4_norm_goodput_by_longshare.csv"] = write(fd, "figB4_norm_goodput_by_longshare.csv", by_longshare(g, lines_b4))
    lines_b9b = ["pave", "pave|noswitch_peak", "pave|noswitch_low", "pave|jsq_routing", "oracle"]
    out["figB9b_noswitch_by_longshare.csv"] = write(fd, "figB9b_noswitch_by_longshare.csv", by_longshare(g, lines_b9b))
    cells = g[g["label"] != "oracle"].copy()
    cells["hour_label_utc"] = cells["idx"].map(utc_of_idx10)
    cells["oracle_goodput"] = cells["oracle_goodput"].fillna(0.0)
    cells["shortfall_pct"] = cells["shortfall_pct"].fillna(100.0 * (cells["goodput"] <= 0) + 0.0)
    cells["oracle_zero"] = (cells["oracle_goodput"] <= 0).astype(int)
    out["figB5_shortfall_cells.csv"] = write(fd, "figB5_shortfall_cells.csv", cells[COMMON + ["hour", "hour_label_utc", "long_windows", "phase_changes",
                                                                                              "goodput", "oracle_goodput", "shortfall_pct", "flags", "label",
                                                                                              "phases", "oracle_zero", "trace"]])
    t4 = []
    for (lab, m, tgt), c in cells[cells["oracle_zero"] == 0].groupby(["label", "m", "target"]):
        x = c["shortfall_pct"]
        t4.append({"policy": c.iloc[0]["policy"], "variant": c.iloc[0]["variant"], "m": m, "target": tgt, "shortfall_median_pct": float(x.median()),
                   "shortfall_p90_pct": float(x.quantile(0.9)), "shortfall_max_pct": float(x.max()), "share_within_3pct": float((x <= 3).mean()),
                   "label": lab, "n_cells": int(len(x)), "share_above_oracle_2pct": float((x < -2).mean())})
    out["tab4_shortfall_summary.csv"] = write(fd, "tab4_shortfall_summary.csv", pd.DataFrame(t4))
    return out


# ---------------------------------------------------------------- E1 (B1, B2, B3, table 3, A6) and shared helpers for run-level details
RUN_FIG_M = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0)


def mcol(m):
    return f"attain_m{('%g' % m).replace('.', '_')}"


def raw_dir(summary: Path) -> Path:
    return summary.parent.parent / "raw" / summary.name


def phase_changes_s(run_json: dict) -> list[float]:
    """times (s from segment start) at which the voted phase changes; trace truth"""
    vw = run_json.get("trace_meta", {}).get("vote_windows") or []
    out, prev = [], None
    for w in vw:
        lab = w["resolved"]
        if prev is not None and lab != prev:
            out.append(w["start_tick"] / 1e9)
        prev = lab
    return out


def pe_gpus_of_signature(sig: str) -> int:
    n = 0
    for part in sig.split(";"):
        if "PE_TP" in part:
            tmpl, cnt = part.split(":")[1].rsplit("x", 1)
            n += int(tmpl.split("PE_TP")[1].split("_")[0]) * int(cnt)
    return n


def flip_rows(summary: Path, runs: pd.DataFrame, inputs: str, measured_only: bool = True) -> pd.DataFrame:
    """one row per flip detected in the measured window, from raw flips.json and run.json (any log tier)"""
    from .run import load_case
    from .model import signature
    rd = raw_dir(summary)
    pe_lv = {}
    for p in PIPES:
        _, _, lad = load_case(str(Path(inputs).resolve()), p, "hardware_matched", "interp")
        pe_lv[p] = [sum(len(r["gpu_ids"]) for r in lv["instances"] if "PE" in r["stages"]) for lv in lad.levels]
    rows = []
    for r in runs.itertuples():
        d = rd / r.run_id
        try:
            flips = json.loads((d / "flips.json").read_text())
            rj = json.loads((d / "run.json").read_text())
        except FileNotFoundError:
            continue
        ms = float(rj["trace_meta"].get("measure_start_s", 0.0)); me = float(rj["trace_meta"].get("measure_end_s", 1e18))
        changes = phase_changes_s(rj)
        cur_pe = pe_gpus_of_signature(signature(rj["initial_instances"]))
        for f in flips:
            t = f["detected_s"]
            groups = f.get("groups") or []
            ls = [g["launch_started_s"] for g in groups if g.get("launch_started_s") is not None]
            rdy = [g["ready_s"] for g in groups if g.get("ready_s") is not None]
            if f.get("to_level") is not None:
                new_pe = pe_lv[r.pipeline][f["to_level"]]
            elif (f.get("controller_state") or {}).get("opt_sig"):
                new_pe = pe_gpus_of_signature(f["controller_state"]["opt_sig"])
            else:
                new_pe = cur_pe
            pe_restart = sum(1 for g in groups for tm in g.get("source_templates", []) if tm.startswith("PE"))
            last = [c for c in changes if c <= t]
            if (ms <= t < me) or not measured_only:
                rows.append({"run_id": r.run_id, "pipeline": r.pipeline, "label": r.label, "policy": r.policy, "variant": r.variant, "params": r.params,
                             "rate_frac": r.rate_frac, "seed": r.seed, "direction": f["direction"], "detected_s": t, "from_level": f.get("from_level"),
                             "to_level": f.get("to_level"), "pe_gpus_before": cur_pe, "pe_gpus_after": new_pe, "pe_restarts": pe_restart,
                             "detect_s": (t - last[-1]) if last else np.nan, "drain_s": (max(ls) - t) if ls else np.nan,
                             "startup_s": (max(rdy) - max(ls)) if rdy and ls else np.nan,
                             "total_s": (f["completed_s"] - t) if f.get("completed_s") else np.nan,
                             "migrated": sum(len(v) for g in groups for k in ("migrated_running", "migrated_waiting") for v in g.get(k, {}).values()),
                             "measured_requests": r.measured_requests})
            cur_pe = new_pe
    return pd.DataFrame(rows)


def e1(summary: Path, inputs: str, **_):
    runs, gp, agg = load(summary)
    fd = summary / "figure_data"
    fd.mkdir(exist_ok=True)
    out = {}
    key = ["pipeline", "policy", "variant", "params", "label"]
    # B1: attainment vs rate, all m, both targets (target only selects the line in a figure; values do not depend on it)
    b1 = []
    for k, g in runs.groupby(key + ["rate_frac"]):
        for m in M_LIST:
            x = g[mcol(m)]
            pooled = float((x * g["measured_requests"]).sum() / g["measured_requests"].sum())
            for tgt in TARGETS:
                b1.append({**dict(zip(key + ["rate_frac"], k)), "m": m, "target": tgt, "rate_req_min": float(g["rate_req_min"].iloc[0]),
                           "attain_mean": float(x.mean()), "attain_std": float(x.std(ddof=1)) if len(x) > 1 else 0.0, "attain_pooled": pooled, "n_seeds": len(x)})
    out["figB1_attainment_vs_rate.csv"] = write(fd, "figB1_attainment_vs_rate.csv", pd.DataFrame(b1))
    # B2: goodput on GF, every parameter set; gains of PAVE paired by seed
    a = agg[agg["grid"] == "GF"].copy()
    orc = a[a["label"] == "oracle"].set_index(["pipeline", "m", "target"])["goodput_mean"]
    a["norm_to_oracle"] = [r.goodput_mean / orc.get((r.pipeline, r.m, r.target), np.nan) if orc.get((r.pipeline, r.m, r.target), 0) > 0 else np.nan
                           for r in a.itertuples()]
    trace = runs["trace"].iloc[0]
    rows = []
    for r in a.itertuples():
        if r.label == "pave":
            mu, lo, hi = 0.0, 0.0, 0.0
        else:
            mu, lo, hi, _, _ = paired(gp, {"pipeline": r.pipeline, "trace": r.trace, "m": r.m, "target": r.target}, "pave", r.label, "GF")
        same = a[(a["pipeline"] == r.pipeline) & (a["policy"] == r.policy) & (a["variant"] == r.variant) & (a["m"] == r.m) & (a["target"] == r.target)]
        rows.append({"pipeline": r.pipeline, "policy": r.policy, "variant": r.variant, "params": r.params, "m": r.m, "target": r.target,
                     "goodput_mean": r.goodput_mean, "goodput_std": r.goodput_std, "goodput_min": r.goodput_min, "goodput_max": r.goodput_max,
                     "goodput_pooled": r.goodput_pooled, "norm_to_oracle": r.norm_to_oracle, "pave_gain_pct": mu, "pave_gain_ci_lo_pct": lo,
                     "pave_gain_ci_hi_pct": hi, "is_best_params": int(r.goodput_mean >= same["goodput_mean"].max() - 1e-12), "flags": r.flags,
                     "label": r.label, "pooled_vs_mean_pct": r.pooled_vs_mean_pct, "n_seeds": r.n_seeds,
                     "notes": "" if not (isinstance(mu, float) and np.isnan(mu)) else "pave_gain empty: zero goodput of this policy on every seed"})
    out["figB2_goodput_main.csv"] = write(fd, "figB2_goodput_main.csv", pd.DataFrame(rows))
    # B3: attainment vs SLO multiple at 0.8 / 0.9 / 1.0 x C0
    b3 = []
    sel = runs[runs["rate_frac"].round(3).isin([0.8, 0.9, 1.0])]
    for k, g in sel.groupby(key + ["rate_frac"]):
        for m in RUN_FIG_M:
            x = g[mcol(m)]
            for tgt in TARGETS:
                b3.append({**dict(zip(key + ["rate_frac"], k)), "m": m, "target": tgt, "attain_mean": float(x.mean()),
                           "attain_std": float(x.std(ddof=1)) if len(x) > 1 else 0.0})
    out["figB3_attainment_vs_slo.csv"] = write(fd, "figB3_attainment_vs_slo.csv", pd.DataFrame(b3))
    # table 3 and A6 from the flip records
    fl = flip_rows(summary, runs, inputs)
    fl.to_csv(summary / "flips_measured.csv", index=False)
    orc_runs = runs[runs["label"] == "oracle"]
    orc_fl = flip_rows(summary, orc_runs, inputs, measured_only=False) if len(orc_runs) else pd.DataFrame()
    from .run import load_case
    pe0 = {p: sum(len(r["gpu_ids"]) for r in load_case(str(Path(inputs).resolve()), p, "hardware_matched", "interp")[2].levels[0]["instances"]
                  if "PE" in r["stages"]) for p in PIPES}
    t3 = []
    for k, g in sel.groupby(["pipeline", "policy", "variant", "params", "label", "rate_frac"]):
        f = fl[(fl["label"] == k[4]) & (fl["pipeline"] == k[0]) & (fl["rate_frac"].round(3) == round(k[5], 3))] if len(fl) else pd.DataFrame()
        wrong = 0
        for x in f.itertuples() if len(f) else []:
            o = orc_fl[(orc_fl["pipeline"] == x.pipeline) & (orc_fl["rate_frac"].round(3) == round(x.rate_frac, 3)) & (orc_fl["seed"] == x.seed)] if len(orc_fl) else pd.DataFrame()
            o = o[o["detected_s"] <= x.detected_s] if len(o) else o
            o_pe = int(o.iloc[-1]["pe_gpus_after"]) if len(o) else pe0[x.pipeline]
            step = np.sign(x.pe_gpus_after - x.pe_gpus_before)
            want = np.sign(o_pe - x.pe_gpus_before)
            wrong += int(step != 0 and want == -step)
        n = len(g)
        shares = {}
        for js in g["level_time_share"]:
            for lv, v in json.loads(js).items():
                shares[lv] = shares.get(lv, 0.0) + v / n
        med = lambda c: float(f[c].median()) if len(f) and f[c].notna().any() else np.nan
        t3.append({"pipeline": k[0], "policy": k[1], "params": k[3], "rate_frac": k[5], "flips_add": float(g["flips_add"].mean()),
                   "flips_remove": float(g["flips_remove"].mean()), "flips_redeploy": float(g["flips_redeploy"].mean()),
                   "pe_restarts": float(f["pe_restarts"].sum() / n) if len(f) else 0.0, "wrong_flips": wrong / n,
                   "level_time_share": json.dumps({k2: round(v, 4) for k2, v in sorted(shares.items())}),
                   "transition_total_s_p50": med("total_s"), "detect_s_p50": med("detect_s"), "drain_s_p50": med("drain_s"), "startup_s_p50": med("startup_s"),
                   "wait_PE_mean_s": float(g["wait_PE_mean_s"].mean()), "latency_p99_s": float(g["latency_p99_s"].mean()), "attain": float(g["attain_m3"].mean()),
                   "variant": k[2], "label": k[4], "attain_m2": float(g["attain_m2"].mean()), "attain_m5": float(g["attain_m5"].mean()),
                   "n_seeds": n, "flips_measured_mean": float(g["flips_measured"].mean()),
                   "notes": "" if len(f) else "no flip in the measured window: transition columns empty"})
    out["tab3_adaptive_behavior.csv"] = write(fd, "tab3_adaptive_behavior.csv", pd.DataFrame(t3))
    out["figA6_transition_breakdown.csv"] = write(fd, "figA6_transition_breakdown.csv", a6_rows(fl, runs, ["pave"]))
    return out


def a6_rows(fl: pd.DataFrame, runs: pd.DataFrame, labels) -> pd.DataFrame:
    rows = []
    for lab in labels:
        f = fl[fl["label"] == lab] if len(fl) else fl
        for p in PIPES:
            fp = f[f["pipeline"] == p] if len(f) else f
            rr = runs[(runs["label"] == lab) & (runs["pipeline"] == p)]
            for dirn in ("add_pe", "remove_pe"):
                x = fp[fp["direction"] == dirn] if len(fp) else fp
                q = lambda c, pc: float(np.nanpercentile(x[c], pc)) if len(x) and x[c].notna().any() else np.nan
                rows.append({"pipeline": p, "variant": "" if lab == "pave" else lab.split("|", 1)[-1], "direction": dirn, "n": int(len(x)),
                             "detect_s_p50": q("detect_s", 50), "detect_s_p90": q("detect_s", 90), "drain_s_p50": q("drain_s", 50), "drain_s_p90": q("drain_s", 90),
                             "drain_s_max": float(x["drain_s"].max()) if len(x) else np.nan, "startup_s_p50": q("startup_s", 50),
                             "total_s_p50": q("total_s", 50), "total_s_p90": q("total_s", 90),
                             "pe_completions_per_min": float((rr["measured_requests"] / 60.0).mean()) if len(rr) else np.nan,
                             "label": lab, "migrated_mean": float(x["migrated"].mean()) if len(x) else np.nan,
                             "notes": "" if len(x) else f"no {dirn} flip in the measured window"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E3-E7 (G16 only; reference rows from E1 / E0b come through agg4 --ref-runs)
DESIGN_PART = {"noswitch_peak": "switching", "noswitch_low": "switching", "jsq_routing": "routing", "oracle_jsq_routing": "routing",
               "eager_remove": "decide", "pave_v0": "decide", "no_demand": "detect", "N8": "detect", "N24": "detect", "h2": "detect", "h8": "detect",
               "fast_up": "detect", "indep_plan": "execute", "random_source": "execute", "no_migration": "execute", "no_migration_random": "execute",
               "startup_nonopt": "startup"}


def with_ref(summary: Path, ref):
    runs, gp, agg = load(summary)
    for rdir in ref or []:
        r2 = pd.read_csv(Path(rdir) / "runs.csv", keep_default_na=False, na_values=[""])
        for c in ("variant", "params", "flags"):
            if c in r2:
                r2[c] = r2[c].astype(object).fillna("")
        starts = set(zip(runs["pipeline"], runs["start_idx10"].astype(str)))
        keep = np.array([(a, str(b)) in starts for a, b in zip(r2["pipeline"], r2["start_idx10"])], dtype=bool)
        r2 = r2[keep & ~r2["run_id"].isin(runs["run_id"]).to_numpy()]
        r2 = r2.drop_duplicates("run_id")
        runs = pd.concat([runs, r2], ignore_index=True)
    return runs, gp, agg


def g16_table(runs, gp, agg, attrs=()):
    """per (pipeline, trace, label, m, target): G16 goodput mean/std, Oracle-normalised, flips at the operating point"""
    a = agg[agg["grid"] == "G16"].copy()
    orc = a[a["label"] == "oracle"].set_index(["pipeline", "trace", "m", "target"])["goodput_mean"]
    a["oracle_goodput"] = [orc.get((r.pipeline, r.trace, r.m, r.target), np.nan) for r in a.itertuples()]
    a["norm_to_oracle"] = np.where(a["oracle_goodput"] > 0, a["goodput_mean"] / a["oracle_goodput"], np.nan)
    fl = {}
    for r in a.itertuples():
        k = (r.pipeline, r.trace, r.label, round(r.goodput_mean, 6))
        if k not in fl:
            fl[k] = flips_at(runs, {"pipeline": r.pipeline, "trace": r.trace, "label": r.label}, r.goodput_mean)
    a["flips_mean"] = [fl[(r.pipeline, r.trace, r.label, round(r.goodput_mean, 6))] for r in a.itertuples()]
    tr = runs.drop_duplicates("trace").set_index("trace")
    for c in ("trace_kind", "start_idx10") + tuple(attrs):
        if c in tr:
            a[c] = a["trace"].map(tr[c])
    a["notes"] = np.where(a["norm_to_oracle"].isna(), "norm_to_oracle empty: Oracle goodput is 0 or missing", "")
    a["notes"] = [n + ("" if not np.isnan(f) else ("; " if n else "") + "flips_mean empty: no run at this point")
                  for n, f in zip(a["notes"], a["flips_mean"])]
    return a


def add_gain(a, gp, versus="pave", col="pave_gain"):
    mu, lo, hi = [], [], []
    for r in a.itertuples():
        if r.label == versus:
            x = (0.0, 0.0, 0.0)
        else:
            x = paired(gp, {"pipeline": r.pipeline, "trace": r.trace, "m": r.m, "target": r.target}, versus, r.label, "G16")[:3]
        mu.append(x[0]); lo.append(x[1]); hi.append(x[2])
    a[f"{col}_pct"], a[f"{col}_ci_lo_pct"], a[f"{col}_ci_hi_pct"] = mu, lo, hi
    a["notes"] = [n + ("" if not np.isnan(m) else ("; " if n else "") + f"{col} empty: zero goodput of this policy on every seed")
                  for n, m in zip(a["notes"], mu)]
    return a


def e3(summary: Path, inputs: str, ref=None, **_):
    runs, gp, agg = with_ref(summary, ref)
    a = g16_table(runs, gp, agg, attrs=("vote_window_s", "mapping"))
    fd = summary / "figure_data"; fd.mkdir(exist_ok=True)
    main_idx = int(runs[runs["trace_kind"] == "vote"]["start_idx10"].astype(int).mode()[0])
    va = a[(a["trace_kind"] == "vote") & (a["start_idx10"].astype(int) == main_idx)].copy()
    va["window_s"] = va["vote_window_s"].astype(float)
    out = {"figB6a_vote_window.csv": write(fd, "figB6a_vote_window.csv", va.drop(columns=["vote_window_s", "mapping"]))}
    vb = a[a["trace_kind"] != "vote"].copy()
    vb["trace_label"] = vb["trace"]
    vb["trace"] = [f"natural_{m}" if k == "natural" else k for k, m in zip(vb["trace_kind"], vb["mapping"].fillna(""))]
    out["figB6b_other_traces.csv"] = write(fd, "figB6b_other_traces.csv", vb.drop(columns=["vote_window_s", "mapping"]))
    return out


def e4(summary: Path, inputs: str, ref=None, **_):
    runs, gp, agg = with_ref(summary, ref)
    a = add_gain(g16_table(runs, gp, agg, attrs=("long_len",)), gp)
    fd = summary / "figure_data"; fd.mkdir(exist_ok=True)
    a = a[a["trace_kind"] == "vote"].copy()
    a["long_len"] = a["long_len"].astype(float)
    out = {"figB7_long_level.csv": write(fd, "figB7_long_level.csv", a)}
    anchors = pd.DataFrame([{"pe_model": f, "anchor": an, "long_len": L} for f, d in
                            (("HY", {"percentile": 662, "x2.2": 1126, "x3.41": 1656, "extreme": 1840}),
                             ("QW", {"percentile": 230, "x2.2": 282, "x3.41": 343, "extreme": 870})) for an, L in d.items()])
    out["figB7_anchors.csv"] = write(fd, "figB7_anchors.csv", anchors)
    return out


def e5(summary: Path, inputs: str, **_):
    runs, gp, agg = load(summary)
    a = g16_table(runs, gp, agg, attrs=("period_s", "long_share"))
    a = a[a["trace_kind"] == "square"].copy()
    a["period_s"] = a["period_s"].astype(float); a["long_share"] = a["long_share"].astype(float)
    a["flips_per_hour"] = a["flips_mean"]          # the measured window is one hour
    fd = summary / "figure_data"; fd.mkdir(exist_ok=True)
    return {"figB8_oscillation.csv": write(fd, "figB8_oscillation.csv", a)}


def interrupted_wait(summary: Path, run_ids) -> dict:
    """per run: mean extra queueing of interrupted requests = time from re-entry to restart, summed over the re-tried attempts"""
    import gzip
    out = {}
    rd = raw_dir(summary)
    for rid in run_ids:
        f = rd / rid / "attempts.jsonl.gz"
        if not f.exists():
            continue
        by = {}
        with gzip.open(f, "rt") as fh:
            for line in fh:
                x = json.loads(line)
                by.setdefault((x["request_id"], x["stage"]), []).append(x)
        extra = [sum((y["start_s"] - y["enter_s"]) for y in sorted(v, key=lambda z: z["enter_s"])[1:] if y.get("start_s") is not None)
                 for v in by.values() if len(v) > 1]
        out[rid] = float(np.mean(extra)) if extra else 0.0
    return out


def e6(summary: Path, inputs: str, ref=None, **_):
    runs, gp, agg = with_ref(summary, ref)
    a = g16_table(runs, gp, agg)
    a = a[(a["variant"] != "") | a["label"].isin(["pave", "oracle", "pave_v0"])].copy()
    fl = flip_rows(summary, runs[runs["experiment"] == "e6"], inputs)
    iw = interrupted_wait(summary, runs[runs["experiment"] == "e6"]["run_id"])
    rows = []
    for r in a.itertuples():
        var = "pave_v0" if r.label == "pave_v0" else r.variant
        if not var:
            continue
        full = "oracle" if var == "oracle_jsq_routing" else "pave"
        mu, lo, hi, _, _ = paired(gp, {"pipeline": r.pipeline, "trace": r.trace, "m": r.m, "target": r.target}, r.label, full, "G16")
        f = fl[(fl["label"] == r.label) & (fl["pipeline"] == r.pipeline)] if len(fl) else fl
        rr = runs[(runs["label"] == r.label) & (runs["pipeline"] == r.pipeline)]
        d = r._asdict()
        d.update({"variant_label": r.label, "design_part": DESIGN_PART[var], "delta_vs_full_pct": mu, "delta_ci_lo_pct": lo, "delta_ci_hi_pct": hi,
                  "transition_total_s_p50": float(f["total_s"].median()) if len(f) and f["total_s"].notna().any() else np.nan,
                  "migrated_requests_mean": float(f["migrated"].sum() / max(1, len(rr))) if len(f) else 0.0,
                  "interrupted_extra_wait_s_mean": float(np.mean([iw[x] for x in rr["run_id"] if x in iw])) if any(x in iw for x in rr["run_id"]) else np.nan,
                  "full_label": full})
        notes = [d["notes"]] if d["notes"] else []
        if np.isnan(mu):
            notes.append("delta empty: zero goodput of the full policy on every seed")
        if np.isnan(d["transition_total_s_p50"]):
            notes.append("no flip in the measured window")
        if np.isnan(d["interrupted_extra_wait_s_mean"]):
            notes.append("interrupted wait empty: no attempts log")
        d["notes"] = "; ".join(notes)
        d.pop("Index", None)
        rows.append(d)
    fd = summary / "figure_data"; fd.mkdir(exist_ok=True)
    out = {"figB9_ablation.csv": write(fd, "figB9_ablation.csv", pd.DataFrame(rows))}
    out["figA6_transition_breakdown.csv"] = write(fd, "figA6_transition_breakdown.csv", a6_rows(fl, runs, ["pave|no_migration", "pave|no_migration_random"]))
    return out


def e7(summary: Path, inputs: str, ref=None, **_):
    runs, gp, agg = with_ref(summary, ref)
    a = g16_table(runs, gp, agg)
    only_scale = lambda lab: "{" not in lab or all(kv.startswith("startup_scale=") for kv in lab.split("{", 1)[1].rstrip("}").split(","))
    a = a[a["policy"].isin(["pave", "dynamollm", "cornserve"]) & (a["variant"] == "") & a["label"].map(only_scale)].copy()
    a["startup_scale"] = [float(dict(kv.split("=") for kv in p.split(";") if kv).get("startup_scale", 1.0)) for p in a["params"]]
    from .run import PIPELINES, load_case
    gen = {}
    for p in PIPES:
        _, case, lad = load_case(str(Path(inputs).resolve()), p, "hardware_matched", "interp")
        donor, rep_ids = lad.conversions[1][0]                     # the first ladder step: one A100 generator becomes a single-card PE
        pe = next(r for r in lad.levels[1]["instances"] if r["id"] in rep_ids)
        gen[p] = (case.profiles.startup(pe, True), case.profiles.startup(donor, True))
    a["pe_startup_s"] = [gen[p][0] * sc for p, sc in zip(a["pipeline"], a["startup_scale"])]
    a["gen_startup_s"] = [gen[p][1] * sc for p, sc in zip(a["pipeline"], a["startup_scale"])]
    a = a[a["pipeline"].isin(sorted(set(runs[runs["experiment"] == "e7"]["pipeline"])))]
    fd = summary / "figure_data"; fd.mkdir(exist_ok=True)
    return {"figB10_startup_sensitivity.csv": write(fd, "figB10_startup_sensitivity.csv", a)}

# ---------------------------------------------------------------- follow-up diagnostics: e5d (B8b, B8c), e0c (B5b), e3r (B6c)
def delta_cols(a, gp, versus, col):
    """this row's label against `versus` in the same pipeline / trace / m / target, paired by seed on G16: label / versus - 1 (%)"""
    mu, lo, hi = [], [], []
    for r in a.itertuples():
        if r.label == versus:
            x = (0.0, 0.0, 0.0)
        else:
            x = paired(gp, {"pipeline": r.pipeline, "trace": r.trace, "m": r.m, "target": r.target}, r.label, versus, "G16")[:3]
        mu.append(x[0]); lo.append(x[1]); hi.append(x[2])
    a[f"{col}_pct"], a[f"{col}_ci_lo_pct"], a[f"{col}_ci_hi_pct"] = mu, lo, hi
    a["notes"] = [n + ("" if not np.isnan(m) else ("; " if n else "") + f"{col} empty: {versus} has zero goodput on every seed or did not run here")
                  for n, m in zip(a["notes"], mu)]
    return a


def square_intervals(ms, me, period, share):
    """long and typical intervals of a square wave (long part first in every period) clipped to [ms, me)"""
    lo, ty = [], []
    k = int(np.floor(ms / period))
    while k * period < me:
        a, b, c = k * period, k * period + share * period, (k + 1) * period
        for (x, y), out in (((a, b), lo), ((b, c), ty)):
            x, y = max(x, ms), min(y, me)
            if y > x:
                out.append((x, y))
        k += 1
    return lo, ty


def level_segments(flips, level0, end):
    """(start, end, level) pieces from t = 0; a flip changes the level when it completes; None when the run leaves the ladder"""
    segs, t, lv = [], 0.0, level0
    for f in sorted(flips, key=lambda f: f["detected_s"]):
        if f.get("completed_s") is None:
            continue
        tc = float(f["completed_s"])
        segs.append((t, tc, lv))
        t, lv = tc, f.get("to_level")
    segs.append((t, end, lv))
    return segs


def overlap(segs, intervals, pred):
    tot = 0.0
    for a, b, lv in segs:
        if lv is None or not pred(lv):
            continue
        for x, y in intervals:
            tot += max(0.0, min(b, y) - max(a, x))
    return tot


def burst_rows(raw_dirs, runs, agg) -> pd.DataFrame:
    """per run on a square wave: share of long-phase time spent at level 0 (no extra PE), share of typical time spent above level 0,
    add-PE delay from the start of the current long burst, remove-PE delay from the end of the last burst; then mean over seeds"""
    from .model import signature
    per = []
    for r in runs[runs["trace_kind"] == "square"].itertuples():
        d = next((rd / r.run_id for rd in raw_dirs if (rd / r.run_id / "flips.json").exists()), None)
        if d is None:
            continue
        rj = json.loads((d / "run.json").read_text())
        flips = json.loads((d / "flips.json").read_text())
        levels = rj.get("ladder_levels") or []
        sig0 = signature(rj["initial_instances"])
        if sig0 not in levels or any(f.get("to_level") is None for f in flips):
            continue                                                 # off-ladder deployments (Helix-style) have no level timeline
        tm = rj["trace_meta"]
        P, sh = float(tm["square"]["period_s"]), float(tm["square"]["long_share"])
        ms, me = float(tm["measure_start_s"]), float(tm["measure_end_s"])
        lo, ty = square_intervals(ms, me, P, sh)
        segs = level_segments(flips, levels.index(sig0), me)
        L, T = sum(y - x for x, y in lo), sum(y - x for x, y in ty)
        meas = [f for f in flips if ms <= f["detected_s"] < me]
        # add / remove by the ladder level the controller moves to (pave|indep_plan logs every decision as a redeploy)
        up = lambda f: f["to_level"] > (f["from_level"] if f.get("from_level") is not None else -1)
        down = lambda f: f.get("from_level") is not None and f["to_level"] < f["from_level"]
        adds = [f["detected_s"] - np.floor(f["detected_s"] / P) * P for f in meas if up(f)]
        rems = [f["detected_s"] - (np.floor((f["detected_s"] - sh * P) / P) * P + sh * P) for f in meas if down(f)]
        per.append({"pipeline": r.pipeline, "policy": r.policy, "variant": r.variant, "params": r.params, "label": r.label, "trace": r.trace,
                    "period_s": P, "long_share": sh, "rate_frac": r.rate_frac, "rate_req_min": r.rate_req_min, "seed": r.seed,
                    "long_low": overlap(segs, lo, lambda v: v == 0) / L if L else np.nan,
                    "typ_high": overlap(segs, ty, lambda v: v > 0) / T if T else np.nan,
                    "n_add": len(adds), "n_rem": len(rems), "adds": adds, "rems": rems, "burst_s": sh * P})
    if not per:
        return pd.DataFrame(columns=FIG_COLS["figB8c_burst_response.csv"] + ["notes"])
    pr = pd.DataFrame(per)
    g = agg[(agg["grid"] == "G16") & (agg["m"] == 5.0) & (agg["target"] == 0.99)].set_index(["pipeline", "trace", "label"])["goodput_mean"]
    rows = []
    for (pipe, lab, tr, frac), x in pr.groupby(["pipeline", "label", "trace", "rate_frac"]):
        f = x.iloc[0]
        adds = [v for a in x["adds"] for v in a]; rems = [v for a in x["rems"] for v in a]
        rates = np.array(sorted(pr[(pr["pipeline"] == pipe) & (pr["label"] == lab) & (pr["trace"] == tr)]["rate_req_min"].unique()))
        gm = g.get((pipe, tr, lab), np.nan)
        op = int(not np.isnan(gm) and len(rates) > 0 and abs(rates[np.argmin(np.abs(rates - gm))] - f["rate_req_min"]) < 1e-9)
        notes = []
        if not adds:
            notes.append("no add-PE flip in the measured window")
        if not rems:
            notes.append("no remove-PE flip in the measured window")
        rows.append({"pipeline": pipe, "policy": f["policy"], "variant": f["variant"], "params": f["params"], "label": lab, "period_s": f["period_s"],
                     "long_share": f["long_share"], "rate_frac": frac, "n_runs": len(x), "long_time_low_share": float(x["long_low"].mean()),
                     "typical_time_high_share": float(x["typ_high"].mean()), "flips_add_mean": float(x["n_add"].mean()),
                     "flips_remove_mean": float(x["n_rem"].mean()), "add_delay_s_p50": float(np.median(adds)) if adds else np.nan,
                     "add_delay_s_p90": float(np.percentile(adds, 90)) if adds else np.nan,
                     "add_after_burst_share": float(np.mean([a >= f["burst_s"] for a in adds])) if adds else np.nan,
                     "remove_delay_s_p50": float(np.median(rems)) if rems else np.nan, "op_point_m5_99": op, "trace": tr, "notes": "; ".join(notes)})
    return pd.DataFrame(rows)


def e5d(summary: Path, inputs: str, ref=None, **_):
    runs, gp, agg = with_ref(summary, ref)
    a = g16_table(runs, gp, agg, attrs=("period_s", "long_share"))
    a = a[a["trace_kind"] == "square"].copy()
    a["period_s"] = a["period_s"].astype(float); a["long_share"] = a["long_share"].astype(float)
    a["flips_per_hour"] = a["flips_mean"]
    a = delta_cols(a, gp, "pave", "delta_vs_pave")
    fd = summary / "figure_data"; fd.mkdir(exist_ok=True)
    out = {"figB8b_oscillation_diagnosis.csv": write(fd, "figB8b_oscillation_diagnosis.csv", a)}
    br = burst_rows([raw_dir(summary)] + [raw_dir(Path(r)) for r in ref or []], runs, agg)
    out["figB8c_burst_response.csv"] = write(fd, "figB8c_burst_response.csv", br)
    return out


def e0c(summary: Path, inputs: str, ref=None, **_):
    runs, gp, agg = load(summary)
    tr_idx = runs.drop_duplicates("trace").set_index("trace")["start_idx10"].astype(int).to_dict()
    e0cells, e0runs = None, None
    for rdir in ref or []:
        f = Path(rdir) / "figure_data" / "figB5_shortfall_cells.csv"
        if f.exists():
            e0cells = pd.read_csv(f, keep_default_na=False, na_values=[""], low_memory=False)
            e0cells = e0cells[e0cells["label"] == "pave"].set_index(["pipeline", "hour", "m", "target"])["shortfall_pct"]
            e0runs = pd.read_csv(Path(rdir) / "runs.csv", keep_default_na=False, na_values=[""], low_memory=False)
    att = [mcol(m) for m in M_LIST] + ["flips_measured", "measured_requests"]
    rows = []
    for (pipe, tr), rr in runs.groupby(["pipeline", "trace"]):
        idx = tr_idx[tr]; hour = idx // 6
        phases = hour_labels(inputs, idx)[0]
        same = np.nan
        if e0runs is not None:
            s0 = rr[(rr["seed"] == 0) & rr["label"].isin(["pave", "oracle"])].set_index("run_id")[att]   # the lines E0 ran
            e0 = e0runs[e0runs["run_id"].isin(s0.index)].drop_duplicates("run_id").set_index("run_id")[att]
            same = int(len(e0) == len(s0) > 0 and np.allclose(s0.loc[e0.index].to_numpy(float), e0.to_numpy(float), rtol=0, atol=1e-12))
        for lab in [x for x in ("pave", "pave|fast_up") if x in set(rr["label"])]:
            for m in M_LIST:
                for tgt in TARGETS:
                    key = {"pipeline": pipe, "trace": tr, "m": m, "target": tgt}
                    mu, lo, hi, n, per = paired(gp, key, lab, "oracle", "G16")
                    sf = {s: -100 * v for s, v in per.items()}
                    A = agg[(agg["grid"] == "G16") & (agg["pipeline"] == pipe) & (agg["trace"] == tr) & (agg["m"] == m) & (agg["target"] == tgt)].set_index("label")
                    e0v = e0cells.get((pipe, hour, m, tgt), np.nan) if (e0cells is not None and lab == "pave") else np.nan
                    notes = []
                    if not sf:
                        notes.append("shortfall empty: no seed with both lines and Oracle goodput > 0")
                    if lab != "pave":
                        notes.append("E0 columns empty: E0 did not run this variant")
                    elif np.isnan(e0v) or np.isnan(same):
                        notes.append("E0 reference not given or cell not in E0")
                    rows.append({"pipeline": pipe, "label": lab, "hour": hour, "hour_label_utc": utc_of_idx10(idx), "phases": phases, "m": m, "target": tgt,
                                 "shortfall_seed0_pct": sf.get(0, np.nan), "shortfall_mean_pct": -mu, "shortfall_ci_lo_pct": -hi, "shortfall_ci_hi_pct": -lo,
                                 "shortfall_min_pct": min(sf.values()) if sf else np.nan, "shortfall_max_pct": max(sf.values()) if sf else np.nan, "n_seeds": n,
                                 "goodput_mean": A["goodput_mean"].get(lab, np.nan), "goodput_oracle_mean": A["goodput_mean"].get("oracle", np.nan),
                                 "e0_seed0_shortfall_pct": e0v, "e0_seed0_runs_identical": same if lab == "pave" else np.nan, "trace": tr, "start_idx10": idx,
                                 "notes": "; ".join(notes)})
    fd = summary / "figure_data"; fd.mkdir(exist_ok=True)
    return {"figB5b_worst_cells_seeds.csv": write(fd, "figB5b_worst_cells_seeds.csv", pd.DataFrame(rows))}


def e3r(summary: Path, inputs: str, ref=None, **_):
    runs, gp, agg = with_ref(summary, ref)
    a = g16_table(runs, gp, agg, attrs=("mapping",))
    a = a[(a["trace_kind"] != "vote") & a["label"].isin(["static_low", "pave|noswitch_low", "pave", "oracle"])].copy()
    a = delta_cols(a, gp, "static_low", "gain_vs_static")
    a = delta_cols(a, gp, "pave|noswitch_low", "gain_vs_noswitch_low")
    a["trace_label"] = a["trace"]
    a["trace"] = [f"natural_{m}" if k == "natural" else k for k, m in zip(a["trace_kind"], a["mapping"].fillna(""))]
    fd = summary / "figure_data"; fd.mkdir(exist_ok=True)
    return {"figB6c_routing_check.csv": write(fd, "figB6c_routing_check.csv", a.drop(columns=["mapping"]))}


# ---------------------------------------------------------------- E10: six continuous hours (B11)
E10_LINES = ("static_low", "helix", "cornserve", "dynamollm", "splitwise", "pave")   # deployable lines; pave|noswitch_peak is reported apart


def e10(summary: Path, inputs: str, **_):
    import gzip
    from .plan4 import E10_START, E10_HOURS
    runs, gp, agg = load(summary)
    fd = summary / "figure_data"
    fd.mkdir(exist_ok=True)
    out = {}
    # B11 goodput over the six hours (G16), every parameter set; best line = best deployable line with each adaptive baseline at its best set
    a = agg[agg["grid"] == "G16"].copy()
    rows = []
    for (pipe, m, tgt), g in a.groupby(["pipeline", "m", "target"]):
        best_of = g.groupby(["policy", "variant"])["goodput_mean"].max().to_dict()
        dep = g[(g["variant"] == "") & g["policy"].isin(E10_LINES)]
        dep = dep[[r.goodput_mean >= best_of[(r.policy, r.variant)] - 1e-12 for r in dep.itertuples()]]
        bl = dep.loc[dep["goodput_mean"].idxmax()] if len(dep) else None
        for r in g.itertuples():
            same = g[(g["policy"] == r.policy) & (g["variant"] == r.variant)]
            is_best = int(r.goodput_mean >= same["goodput_mean"].max() - 1e-12)
            if r.label == "pave":
                mu, lo, hi = 0.0, 0.0, 0.0
            else:
                mu, lo, hi = paired(gp, {"pipeline": pipe, "trace": r.trace, "m": m, "target": tgt}, "pave", r.label, "G16")[:3]
            sel = runs[(runs["pipeline"] == pipe) & (runs["label"] == r.label)]
            fph = flips_at(sel, {}, r.goodput_mean) / E10_HOURS if len(sel) else np.nan
            notes = []
            if np.isnan(mu):
                notes.append("pave_gain empty: zero goodput of this policy on every seed")
            if np.isnan(fph):
                notes.append("flips_per_hour empty: no run at this point")
            rows.append({"pipeline": pipe, "policy": r.policy, "variant": r.variant, "params": r.params, "m": m, "target": tgt, "label": r.label,
                         "goodput_mean": r.goodput_mean, "goodput_std": r.goodput_std, "n_seeds": r.n_seeds, "is_best_params": is_best,
                         "is_deployable_best_params": int(r.variant == "" and r.policy in E10_LINES and is_best == 1),
                         "norm_to_best_line": (r.goodput_mean / bl["goodput_mean"]) if bl is not None and bl["goodput_mean"] > 0 else np.nan,
                         "best_line_label": bl["label"] if bl is not None else "", "pave_gain_pct": mu, "pave_gain_ci_lo_pct": lo,
                         "pave_gain_ci_hi_pct": hi, "flips_per_hour": fph, "notes": "; ".join(notes)})
    out["figB11_goodput_6h.csv"] = write(fd, "figB11_goodput_6h.csv", pd.DataFrame(rows))
    # B11 timeline: GPUs serving PE (ready <= t < retired) from instances.jsonl.gz of the full-log runs; t in minutes from the measured start
    rd = raw_dir(summary)
    tl, phases = [], None
    for r in runs.itertuples():
        f = rd / r.run_id / "instances.jsonl.gz"
        if not f.exists():
            continue
        rj = json.loads((rd / r.run_id / "run.json").read_text())
        ms = float(rj["trace_meta"]["measure_start_s"]); me = float(rj["trace_meta"]["measure_end_s"])
        if phases is None:
            phases = [{"idx10": E10_START - 3 + i, "window_start_utc": utc_of_idx10(E10_START - 3 + i),
                       "t_start_min": (w["start_tick"] / 1e9 - ms) / 60, "t_end_min": (w["end_tick"] / 1e9 - ms) / 60,
                       "label": "long" if w["resolved"] == "Long" else "typical"} for i, w in enumerate(rj["trace_meta"]["vote_windows"])]
        ev = {}
        with gzip.open(f, "rt") as fh:
            for line in fh:
                x = json.loads(line)
                if "PE" not in x["raw"]["stages"] or x.get("ready_s") is None:
                    continue
                n = len(x["raw"]["gpu_ids"])
                ev[x["ready_s"]] = ev.get(x["ready_s"], 0) + n
                if x.get("retired_s") is not None:
                    ev[x["retired_s"]] = ev.get(x["retired_s"], 0) - n
        cur = 0
        for t in sorted(ev):
            cur += ev[t]
            tl.append({"pipeline": r.pipeline, "policy": r.policy, "variant": r.variant, "params": r.params, "label": r.label,
                       "rate_frac": r.rate_frac, "seed": r.seed, "t_min": (t - ms) / 60, "pe_gpus": cur})
        tl.append({"pipeline": r.pipeline, "policy": r.policy, "variant": r.variant, "params": r.params, "label": r.label,
                   "rate_frac": r.rate_frac, "seed": r.seed, "t_min": (me - ms) / 60, "pe_gpus": cur})
    out["figB11_timeline.csv"] = write(fd, "figB11_timeline.csv", pd.DataFrame(tl, columns=FIG_COLS["figB11_timeline.csv"]))
    out["figB11_phases.csv"] = write(fd, "figB11_phases.csv", pd.DataFrame(phases or [], columns=FIG_COLS["figB11_phases.csv"]))
    # B11 by hour: attainment of the arrivals of each measured hour (summary.json attainment_by_hour) at 0.8 / 0.9 / 1.0 x C0
    lab = {w["idx10"]: ("L" if w["label"] == "long" else "T") for w in (phases or [])}
    bh = {}
    for r in runs[runs["rate_frac"].round(3).isin([0.8, 0.9, 1.0])].itertuples():
        s = json.loads((rd / r.run_id / "summary.json").read_text())
        for h, v in (s.get("attainment_by_hour") or {}).items():
            for m in M_LIST:
                bh.setdefault((r.pipeline, r.policy, r.variant, r.params, r.label, round(r.rate_frac, 3), int(h), m), []).append(v["attainment"][f"{m:g}"])
    brows = []
    for (pipe, pol, var, prm, label, rf, h, m), xs in sorted(bh.items()):
        i0 = E10_START + 6 * h
        brows.append({"pipeline": pipe, "policy": pol, "variant": var, "params": prm, "label": label, "rate_frac": rf, "hour": h,
                      "hour_start_utc": utc_of_idx10(i0), "phases": "".join(lab.get(i0 + k, "?") for k in range(6)), "m": m,
                      "attain_mean": float(np.mean(xs)), "attain_min": float(np.min(xs)), "n_seeds": len(xs)})
    out["figB11_by_hour.csv"] = write(fd, "figB11_by_hour.csv", pd.DataFrame(brows, columns=FIG_COLS["figB11_by_hour.csv"]))
    return out


EXPERIMENTS = {"e0b": e0b, "e0": e0, "e1": e1, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "e5d": e5d, "e0c": e0c, "e3r": e3r,
               "e10": e10}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--summary", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--ref", nargs="*", default=[], help="summary dirs of reference experiments (E1 and E0b for E3/E4/E6/E7; E5 for e5d, E0 for e0c, E3 for e3r)")
    a = ap.parse_args(argv)
    out = EXPERIMENTS[a.experiment](Path(a.summary), a.inputs, ref=[Path(x) for x in a.ref])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
