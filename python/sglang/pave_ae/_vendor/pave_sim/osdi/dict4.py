"""Writes summary/<exp>/DATA_DICTIONARY.md: every file in the directory and every column, with units (plan 10.3).
usage: python -m pave_sim.osdi.dict4 --summary <summary/<exp>>"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

COL = {
    # identity and configuration
    "run_id": "id of one simulation run = pipeline-policy-hash(config without code, log tier, experiment); raw data in raw/<exp>/<run_id>/",
    "experiment": "experiment id (e0b, e0, e1, e3, e4, e5, e6, e7; follow-up diagnostics e5d, e0c, e3r)",
    "pipeline": "HY_W21, HY_W22 (HunyuanVideo-PE + Wan2.1 / Wan2.2), QW_W21, QW_W22 (Qwen-PE + Wan2.1 / Wan2.2); ALL = mean over the 4",
    "policy": "base policy: static_low (static = ladder level 0), helix (Helix-style, planned at a hindsight mean length), cornserve, dynamollm, splitwise (adaptive baselines), pave, pave_v0 (old rule), oracle",
    "variant": "PAVE variant of plan 4.2 (empty = full policy); pave|noswitch_peak = PAVE pinned at the top ladder level",
    "params": "controller parameters, 'key=value;...' sorted (plan_length = Helix planning length in tokens; alpha, period_s, theta_s = adaptive baseline knobs)",
    "label": "policy[|variant][{non-default params}]: the line name used for pairing and in figures",
    "trace": "trace label: kind:start:window:long length[:warm-up]; i<n> = start index in 10-minute windows from 2024-10-15 12:00 UTC",
    "trace_kind": "vote (two levels + vote), mixed, natural, percentile, square",
    "start_idx10": "start of the measured hour, in 10-minute windows from 2024-10-15 12:00 UTC",
    "warmup_s": "warm-up before the measured window (s); served but not scored",
    "vote_window_s": "vote window (s); 600 in the main trace",
    "long_len": "long PE output length (tokens); 1840 HY / 870 QW in the main trace",
    "mapping": "natural trace length mapping (quantile or proportional)",
    "period_s": "square wave period (s)", "long_share": "square wave long-phase share",
    "plan_length": "Helix-style planning length (tokens)", "startup_scale": "multiplier on instance startup time (E7)",
    "rate_frac": "arrival rate as a multiple of C0 (C0 = static capacity at the typical length)",
    "rate_req_min": "arrival rate (req/min)", "rate": "arrival rate (req/min)",
    "seed": "Poisson arrival seed", "log_tier": "light / standard / full / timeline (plan 4.6)",
    # run results
    "measured_requests": "requests arriving inside the measured window", "completed_requests": "of those, completed",
    "requests_total": "all simulated requests including warm-up",
    "throughput_req_min": "completions inside the measured window per minute (req/min)",
    "latency_p50_s": "median end-to-end latency of measured requests (s)", "latency_p99_s": "p99 end-to-end latency (s)",
    "latency_mean_s": "mean end-to-end latency (s)",
    "flips_measured": "reconfigurations detected inside the measured window", "flips_total": "reconfigurations in the whole run",
    "flips_add": "add-PE flips in the measured window", "flips_remove": "remove-PE flips", "flips_redeploy": "redeploy flips (Cornserve, indep_plan)",
    "level_time_share": "JSON: share of the measured window spent at each ladder level ('None' = off-ladder deployment)",
    "wait_PE_mean_s": "mean PE queueing delay of measured requests (s)", "wait_DiT_mean_s": "mean DiT queueing delay (s)",
    "pe_length_mean": "mean PE output length of measured requests (tokens)", "long_fraction": "share of measured requests at the long length",
    "wall_s": "simulation wall time (s)", "code": "code commit", "status": "ok = every measured request completed",
    "attain_m1_5": "SLO attainment at m = 1.5 (share of measured requests with latency <= m x L0)",
    "attain_m2": "SLO attainment at m = 2", "attain_m2_5": "SLO attainment at m = 2.5", "attain_m3": "SLO attainment at m = 3",
    "attain_m4": "SLO attainment at m = 4", "attain_m5": "SLO attainment at m = 5", "attain_m7_5": "SLO attainment at m = 7.5",
    "attain_m10": "SLO attainment at m = 10",
    # goodput
    "m": "SLO multiple: a request meets the SLO when its latency <= m x L0 (L0 = no-queue latency of a median request)",
    "target": "required SLO attainment (0.9 or 0.99)",
    "grid": "rate grid used: GF (35 rates, headline numbers) or G16 (16 rates, cross-experiment comparisons)",
    "goodput": "DistServe goodput: highest grid rate whose attainment >= target, interpolated linearly to the next rate (req/min)",
    "goodput_grid_rate": "the highest passing grid rate itself (req/min)",
    "flags": "below_grid (no rate passes: goodput 0) / above_grid (top rate passes: goodput = top rate) / empty",
    "dip_below": "1 when a lower rate fails although a higher one passes (max-passing definition keeps the higher one)",
    "goodput_mean": "mean of per-seed goodput (req/min)", "goodput_std": "sample std over seeds (req/min)",
    "goodput_min": "min over seeds", "goodput_max": "max over seeds",
    "goodput_pooled": "goodput of the attainment curve that pools the seeds' requests at each rate (req/min)",
    "pooled_vs_mean_pct": "goodput_pooled / goodput_mean - 1 (%)", "n_seeds": "number of seeds",
    "policy_a": "label of the policy whose gain is reported", "policy_b": "label of the comparison policy",
    "gain_mean_pct": "mean over seeds of goodput_a / goodput_b - 1 (%), paired by seed",
    "gain_ci_lo_pct": "2.5% bootstrap bound over seeds (%)", "gain_ci_hi_pct": "97.5% bootstrap bound over seeds (%)",
    "n_zero_b": "seeds where policy_b had zero goodput (excluded from the gain)",
    # window choice
    "start_utc": "start of the measured hour (UTC, month-day hour:minute)",
    "goodput_pave": "PAVE goodput_mean on GF (req/min; x C0 for ALL)", "goodput_static": "static goodput_mean",
    "goodput_helix": "Helix-style goodput_mean", "best_adaptive_name": "the adaptive baseline with the highest goodput_mean (per_pipeline for ALL)",
    "goodput_best_adaptive": "its goodput_mean", "goodput_noswitch_peak": "PAVE pinned at the top level", "goodput_oracle": "Oracle goodput_mean",
    "gain_vs_static_pct": "PAVE vs static, paired by seed (%)", "gain_vs_helix_pct": "PAVE vs Helix-style (%)",
    "gain_vs_best_adaptive_pct": "PAVE vs the best adaptive baseline (%)", "gain_vs_noswitch_peak_pct": "PAVE vs pinned top level (%)",
    "shortfall_vs_oracle_pct": "1 - PAVE / Oracle, paired by seed (%)",
    "flips_mean": "PAVE flips in the measured window at the rate nearest its goodput, mean over seeds",
    "goodput_unit": "req_min, or x_C0 for ALL rows (goodput / C0 averaged over pipelines)",
    "flags_pave": "goodput flags of PAVE", "flags_static": "goodput flags of static", "flags_oracle": "goodput flags of Oracle",
    "azure_long_share_pct": "Azure requests in the measured hour with output >= 98 tokens (%)",
    "azure_median": "median Azure output length in the measured hour (tokens)", "azure_requests": "Azure requests in the measured hour",
    "C0_req_min": "C0 of the pipeline (req/min); 1 for ALL rows, whose goodputs are in units of C0",
    "notes": "why a cell of this row is empty (e.g. the comparison policy had zero goodput on every seed, so the gain is undefined)",
}
for c in ("static", "helix", "best_adaptive", "noswitch_peak"):
    COL[f"gain_vs_{c}_ci_lo_pct"] = f"2.5% bootstrap bound of gain_vs_{c}_pct (%)"
    COL[f"gain_vs_{c}_ci_hi_pct"] = f"97.5% bootstrap bound of gain_vs_{c}_pct (%)"
FILES = {
    "runs.csv": "one row per simulation run (plan 10.3)", "goodput.csv": "one row per configuration x m x target x seed x grid",
    "goodput_agg.csv": "per configuration x m x target x grid, aggregated over seeds", "gains.csv": "paired gains between policies, bootstrap over seeds",
    "window_choice.csv": "E0b: per candidate window, pipeline, m, target, PAVE against every opponent (plan 8)",
}

COL.update({
    "hour": "hour of the week (measured hour starts at hour x 60 min after 2024-10-15 12:00 UTC)", "hour_label_utc": "start of the measured hour (UTC)",
    "long_windows": "number of 10-minute windows voted long inside the measured hour (0-6)",
    "phase_changes": "label changes from the last warm-up window through the measured hour",
    "phases": "vote labels of the 6 measured windows (T typical, L long)",
    "n_hours": "number of (hour) cells in the group", "norm_goodput_mean": "mean of goodput / Oracle goodput (same hour, pipeline, m, target; G16)",
    "norm_goodput_p25": "25th percentile of goodput / Oracle goodput", "norm_goodput_p75": "75th percentile", "norm_goodput_min": "minimum",
    "oracle_goodput": "Oracle goodput of the same cell (req/min)", "shortfall_pct": "1 - goodput / Oracle goodput (%); negative = above Oracle",
    "oracle_zero": "1 when Oracle goodput is 0 in this cell (excluded from table 4)",
    "shortfall_median_pct": "median shortfall over hour x pipeline cells (%)", "shortfall_p90_pct": "90th percentile shortfall (%)",
    "shortfall_max_pct": "worst shortfall (%)", "share_within_3pct": "share of cells with shortfall <= 3%", "n_cells": "cells counted",
    "share_above_oracle_2pct": "share of cells more than 2% above Oracle (K3)",
})
FILES.update({"hours.csv": "E0: one row per measured hour with its vote labels", "figB4_norm_goodput_by_longshare.csv": "E0: figure B4",
              "figB5_shortfall_cells.csv": "E0: figure B5, one row per hour x pipeline x policy", "tab4_shortfall_summary.csv": "E0: table 4",
              "figB9b_noswitch_by_longshare.csv": "E0: figure B9b"})

COL.update({
    # E9 (a) lengths
    "pe_model": "HY (Hunyuan PE, txt of 3000 requests) or QW (Qwen2.5-14B PE, txt of 1400 requests)",
    "bin_lo": "lower edge of the histogram bin (tokens)", "bin_hi": "upper edge of the histogram bin (tokens)", "count": "requests (or windows) in the bin",
    "n": "number of requests", "mode": "peak of a Gaussian KDE on log10 length (tokens)", "median": "median (tokens)", "mean": "mean (tokens)",
    "p10": "10th percentile (tokens)", "p25": "25th percentile (tokens)", "p75": "75th percentile (tokens)", "p90": "90th percentile (tokens)",
    "p99": "99th percentile (tokens)", "max": "maximum (tokens)", "typical_level": "typical PE length used in traces (512 HY / 128 QW)",
    "long_level": "1-in-3000-requests return level: peaks over the p90 threshold, generalized Pareto MLE (tokens)",
    "long_level_ci_lo": "5% bootstrap bound of long_level (1000 resamples; 90% interval)", "long_level_ci_hi": "95% bootstrap bound of long_level",
    "share_ge_long_level_pct": "share of txt requests at or above the trace long length 1840 / 870 (%)",
    "long_level_trace": "long length used in the main trace (1840 HY / 870 QW)", "gpd_xi": "GPD shape", "gpd_sigma": "GPD scale (tokens)",
    "gpd_threshold": "POT threshold = p90 (tokens)", "ci_level_pct": "confidence level of the interval (%)",
    "upper_half_mean": "mean of the upper half of txt (the equal-percentile anchor, tokens)",
    # E9 (b) Azure structure
    "window_min": "window length (minutes)", "n_windows": "windows with at least 10 requests", "peak1": "lower KDE peak of window medians (tokens)",
    "peak2": "upper KDE peak of window medians (tokens)", "valley": "KDE minimum between the peaks (tokens)",
    "valley_depth_pct": "1 - density at the valley / lower peak density (%)", "idx10": "10-minute window index from 2024-10-15 12:00 UTC",
    "window_start_utc": "window start (UTC)", "azure_requests": "Azure requests in the window", "long_share": "share of Azure requests with output >= 98 tokens",
    "window_median": "median Azure output length in the window (tokens)", "window_mean": "mean Azure output length in the window (tokens)",
    "voted_label": "phase label from the simulator's 10-minute vote (long / typical)", "boundary": "length boundary between typical and long (tokens)",
    "long_request_share_pct": "share of requests at or above the boundary (%)", "long_window_share_pct": "share of 10-minute windows voted long (%)",
    "agreement_with_98_pct": "share of windows labelled the same as with boundary 98 (%)", "phases_per_week": "number of phases (runs of equal labels) in the week",
    "median_phase_min": "median phase duration (minutes)", "n_main_shape_windows": "start windows with the main shape (3 typical warm-up, 3 typical, 3 long)",
    "app": "Azure application key NumImages_ContextTokens", "requests": "requests of the app in the week",
    "active_window_share_pct": "share of 10-minute windows where the app makes >= 5% of the window's requests (%)",
    "any_request_window_share_pct": "share of windows with at least one request of the app (%)", "active_definition": "definition of an active window",
    "lag_min": "lag (minutes)", "autocorr": "autocorrelation of the 10-minute long share", "duration_min": "phase duration (minutes)",
    "start_idx10": "first window of the phase / measured hour", "mean_len": "mean PE length (tokens)",
    # E9 (c) ladder and ILP
    "level": "ladder level (0 = static; each level converts one A100 generator to a PE)", "pe_gpus": "GPUs used by PE instances",
    "capacity_req_min": "pipeline capacity at mean_len (req/min, fluid min over stages)", "is_best": "1 when the level has the highest capacity at mean_len",
    "indep_opt_capacity_req_min": "capacity of the ILP independent optimum planned at mean_len (capped at the planning range 2048 / 768)",
    "indep_plan_len": "planning length used for that optimum (tokens)", "from_len": "smallest mean length at which this level becomes best (tokens)",
    "txt_mean": "txt mean (tokens)", "txt_median": "txt median (tokens)", "plan_len": "ILP planning length (tokens)",
    "plan_name": "txt_median / txt_mean / typical / helix / long", "indep_signature": "instances of the ILP optimum, hardware:template x count",
    "indep_cap_typical": "its capacity at the typical length (req/min)", "indep_cap_long": "its capacity at the trace long length (req/min)",
    "indep_cap_at_len": "its capacity at plan_len (req/min)", "same_as_ladder_level": "ladder level with the same instances, -1 when off the ladder",
    "ladder_best_level": "best ladder level at plan_len", "ladder_cap_at_len": "best ladder capacity at plan_len (req/min)",
    "cap_gap_pct": "independent optimum vs best ladder level at plan_len (%)",
    "instances_changed_from_level0": "instances that must start to reach the optimum from level 0, minimal-change placement",
    "pe_restarted": "True when an original PE instance of level 0 is removed",
    # table 2
"generator": "video generator", "signature": "instances of the level, hardware:template x count",
    "cap_typical": "capacity at the typical length (req/min)", "cap_long": "capacity at the trace long length (req/min)", "L0_s": "no-queue latency of a median request (s)",
    "pe_startup_s": "startup time of a PE instance (s, optimized)", "gen_startup_s": "startup time of a generator instance (s, optimized)",
    "typical_len": "typical length (tokens)", "helix_plan_len": "Helix-style planning length (tokens)", "helix_signature": "Helix-style deployment",
    "helix_cap_typical": "Helix-style capacity at the typical length (req/min)", "helix_cap_long": "Helix-style capacity at the long length (req/min)",
    "C0": "capacity of level 0 at the typical length (req/min)",
    # E9 (d)
    "under_loss_pct": "capacity lost by level 0 in a long phase vs the best level (%)", "over_loss_pct": "capacity lost by the top level in a typical phase vs the best level (%)",
    "cap_low_typical": "level 0 at the typical length (req/min)", "cap_low_long": "level 0 at the long length", "cap_top_typical": "top level at the typical length",
    "cap_top_long": "top level at the long length", "cap_low": "time-weighted capacity of level 0 at this long share (req/min)", "cap_helix": "same for Helix-style",
    "cap_top": "same for the top level", "cap_oracle": "same for the best level in each phase (no switching cost)",
    "headroom_vs_low_pct": "cap_oracle / cap_low - 1 (%)", "headroom_vs_helix_pct": "cap_oracle / cap_helix - 1 (%)", "headroom_vs_top_pct": "cap_oracle / cap_top - 1 (%)",
    "headroom_vs_best_fixed_level_pct": "cap_oracle / best single ladder level at this share - 1 (%)",
    "a_typical": "PE A100 time / A100 DiT time of one request at the typical length", "a_long": "the same at the long length",
    "len_ratio": "long / typical length", "ceiling_pct": "(a_long - a_typ) / ((1 + a_typ)(1 + a_long)) with a_long = len_ratio x a_typ (%)",
    "ceiling_formula_pct": "the formula with this pipeline's a values (%)", "ceiling_continuous_pct": "numerical ceiling with infinitely divisible GPUs (%)",
    "ceiling_16gpu_pct": "ceiling with the 16-GPU ladder levels as the fixed options (%)", "gen_a100_s": "A100 DiT time of one request (s)",
    "pe_a100_s_typical": "single-A100 PE time at the typical length (s)", "pe_a100_s_long": "single-A100 PE time at the long length (s)",
})
FILES.update({k: f"E9: plan section 8, {k.split('_')[0]}" for k in ("figA2_pe_length_hist.csv", "figA2_pe_length_marks.csv", "figA2_azure_hist.csv",
              "figA2_azure_marks.csv", "figA3_ladder_capacity.csv", "figA3_change_points.csv", "tab_ilp_stats.csv", "figA4a_misconfig_loss.csv",
              "figA4b_headroom_vs_share.csv", "figA4c_ceiling_curve.csv", "figA4c_points.csv", "figA5_window_median_hist.csv",
              "figA5_window_median_marks.csv", "figA5_windows_10min.csv", "figA5_boundary.csv", "figA5_top_apps.csv", "figA5_autocorr.csv",
              "figA5_phase_durations.csv", "figA5_mean_len_percentile.csv", "tab2_setup.csv")})

COL.update({
    "attain_mean": "SLO attainment, mean over seeds", "attain_std": "SLO attainment, sample std over seeds",
    "attain_pooled": "SLO attainment of the seeds' requests pooled", "attain": "SLO attainment at m = 3, mean over seeds",
    "norm_to_oracle": "goodput_mean / Oracle goodput_mean (same pipeline, trace, m, target)",
    "pave_gain_pct": "PAVE goodput / this policy's goodput - 1, paired by seed, mean (%)", "pave_gain_ci_lo_pct": "2.5% bootstrap bound (%)",
    "pave_gain_ci_hi_pct": "97.5% bootstrap bound (%)", "is_best_params": "1 for the parameter set with the highest goodput_mean of this policy",
    "flips_measured_mean": "flips in the measured window, mean over seeds", "pe_restarts": "PE instances removed or converted per run (mean)",
    "wrong_flips": "flips per run whose PE direction is opposite to the Oracle's level at that moment (same rate and seed)",
    "transition_total_s_p50": "median time from decision to completion (s)", "detect_s_p50": "median detection delay = decision - last true phase change (s)",
    "drain_s_p50": "median wait from decision to the start of the launch (draining or migrating, s)", "startup_s_p50": "median startup of the new instances (s)",
    "direction": "add_pe, remove_pe or redeploy", "detected_s": "decision time (s from the segment start)", "from_level": "ladder level before",
    "to_level": "ladder level after (empty = off-ladder deployment)", "pe_gpus_before": "GPUs used by PE before the flip", "pe_gpus_after": "after the flip",
    "detect_s": "decision - last true phase change (s)", "drain_s": "launch start - decision (s)", "startup_s": "ready - launch start (s)",
    "total_s": "completion - decision (s)", "migrated": "requests migrated by the flip", "migrated_mean": "mean requests migrated per flip",
    "detect_s_p90": "90th percentile detection delay (s)", "drain_s_p90": "90th percentile drain (s)", "drain_s_max": "maximum drain (s)",
    "total_s_p50": "median transition total (s)", "total_s_p90": "90th percentile transition total (s)",
    "flips_per_hour": "flips in the measured hour at the rate nearest the goodput, mean over seeds",
    "window_s": "vote window (s)", "trace_label": "full trace label (kind:start:window:long length:warm-up)",
    "oracle_goodput": "Oracle goodput of the same cell (req/min)", "full_label": "the full policy this variant is compared with",
    "variant_label": "label of the variant", "design_part": "switching / routing / decide / detect / execute / startup",
    "delta_vs_full_pct": "variant goodput / full policy goodput - 1, paired by seed (%)", "delta_ci_lo_pct": "2.5% bootstrap bound (%)",
    "delta_ci_hi_pct": "97.5% bootstrap bound (%)", "migrated_requests_mean": "requests migrated per run in the measured window",
    "interrupted_extra_wait_s_mean": "mean extra queueing of requests whose stage was re-entered after a flip (s)",
    "anchor": "percentile (upper half of txt) / x2.2 / x3.41 / extreme (1-in-3000)",
    "pe_completions_per_min": "PE completions per minute in the measured window (= measured requests / 60), the evidence rate",
})
FILES.update({"flips_measured.csv": "one row per flip detected in the measured window (from raw flips.json)", "figB1_attainment_vs_rate.csv": "E1: figure B1",
              "figB2_goodput_main.csv": "E1: figure B2", "figB3_attainment_vs_slo.csv": "E1: figure B3", "tab3_adaptive_behavior.csv": "E1: table 3",
              "figA6_transition_breakdown.csv": "E1 / E6: figure A6", "tab5_overhead.csv": "E7: table 5 (single-process microbenchmarks, formulas, profiles)"})

# follow-up diagnostics after E5's stop condition (e5d, e0c, e3r; user decision 12-03)
COL.update({
    "delta_vs_pave_pct": "this line's goodput / full PAVE goodput - 1, same pipeline, trace, m, target, paired by seed on G16 (%)",
    "delta_vs_pave_ci_lo_pct": "2.5% bootstrap bound of delta_vs_pave_pct (%)", "delta_vs_pave_ci_hi_pct": "97.5% bootstrap bound of delta_vs_pave_pct (%)",
    "n_runs": "runs averaged in this row (one per seed)",
    "long_time_low_share": "share of the long-phase time (measured window) spent at ladder level 0, i.e. without extra PE; level changes when a flip completes",
    "typical_time_high_share": "share of the typical-phase time (measured window) spent above ladder level 0, i.e. holding extra PE",
    "flips_add_mean": "decisions in the measured window that move up the ladder (add PE), mean over seeds; for pave|indep_plan these are re-deployments",
    "flips_remove_mean": "decisions that move down the ladder (remove PE), mean over seeds",
    "add_delay_s_p50": "median over add-PE flips of (decision time - start of the current long burst) (s)",
    "add_delay_s_p90": "90th percentile of the same (s)",
    "add_after_burst_share": "share of add-PE decisions taken after the long burst they react to had already ended",
    "remove_delay_s_p50": "median over remove-PE flips of (decision time - end of the last long burst) (s)",
    "op_point_m5_99": "1 for the rate nearest this line's goodput_mean at m = 5, 99% (the operating point of the headline setting)",
    "shortfall_seed0_pct": "1 - goodput / Oracle goodput on seed 0 (%)", "shortfall_mean_pct": "mean over seeds of 1 - goodput / Oracle goodput, paired by seed (%)",
    "shortfall_ci_lo_pct": "2.5% bootstrap bound of shortfall_mean_pct (%)", "shortfall_ci_hi_pct": "97.5% bootstrap bound of shortfall_mean_pct (%)",
    "shortfall_min_pct": "smallest per-seed shortfall (%)", "goodput_oracle_mean": "Oracle goodput_mean of the same cell (req/min)",
    "e0_seed0_shortfall_pct": "PAVE shortfall of the same cell in E0 (seed 0, figB5_shortfall_cells.csv) (%)",
    "e0_seed0_runs_identical": "1 when every seed-0 run of this cell gives exactly the same attainment, flips and request count as the same run in E0",
    "gain_vs_noswitch_low_pct": "this line's goodput / PAVE pinned at level 0 (pave|noswitch_low) - 1, paired by seed (%)",
    "gain_vs_noswitch_low_ci_lo_pct": "2.5% bootstrap bound of gain_vs_noswitch_low_pct (%)", "gain_vs_noswitch_low_ci_hi_pct": "97.5% bootstrap bound (%)",
})
FILES.update({"figB8b_oscillation_diagnosis.csv": "e5d: figure B8 with the E5 lines plus pave|fast_up, pave|eager_remove, pave|indep_plan; each line against full PAVE",
              "figB8c_burst_response.csv": "e5d: how fast each ladder policy follows the square wave (time without extra PE in long bursts, time holding extra PE in typical parts, decision delays), per rate",
              "figB5b_worst_cells_seeds.csv": "e0c: E0's 10 worst PAVE cells against Oracle (m = 5, 99%) with 5 seeds, and pave|fast_up in the same cells",
              "figB6c_routing_check.csv": "e3r: E3's mixed / natural / equal-percentile traces; static, PAVE pinned at level 0 (static's deployment with PAVE's routing), PAVE, Oracle"})
COL.update({   # E10: six continuous hours around the main window
    "is_deployable_best_params": "1 if this row is a deployable line (static, Helix-style, an adaptive baseline, PAVE) at its best parameter set here",
    "norm_to_best_line": "goodput_mean / goodput_mean of the best deployable line here (adaptive baselines at their best parameter set; PAVE pinned at the top level is not a candidate)",
    "best_line_label": "label of that best deployable line",
    "t_min": "minutes from the start of the measured window (negative = warm-up)",
    "t_start_min": "window start, minutes from the start of the measured window (negative = warm-up)",
    "t_end_min": "window end, minutes from the start of the measured window",
    "hour_start_utc": "UTC start of this measured hour (trace time, MM-DD HH:MM)",
    "attain_min": "smallest per-seed attainment",
})
FILES.update({"figB11_goodput_6h.csv": "e10: six continuous hours (10-17 20:00 to 10-18 02:00 UTC, three phase changes); goodput on G16 of every line and parameter set, PAVE pinned at the top level apart",
              "figB11_timeline.csv": "e10: GPUs serving PE over time at 0.8 x C0 (full-log runs), one step series per run",
              "figB11_phases.csv": "e10: voted phase of each 10-minute window of the six hours (and the 30-minute warm-up)",
              "figB11_by_hour.csv": "e10: attainment of each measured hour's arrivals at 0.8 / 0.9 / 1.0 x C0"})

FILE_COL = {("figA5_phase_durations.csv", "label"): "phase label (long / typical)",
            ("figB5b_worst_cells_seeds.csv", "shortfall_max_pct"): "largest per-seed shortfall (%)",
            ("figB5b_worst_cells_seeds.csv", "label"): "pave or pave|fast_up (the line compared with Oracle)",
            ("figB5b_worst_cells_seeds.csv", "goodput_mean"): "goodput_mean of this line in the cell (req/min, G16)",
            ("figB5b_worst_cells_seeds.csv", "n_seeds"): "seeds paired with Oracle",
            ("figB6c_routing_check.csv", "gain_vs_static_pct"): "this line's goodput / static goodput - 1, paired by seed (%)",
            ("figB6c_routing_check.csv", "gain_vs_static_ci_lo_pct"): "2.5% bootstrap bound of gain_vs_static_pct (%)",
            ("figB6c_routing_check.csv", "gain_vs_static_ci_hi_pct"): "97.5% bootstrap bound of gain_vs_static_pct (%)",
            ("figB6c_routing_check.csv", "trace"): "mixed, natural_quantile, natural_proportional or percentile (equal-percentile)",
            ("figB6c_routing_check.csv", "flips_mean"): "flips in the measured window at the rate nearest this line's goodput, mean over seeds",
            ("figB8b_oscillation_diagnosis.csv", "flips_mean"): "flips in the measured window at the rate nearest this line's goodput, mean over seeds",
            ("figB8c_burst_response.csv", "trace"): "trace label of the square wave",
            ("tab5_overhead.csv", "item"): "what is measured or computed", ("tab5_overhead.csv", "unit"): "unit of mean / p50 / p99",
            ("tab5_overhead.csv", "n"): "number of samples", ("tab5_overhead.csv", "mean"): "mean", ("tab5_overhead.csv", "p50"): "median",
            ("tab5_overhead.csv", "p99"): "99th percentile", ("tab5_overhead.csv", "source"): "measured (this CPU) / formula / profile",
            ("tab5_overhead.csv", "note"): "how it was obtained",
            ("figA5_phase_durations.csv", "start_idx10"): "first 10-minute window of the phase",
            ("figB11_phases.csv", "label"): "voted phase of the 10-minute window (typical / long)",
            ("figB11_phases.csv", "idx10"): "10-minute window index of the trace (333..335 are warm-up)",
            ("figB11_timeline.csv", "pe_gpus"): "GPUs of PE instances that are ready and not retired from t_min on (step function)",
            ("figB11_timeline.csv", "seed"): "Poisson seed (full logs are kept at 0.8 x C0 only)",
            ("figB11_by_hour.csv", "hour"): "measured hour of the six (0..5)",
            ("figB11_by_hour.csv", "phases"): "voted phases of the hour's six 10-minute windows (T typical, L long)",
            ("figB11_by_hour.csv", "attain_mean"): "attainment of the requests arriving in this hour at SLO multiple m, mean over seeds",
            ("figB11_goodput_6h.csv", "flips_per_hour"): "flips in the six measured hours / 6 at the rate nearest this line's goodput, mean over seeds",
            ("figB11_goodput_6h.csv", "pave_gain_pct"): "PAVE goodput / this line's goodput - 1, paired by seed on G16 (%)"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    a = ap.parse_args(argv)
    sd = Path(a.summary)
    lines = [f"# Data dictionary: {sd.name}", "", "Units: rates and goodput in req/min, times in s, lengths in tokens; columns ending in _pct are percent (5.2 = 5.2%).",
             "Read with pandas.read_csv(path, keep_default_na=False, na_values=['']).", ""]
    missing = set()
    for f in sorted(list(sd.glob("*.csv")) + list((sd / "figure_data").glob("*.csv"))):
        with open(f, newline="", encoding="utf-8") as fh:
            cols = next(csv.reader(fh))
        rel = f.relative_to(sd)
        lines += [f"## {rel}", "", FILES.get(f.name, "see plan section 8"), ""]
        for c in cols:
            d = FILE_COL.get((f.name, c), COL.get(c))
            if d is None:
                missing.add(c)
                d = "(undocumented)"
            lines.append(f"- `{c}`: {d}")
        lines.append("")
    (sd / "DATA_DICTIONARY.md").write_text("\n".join(lines), encoding="utf-8")
    print({"files": len(lines), "undocumented": sorted(missing)})
    if missing:
        raise SystemExit(f"undocumented columns: {sorted(missing)}")


if __name__ == "__main__":
    main()
