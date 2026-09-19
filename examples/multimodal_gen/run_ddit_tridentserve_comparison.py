"""Run three functional component/ablation curves and read corrected FlexDiT.

No test harness, synthetic experiments, GPU serving, or baseline reruns.
All generated files and solver temporaries must remain outside the repo.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

sys.dont_write_bytecode = True

from analyze_ddit_tetriserve_comparison import case_analysis, chart, jsonl, write_csv
from ddit_mock_simulator import DDiTProfile, SimulationConfig, _write_jsonl, write_outputs
from ddit_tridentserve_mock_simulator import (
    EPS, EXPERIMENT, NATIVE, NO_SCALE, POLICIES, REFERENCE, SLO_SCALES, UNIFIED,
    FlexDiTNoScaleUp, TridentServeMockSimulator, audit_result, validate_profile,
)
from tetriserve_mock.replay import load_case, rate_dir, sha256_file
from run_ddit_legodiffusion_comparison import child_env, inventory, read_json, replay_from_inputs, write_json
from tridentserve_upstream import K_SET, UPSTREAM_COMMIT, UPSTREAM_SHA256, UPSTREAM_URL, solver_info

EXAMPLES = Path(__file__).resolve().parent
REPO = EXAMPLES.parents[1]
DESKTOP = Path.home() / "Desktop"
DEFAULT_GF = DESKTOP / "gf_dit_comparison_20260915_103844"
DEFAULT_FLEX = DESKTOP / "hungry_fixed_vs_gf_20260915_115721"
RATES = ("0.02", "0.04", "0.06", "0.2", "0.6", "1.0", "2.0", "burst")
ALL_POLICIES = (*POLICIES, REFERENCE)
LABELS = {NATIVE: "A Trident native", UNIFIED: "B Unified widths", NO_SCALE: "C Flex no scale-up", REFERENCE: "D FlexDiT"}
NEW_FILES = ("tridentserve_upstream.py", "ddit_tridentserve_mock_simulator.py", "run_ddit_tridentserve_comparison.py")
UPSTREAM_FILES = ("multi_machine_efficient_ilp.py", "scheduler.py", "async_serving_engine.py", "LICENSE")
WAIT_KINDS = ("dispatch_interval_with_capacity", "resource_unavailable")
LIMITATIONS = (
    "A is the released online scheduling component on a common backend, not the full TridentServe system.",
    "B replaces only efficiency-qualified widths with FlexDiT's candidates, in both eligibility and late-reward feasibility. B is diagnostic, not native TridentServe.",
    "C inherits corrected FlexDiT's policy and event loop; only its scale-up method is disabled. D is read-only corrected existing data from the identical backend source.",
    "Common FIFO TE lanes bind nodes before the ILP. This restricts author cross-node allocation and excludes TE from GPU accounting.",
    "DiT is profiled whole-stage service; VAE releases DiT resources then obtains one rank on the same node. Batched placement, loading, interference and extra transfer/migration costs are omitted.",
    "The author 0.5-second rate limiter is simulated, not a barrier or polling cost. The first ready task after a long idle period may dispatch immediately. Solver wall time is recorded, not added to simulated latency.",
    "The native late reward rises with lateness and is capped at the on-time reward; no EDF or new tie-break is substituted.",
    "SLO/deadline use arrival plus 10 times the eight-GPU TE+DiT+VAE reference, overriding the released code's deadline generator.",
    "All policies keep their own scheduling after the last arrival until every VAE completes, with no drops or shared FIFO drain policy.",
    "One 128-request trace per rate; burst is finite batch draining. No significance, sustainable-throughput, or native-system superiority claim follows.",
)


def read_manifest(root):
    manifest = read_json(root / "inputs/manifest.json")
    if manifest.get("experiment") != EXPERIMENT:
        raise ValueError("Not an owned TridentServe experiment directory")
    return manifest


def prepare(root, args, rates, protected):
    info = solver_info()
    profile_path = args.profile_path.resolve()
    profile = DDiTProfile.load(profile_path, "z-image")
    validate_profile(profile)
    import PIL

    roots = [args.gf_dit_root.resolve(), args.flexdit_root.resolve()]
    for source in roots:
        if read_json(source / "status.json")["status"] != "completed":
            raise ValueError(f"Incomplete source experiment: {source}")
        if read_json(source / "inputs/manifest.json")["profile_sha256"] != sha256_file(profile_path):
            raise ValueError("Baseline/profile checksum mismatch")
        for relative in inventory(source):
            path = source / relative
            protected[str(path)] = sha256_file(path)
    base = EXAMPLES / "ddit_mock_simulator.py"
    if sha256_file(base) != sha256_file(roots[1] / "inputs/ddit_mock_simulator.py"):
        raise ValueError("C/D would use different FlexDiT implementations")
    if sha256_file(args.upstream_dir / UPSTREAM_FILES[0]) != UPSTREAM_SHA256:
        raise ValueError("Upstream ILP is not the inspected fixed revision")
    (root / "inputs/upstream").mkdir()
    for name in UPSTREAM_FILES:
        source = (args.upstream_dir / name).resolve()
        protected[str(source)] = sha256_file(source)
        shutil.copyfile(source, root / "inputs/upstream" / name)
    for path in EXAMPLES.rglob("*.py"):
        protected[str(path)] = sha256_file(path)
    protected[str(profile_path)] = sha256_file(profile_path)
    protected[info["cbc_path"]] = sha256_file(Path(info["cbc_path"]))
    for name in NEW_FILES:
        ast.parse((EXAMPLES / name).read_text(encoding="utf-8"), filename=name)
    for name in (*NEW_FILES, "ddit_mock_simulator.py", "analyze_ddit_tetriserve_comparison.py"):
        shutil.copyfile(EXAMPLES / name, root / "inputs" / name)
    shutil.copyfile(profile_path, root / "inputs/profile.json")
    sources, hashes = {}, {}
    for rate in rates:
        source = roots[0] / "inputs" / f"{rate_dir(rate)}.json"
        shutil.copyfile(source, root / "inputs" / source.name)
        replay = replay_from_inputs(root, rate)
        case = load_case(roots[1] / "runs", rate, profile, REFERENCE)
        if case.arrivals != replay.arrivals or case.summary.get("dit_resize_semantics") != "step_boundary":
            raise ValueError("Input differs from corrected FlexDiT")
        if Counter(a.resolution for a in replay.arrivals) != {"720p": 32, "2k": 96}:
            raise ValueError("Incorrect input population")
        for i, arrival in enumerate(replay.arrivals):
            expected = 0 if rate == "burst" else i / float(rate)
            if not math.isclose(arrival.time, expected, rel_tol=0, abs_tol=EPS):
                raise ValueError("Arrival pattern differs from approved fixed interval")
        sources[rate] = str(case.directory)
        hashes[rate] = replay.workload_hash
    manifest = {
        "experiment": EXPERIMENT, "rates": rates, "new_policies": list(POLICIES),
        "readonly_flexdit": sources, "workload_sha256": hashes, "profile_sha256": sha256_file(profile_path),
        "source_profile": str(profile_path), "source_sha256": {name: sha256_file(EXAMPLES / name) for name in NEW_FILES},
        "flex_backend_sha256": sha256_file(base), "solver": {**info, "cbc_sha256": protected[info["cbc_path"]]},
        "upstream": {"commit": UPSTREAM_COMMIT, "url": UPSTREAM_URL, "license": "Apache-2.0",
                     "files_sha256": {name: sha256_file(root / "inputs/upstream" / name) for name in UPSTREAM_FILES}},
        "python": sys.version, "pillow_version": PIL.__version__,
        "configuration": {"num_nodes": 2, "gpus_per_node": 8, "model_id": "z-image", "requests": 128,
            "steps": 50, "resolutions": {"720p": 32, "2k": 96}, "te_mode": "lane", "vae_k": 1,
            "schedule_interval_s": 0.5, "native_efficiency_threshold": 0.8,
            "native_widths": {"720p": [1], "2k": [1, 2]}, "unified_widths": {"720p": [1, 2, 4], "2k": [1, 2, 4, 8]},
            "extra_transfer_cost_s": 0, "extra_migration_cost_s": 0, "batch_size": 1,
            "slo_reference": "TE + 50*DiT[8] + VAE[8]", "slo_scales": SLO_SCALES, "deadline_scale": 10},
        "limitations": LIMITATIONS,
    }
    write_json(root / "inputs/protected_files.json", protected)
    write_json(root / "inputs/manifest.json", manifest)
    return manifest


def run_case(root, rate, policy):
    manifest = read_manifest(root)
    if rate not in manifest["rates"] or policy not in POLICIES:
        raise ValueError("Case is not in the manifest")
    replay = replay_from_inputs(root, rate)
    out = root / "runs" / rate_dir(rate) / policy
    out.mkdir(parents=True, exist_ok=False)
    config = SimulationConfig(profile_path=str(root / "inputs/profile.json"), policy=REFERENCE,
                              ratios=(0.25, 0.75), rate=rate, out_dir=str(out))
    simulator = (FlexDiTNoScaleUp(config, replay) if policy == NO_SCALE else
                 TridentServeMockSimulator(config, replay, unified=policy == UNIFIED))
    state = {"status": "running", "policy": policy, "rate": rate, "configuration": asdict(config),
             "workload_sha256": replay.workload_hash, "experiment": EXPERIMENT}
    write_json(out / "manifest.json", state)
    started = time.monotonic()
    try:
        result = simulator.run()
        write_outputs(result, out)
        _write_jsonl(out / "tridentserve_decisions.jsonl", result.get("decisions", []))
        _write_jsonl(out / "dispatch_wait_intervals.jsonl", result.get("dispatch_wait_intervals", []))
        validation = audit_result(result, replay, simulator.profile)
        write_json(out / "validation.json", validation)
        state.update(status="completed", summary=result["summary"], valid=True)
        print(json.dumps({"rate": rate, "policy": policy, "completed": 128,
                          "p50": result["summary"]["p50"], "slo5": result["summary"]["slo5"],
                          "queue_free_count": validation["queue_free_count"]}), flush=True)
    except BaseException as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        _write_jsonl(out / "partial_op_trace.jsonl", simulator.op_trace_records)
        _write_jsonl(out / "partial_rank_switch.jsonl", simulator.rank_switch_records)
        _write_jsonl(out / "partial_decisions.jsonl", getattr(simulator, "decisions", []))
        write_json(out / "failure_state.json", {"requests": [asdict(r) for r in simulator.requests],
            "events": simulator.events, "nodes": [asdict(n) for n in simulator.nodes],
            "executing": {rid: asdict(step) for rid, step in simulator.dit_step_pending.items()}})
        raise
    finally:
        state["cpu_wall_s"] = time.monotonic() - started
        write_json(out / "manifest.json", state)


def enrich(rows, metrics, directory, policy):
    with (directory / "ddit_lifecycle.csv").open(encoding="utf-8", newline="") as stream:
        raw = {r["request_id"]: r for r in csv.DictReader(stream)}
    for row in rows:
        waits = [row[k] for k in ("wait_te", "wait_dit", "pause", "wait_vae")]
        if any(not math.isfinite(v) or v < -EPS for v in waits):
            raise RuntimeError("Negative or nonfinite waiting")
        row["positive_wait_s"] = sum(max(0, v) for v in waits)
        row["numerical_wait_residual_s"] = sum(min(0, v) for v in waits)
        row["queue_free"] = row["positive_wait_s"] <= EPS
        if row["inflight_rank_changes"] or not math.isclose(row["gpu_seconds"], row["ownership"], abs_tol=EPS, rel_tol=0):
            raise RuntimeError("Invalid execution/ownership")
        if not math.isclose(row["latency"], row["positive_wait_s"] + row["te"] + row["dit"] + row["vae"], abs_tol=EPS, rel_tol=0):
            raise RuntimeError("Latency decomposition does not reconcile")
        for scale in SLO_SCALES:
            row[f"slo{scale}"] = int(row["latency"] <= scale * row["unit_slo"])
        for kind in WAIT_KINDS:
            row[f"dit_wait_{kind}_s"] = float(raw[row["request_id"]][f"dit_wait_{kind}_s"]) if policy in (NATIVE, UNIFIED) else None
        if policy in (NATIVE, UNIFIED) and not math.isclose(
            row["wait_dit"], sum(row[f"dit_wait_{k}_s"] for k in WAIT_KINDS), abs_tol=EPS, rel_tol=0
        ):
            raise RuntimeError("Dispatch wait observations do not reconcile")
    for m in metrics:
        subset = [r for r in rows if m["resolution"] == "all" or r["resolution"] == m["resolution"]]
        m.update(display_policy=LABELS[policy], queue_free_count=sum(r["queue_free"] for r in subset),
                 queue_free_case=all(r["queue_free"] for r in subset),
                 mean_wait=sum(r["positive_wait_s"] for r in subset) / len(subset))
        for scale in SLO_SCALES:
            hits = sum(r[f"slo{scale}"] for r in subset)
            m[f"slo{scale}_count"], m[f"slo{scale}"] = hits, hits / len(subset)
        for kind in WAIT_KINDS:
            m[f"mean_dit_wait_{kind}_s"] = (sum(r[f"dit_wait_{kind}_s"] for r in subset) / len(subset)
                                           if policy in (NATIVE, UNIFIED) else None)


def analyze(root):
    manifest = read_manifest(root)
    profile = DDiTProfile.load(root / "inputs/profile.json", "z-image")
    all_metrics, windows, drains, paired, comparisons, decisions = [], [], [], [], [], []
    for rate in manifest["rates"]:
        print(f"Analyzing {rate}", flush=True)
        by_policy, metric_maps, series = {}, {}, {}
        for policy in ALL_POLICIES:
            directory = (Path(manifest["readonly_flexdit"][rate]) if policy == REFERENCE else
                         root / "runs" / rate_dir(rate) / policy)
            output = root / "analysis" / rate_dir(rate) / policy
            rows, curve, metrics, w, drain = case_analysis(directory, profile, rate, policy, output)
            enrich(rows, metrics, directory, policy)
            saved = read_json(directory / "summary.json")
            for key in ("mean", "p50", "p99", "slo5", "slo10"):
                if not math.isclose(metrics[0][key], saved[key], rel_tol=0, abs_tol=EPS):
                    raise RuntimeError(f"Saved summary differs from raw trace: {rate}/{policy}/{key}")
            write_csv(output / "requests.csv", rows)
            write_csv(output / "metrics.csv", metrics)
            by_policy[policy] = {r["request_id"]: r for r in rows}
            metric_maps[policy] = {m["resolution"]: m for m in metrics}
            series[LABELS[policy]] = curve
            all_metrics.extend(metrics)
            windows.extend(w)
            drains.append(drain)
            if policy in (NATIVE, UNIFIED):
                records = jsonl(directory / "tridentserve_decisions.jsonl")
                rounds = [d for d in records if d["event"] == "ilp_round"]
                dispatches = [d for d in records if d["event"] == "dit_dispatch"]
                for res in ("all", "720p", "2k"):
                    selected = [d for d in dispatches if res == "all" or d["resolution"] == res]
                    decisions.append({"rate": rate, "policy": policy, "resolution": res,
                        "dispatches": len(selected), "ilp_rounds_all_resolutions": len(rounds),
                        "solver_wall_s_all_resolutions": sum(d["solver_wall_s"] for d in rounds),
                        "late_dispatches": sum(d["deadline_slack_s"] < 0 for d in selected),
                        "predicted_on_time_dispatches": sum(d["predicted_on_time"] for d in selected),
                        "mean_selected_efficiency": sum(d["efficiency"] for d in selected) / len(selected),
                        **{f"dispatches_k{k}": sum(d["k"] == k for d in selected) for k in K_SET}})
        for arrival in replay_from_inputs(root, rate).arrivals:
            rid = arrival.request_id
            current = [by_policy[p][rid] for p in ALL_POLICIES]
            if len({r["arrival_index"] for r in current}) != 1 or any(
                r["resolution"] != arrival.resolution or r["arrival"] != arrival.time for r in current
            ):
                raise RuntimeError("Same-ID comparison changed inputs")
            pair = {"rate": rate, "request_id": rid, "resolution": arrival.resolution,
                    "arrival_index": current[0]["arrival_index"], "arrival_s": arrival.time}
            for policy, row in zip(ALL_POLICIES, current):
                for key in ("latency", "positive_wait_s", "wait_te", "wait_dit", "pause", "wait_vae", "te", "dit", "vae",
                            "gpu_seconds", "ownership", "billed_dit", "billed_vae", "queue_free", "scale_ups", "scale_downs",
                            "completion_index", "underopt_execution", *(f"slo{s}" for s in SLO_SCALES),
                            *(f"steps_k{k}" for k in K_SET), *(f"dit_wait_{k}_s" for k in WAIT_KINDS)):
                    pair[f"{policy}_{key}"] = row[key]
            paired.append(pair)
        for res in ("all", "720p", "2k"):
            for before, after, purpose in ((NATIVE, UNIFIED, "efficiency_filter"), (NO_SCALE, REFERENCE, "scale_up"),
                                            (NATIVE, REFERENCE, "component_not_single_mechanism"),
                                            (UNIFIED, REFERENCE, "diagnostic_not_single_mechanism")):
                a, b = metric_maps[before][res], metric_maps[after][res]
                diff = {"rate": rate, "resolution": res, "before": before, "after": after, "purpose": purpose}
                for key in ("mean", "p50", "p99", "mean_dit", "mean_wait", "mean_gpu_seconds", "mean_vae"):
                    diff[f"before_{key}"], diff[f"after_{key}"] = a[key], b[key]
                    diff[f"after_{key}_reduction_pct"] = 100 * (a[key] - b[key]) / a[key] if a[key] > EPS else None
                for scale in SLO_SCALES:
                    key = f"slo{scale}"
                    diff[f"before_{key}"], diff[f"after_{key}"] = a[key], b[key]
                    diff[f"after_{key}_gain_pp"] = 100 * (b[key] - a[key])
                comparisons.append(diff)
        last = max(a.time for a in replay_from_inputs(root, rate).arrivals)
        for key in ("queue", "completed", "ownership"):
            chart(root / "analysis" / f"{rate_dir(rate)}_{key}.png", series, last, key,
                  f"Component/ablation comparison: {rate} req/s, {key}")
    for name, records in (("metrics", all_metrics), ("paired_requests", paired), ("comparisons", comparisons),
                           ("windows", windows), ("draining", drains), ("decision_summary", decisions)):
        write_csv(root / "analysis" / f"{name}.csv", records)
    for key in ("mean", "p50", "p99", "mean_dit", "mean_wait", "mean_gpu_seconds", "queue_free_count", *(f"slo{s}" for s in SLO_SCALES)):
        wide = []
        for rate in manifest["rates"]:
            values = {m["policy"]: m[key] for m in all_metrics if m["rate"] == rate and m["resolution"] == "all"}
            wide.append({"rate": rate, **{LABELS[p]: values[p] for p in ALL_POLICIES}})
        write_csv(root / f"summary_{key}.csv", wide)
    write_report(root, manifest, all_metrics, windows, drains, comparisons)


def write_report(root, manifest, metrics, windows, drains, comparisons):
    def metric(rate, policy, res="all"):
        return next(m for m in metrics if (m["rate"], m["policy"], m["resolution"]) == (rate, policy, res))

    lines = ["# TridentServe component and FlexDiT ablation", "", EXPERIMENT, "",
        "A, B and C were newly run; D was read from the corrected existing experiment. No tests or synthetic cases were run.",
        "Times below are seconds, GPU cost is GPU-seconds/request. CSV SLO fractions are 0..1; this report prints percentages.", "",
        "## Scope", "", *[f"- {s}" for s in LIMITATIONS], "", f"Author ILP: {UPSTREAM_URL}",
        "Efficiency gate T(1)/(k*T(k)) >= 0.8 admits 720p {1}, 2k {1,2}; B instead admits 720p {1,2,4}, 2k {1,2,4,8}.",
        "All on-time assignments receive 1000. Minimizing idle GPUs can select a wider on-time allocation even though no extra deadline reward is earned.",
        "Late rewards increase with lateness, capped at 1000. This released objective is not EDF and should not be described as simple shortest-job scheduling.", "",
        "## Overall metrics", "", "| Rate | Policy | Mean | p50 | p99 | DiT service | Wait | GPU-s | SLO5 % | SLO10 % | No-wait |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for rate in manifest["rates"]:
        for policy in ALL_POLICIES:
            m = metric(rate, policy)
            lines.append(f'| {rate} | {LABELS[policy]} | {m["mean"]:.3f} | {m["p50"]:.3f} | {m["p99"]:.3f} | {m["mean_dit"]:.3f} | {m["mean_wait"]:.3f} | {m["mean_gpu_seconds"]:.3f} | {100*m["slo5"]:.4f} | {100*m["slo10"]:.4f} | {m["queue_free_count"]}/128 |')
    lines += ["", "## SLO1-5/10", "", "| Rate | Policy | SLO1 % | SLO2 % | SLO3 % | SLO4 % | SLO5 % | SLO10 % |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for rate in manifest["rates"]:
        for policy in ALL_POLICIES:
            m = metric(rate, policy)
            lines.append("| " + " | ".join([rate, LABELS[policy]] + [f'{100*m[f"slo{s}"]:.4f}' for s in SLO_SCALES]) + " |")
    lines += ["", "## Low-input-rate behavior and dispatch waiting", "",
        "Dispatch-interval waiting is counted only when the bound node has an eligible width available but the next ILP round has not dispatched the request. "
        "Resource-unavailable waiting is counted when it has no eligible width. These are state-based observations, not counterfactual causal effects. "
        "TE admission waiting is separate. No-wait requires total positive waiting <= 1e-6 seconds.", "",
        "| Rate | Resolution | Policy | E2E | DiT | Wait | GPU-s | Scale-ups/request | No-wait |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for rate in manifest["rates"]:
        if rate not in RATES[:3]:
            continue
        for res in ("720p", "2k"):
            for policy in ALL_POLICIES:
                m = metric(rate, policy, res)
                lines.append(f'| {rate} | {res} | {LABELS[policy]} | {m["mean"]:.6f} | {m["mean_dit"]:.6f} | {m["mean_wait"]:.6f} | {m["mean_gpu_seconds"]:.6f} | {m["mean_scale_ups"]:.4f} | {m["queue_free_count"]}/{m["count"]} |')
    lines += ["", "| Rate | Policy | TE wait | Dispatch interval with capacity | No eligible free width | Solver wall s |",
              "|---|---|---:|---:|---:|---:|"]
    for rate in manifest["rates"]:
        for policy in (NATIVE, UNIFIED):
            m = metric(rate, policy)
            summary = read_json(root / "runs" / rate_dir(rate) / policy / "summary.json")
            lines.append(f'| {rate} | {LABELS[policy]} | {m["mean_wait_te"]:.6f} | {m["mean_dit_wait_dispatch_interval_with_capacity_s"]:.6f} | {m["mean_dit_wait_resource_unavailable_s"]:.6f} | {summary["solver_wall_s"]:.3f} |')
    lines += ["", "## Mechanism ablations", "",
        "Positive latency reductions and SLO point gains below favor the AFTER curve. A->B diagnoses width filtering; C->D diagnoses scale-up. "
        "B->C is not a single-factor comparison. If C and D never scale up at low load, their agreement cannot establish a starvation-priority benefit.", "",
        "| Rate | Change | p50 reduction % | p99 reduction % | SLO5 gain pp | DiT service delta s | Waiting delta s | GPU-s delta |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in comparisons:
        if c["resolution"] != "all" or c["purpose"] not in ("efficiency_filter", "scale_up"):
            continue
        lines.append(f'| {c["rate"]} | {LABELS[c["before"]]} -> {LABELS[c["after"]]} | {c["after_p50_reduction_pct"]:.3f} | {c["after_p99_reduction_pct"]:.3f} | {c["after_slo5_gain_pp"]:.4f} | {c["after_mean_dit"]-c["before_mean_dit"]:+.3f} | {c["after_mean_wait"]-c["before_mean_wait"]:+.3f} | {c["after_mean_gpu_seconds"]-c["before_mean_gpu_seconds"]:+.3f} |')
    lines += ["", "## Arrival and drain windows", "",
        "| Rate | Policy | Arrival queue nonempty % | Avg arrival queue | Backlog at last arrival | Drain seconds |",
        "|---|---|---:|---:|---:|---:|"]
    for rate in manifest["rates"]:
        for policy in ALL_POLICIES:
            w = next(w for w in windows if (w["rate"], w["policy"], w["window"]) == (rate, policy, "arrival"))
            d = next(d for d in drains if (d["rate"], d["policy"]) == (rate, policy))
            fraction, average = w.get("nonempty_fraction_queue"), w.get("avg_queue")
            fraction = "N/A" if fraction is None else f"{100*fraction:.2f}"
            average = "N/A" if average is None else f"{average:.3f}"
            lines.append(f'| {rate} | {LABELS[policy]} | {fraction} | {average} | {d["backlog_at_last_arrival"]} | {d["drain_s"]:.3f} |')
    lines += ["", "## DisagFusion: qualitative only", "",
        "DisagFusion adjusts encoder/DiT/decoder instance counts and overlaps stage transfers, not an executing request's SP width. "
        "These mechanisms can complement FlexDiT. This backend has free TE lanes and no transfer/buffer/instance-startup cost; "
        "a quantitative port would remove the mechanisms being evaluated. No DisagFusion baseline was run.",
        "Paper: https://arxiv.org/abs/2605.25550 . The inspected LightX2V controller is commit aeed0443b4da666a314f3efe3d8044b0f5ff8a73, "
        "lightx2v/disagg/services/controller.py. Its utilization/queue triggers and cooldown are not sufficient evidence of the paper's learned predictor.", "",
        "## Evidence and use in a rebuttal", "",
        "Use A/B and C/D to discuss resource/latency tradeoffs, not to claim a full-system win. TridentServe already supports phase-specific allocations; "
        "phase decoupling alone is not a distinguishing contribution. A lower DiT service time is not sufficient if waiting, GPU cost or SLO attainment worsens.",
        "Complete per-resolution metrics and paired requests are in metrics.csv and paired_requests.csv. comparisons.csv gives both absolute values and gains.",
        "Per-case decisions expose widths, efficiency, rewards and allocations. dispatch_wait_intervals.jsonl records interval/resource observations. "
        "windows.csv, draining.csv and plots separate arrivals from draining. integrity.json verifies source/baseline preservation."]
    (root / "analysis/report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def child(root, stage, rate=None, policy=None):
    label = stage + ("_" + rate_dir(rate) + "_" + policy if rate else "")
    command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--out-dir", str(root), "--stage", stage]
    if rate:
        command += ["--rate", rate, "--policy", policy]
    with (root / "tmp" / f"{label}.log").open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=root / "tmp", env=child_env(root), stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=os.name != "nt")
        try:
            code = process.wait(timeout=600 if stage == "case" else 300)
        except BaseException:
            if process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=stream, stderr=stream, timeout=20)
                else:
                    import signal
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=20)
            raise
    if code:
        raise RuntimeError(f"{label} failed; see tmp/{label}.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-path", type=Path, default=EXAMPLES / "ddit_profile_a100_data.json")
    parser.add_argument("--gf-dit-root", type=Path, default=DEFAULT_GF)
    parser.add_argument("--flexdit-root", type=Path, default=DEFAULT_FLEX)
    parser.add_argument("--upstream-dir", type=Path, help="Read-only fixed-version source snapshot, including LICENSE")
    parser.add_argument("--dependency-dir", type=Path, help="Optional isolated PuLP installation outside the repo")
    parser.add_argument("--rates", default=",".join(RATES))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--stage", choices=("case", "analysis"), help=argparse.SUPPRESS)
    parser.add_argument("--rate", choices=RATES, help=argparse.SUPPRESS)
    parser.add_argument("--policy", choices=POLICIES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.dependency_dir:
        deps = args.dependency_dir.resolve()
        if not deps.is_dir() or deps == REPO or REPO in deps.parents:
            parser.error("Dependency directory must exist outside the workspace")
        sys.path.insert(0, str(deps))
        os.environ["PYTHONPATH"] = str(deps) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    if args.stage:
        if args.out_dir is None:
            parser.error("Internal stage requires --out-dir")
        read_manifest(args.out_dir)
        if args.stage == "case":
            if not args.rate or not args.policy:
                parser.error("Case requires rate and policy")
            run_case(args.out_dir, args.rate, args.policy)
        else:
            analyze(args.out_dir)
        return
    if args.upstream_dir is None:
        parser.error("--upstream-dir is required for fixed-source provenance")
    requested = [r.strip() for r in args.rates.split(",")]
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(RATES):
        parser.error("Rates must be a nonempty unique subset of the approved eight")
    rates = [r for r in RATES if r in requested]
    root = (args.out_dir or DESKTOP / time.strftime("tridentserve_comparison_%Y%m%d_%H%M%S")).resolve()
    if DESKTOP.resolve() not in root.parents:
        raise ValueError("All outputs must be in a fresh Desktop directory")
    for source in (REPO, args.gf_dit_root, args.flexdit_root, args.upstream_dir, args.dependency_dir):
        if source is not None:
            source = source.resolve()
            if root == source or root in source.parents or source in root.parents:
                raise ValueError("Output overlaps code, dependencies or source data")
    root.mkdir(parents=True, exist_ok=False)
    for name in ("inputs", "runs", "analysis", "tmp"):
        (root / name).mkdir()
    os.environ.update(child_env(root))
    before = inventory(REPO)
    write_json(root / "inputs/workspace_before.json", before)
    state = {"status": "preparing", "experiment": EXPERIMENT, "rates": rates, "new_policies": POLICIES,
             "completed_cases": [], "tests_run": False, "synthetic_experiments_run": False,
             "baseline_reruns": False, "expected_new_cases": len(rates) * len(POLICIES)}
    protected = {}
    write_json(root / "status.json", state)
    print(f"Output: {root}", flush=True)
    try:
        prepare(root, args, rates, protected)
        command = ["python", "-B", "examples/multimodal_gen/run_ddit_tridentserve_comparison.py",
                   "--upstream-dir", str(args.upstream_dir.resolve()), "--rates", ",".join(rates)]
        if args.dependency_dir:
            command += ["--dependency-dir", str(args.dependency_dir.resolve())]
        (root / "usage.md").write_text(
            "# TridentServe component comparison\n\nRun from the repository; choose a NEW Desktop output directory.\n\n```powershell\n"
            + subprocess.list2cmdline(command) + '\n```\n\n'
            "Optional --out-dir, --profile-path, --gf-dit-root, --flexdit-root override outputs/read-only inputs. "
            "--upstream-dir must contain multi_machine_efficient_ilp.py, scheduler.py, async_serving_engine.py and LICENSE from the fixed commit. "
            "PuLP/CBC must already be available; no auto-install or approximate fallback is attempted.\n\n"
            "Outputs are inputs/, runs/rr_*/<policy>/, analysis/, tmp/, summary_<metric>.csv and status.json. "
            "CSV is authoritative; SLO fractions use 0..1, times seconds, resources GPU-seconds/request. "
            "A/B/C are newly run; D is corrected existing FlexDiT. A case timeout is 600s, analysis 300s, solver 60s. "
            "A nonoptimal solution or invalid trace stops the experiment. No tests, synthetic runs or GPU services are started.\n",
            encoding="utf-8")
        state["status"] = "running"
        write_json(root / "status.json", state)
        for rate in rates:
            for policy in POLICIES:
                print(f"Running {rate} {policy}", flush=True)
                child(root, "case", rate, policy)
                state["completed_cases"].append({"rate": rate, "policy": policy})
                write_json(root / "status.json", state)
                print(f"Completed {len(state['completed_cases'])}/{state['expected_new_cases']}: {rate} {policy}", flush=True)
        state["status"] = "analyzing"
        write_json(root / "status.json", state)
        child(root, "analysis")
        state["status"] = "completed"
    except BaseException as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        changed = [p for p, h in protected.items() if not Path(p).is_file() or sha256_file(Path(p)) != h]
        after = inventory(REPO)
        integrity = {"changed_protected_files": changed, "new_workspace_files": sorted(set(after) - set(before)),
                     "removed_workspace_files": sorted(set(before) - set(after)), "protected_file_count": len(protected)}
        if changed or integrity["new_workspace_files"] or integrity["removed_workspace_files"]:
            state.update(status="failed", integrity_error=integrity)
        write_json(root / "integrity.json", integrity)
        write_json(root / "status.json", state)
    print(json.dumps(state, indent=2), flush=True)
    if state["status"] != "completed":
        raise RuntimeError("Experiment integrity failed")


if __name__ == "__main__":
    main()
