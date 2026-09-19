"""Run eight paper-derived LegoDiffusion cases; compare read-only FlexDiT/GF-DiT.

Only this entry point and ddit_legodiffusion_mock_simulator.py are new code.
No unit tests, serving workers, GPU dependencies, or baseline reruns are used.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from ddit_mock_simulator import DDiTProfile, SimulationConfig, _write_jsonl, write_outputs
from ddit_legodiffusion_mock_simulator import (
    EPS, EXPERIMENT, LIMITATIONS, POLICY, SLO_SCALES, WIDTHS,
    LegoDiffusionMockSimulator, audit_result, parallelism_caps,
)
from tetriserve_mock.replay import Arrival, ReplayCase, load_case, rate_dir, sha256_file

EXAMPLES = Path(__file__).resolve().parent
REPO = EXAMPLES.parents[1]
DESKTOP = Path.home() / "Desktop"
DEFAULT_GF = DESKTOP / "gf_dit_comparison_20260915_103844"
DEFAULT_FLEX = DESKTOP / "hungry_fixed_vs_gf_20260915_115721"
DEFAULT_PAPER = Path.home() / "Downloads/LEGODIFFUSION Micro-Serving Text-to-Image Diffusion Workflows.pdf"
RATES = ("0.02", "0.04", "0.06", "0.2", "0.6", "1.0", "2.0", "burst")
POLICIES = ("hungry_first", "gf_dit", POLICY)
LABELS = {"hungry_first": "FlexDiT", "gf_dit": "GF-DiT", POLICY: "Lego-inspired"}
NEW_FILES = ("ddit_legodiffusion_mock_simulator.py", "run_ddit_legodiffusion_comparison.py")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def inventory(root):
    result = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != ".git"]
        result.extend(str((Path(base) / name).relative_to(root)) for name in files)
    return sorted(result)


def child_env(root):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    for name in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME"):
        env[name] = str(root / "tmp")
    return env


def replay_from_inputs(root, rate):
    raw = read_json(root / "inputs" / f"{rate_dir(rate)}.json")
    replay = ReplayCase(Path(raw["source_directory"]), rate,
                        tuple(Arrival(**a) for a in raw["arrivals"]), {}, [], raw["source_hashes"], {})
    if replay.workload_hash != raw["workload_sha256"]:
        raise ValueError("Replay checksum mismatch")
    return replay


def read_manifest(root):
    manifest = read_json(root / "inputs/manifest.json")
    if manifest.get("experiment") != EXPERIMENT:
        raise ValueError("Not an owned LegoDiffusion comparison directory")
    return manifest


def prepare(root, args, rates, protected):
    profile_path = args.profile_path.resolve()
    profile = DDiTProfile.load(profile_path, "z-image")
    caps = parallelism_caps(profile)
    if caps != {"dit": {"720p": 4, "2k": 8}, "vae": {"720p": 4, "2k": 1}}:
        raise ValueError("Profile does not match the approved parallelism caps")
    if importlib.util.find_spec("PIL") is None:
        raise RuntimeError("Pillow is required for the existing chart exporter; no serving dependencies will be installed")
    for name in NEW_FILES:
        path = EXAMPLES / name
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots = {"hungry_first": args.flexdit_root.resolve(), "gf_dit": args.gf_dit_root.resolve()}
    for policy, source in roots.items():
        if read_json(source / "status.json")["status"] != "completed":
            raise ValueError(f"Incomplete baseline: {source}")
        source_manifest = read_json(source / "inputs/manifest.json")
        if source_manifest["profile_sha256"] != sha256_file(profile_path):
            raise ValueError(f"Profile differs from {policy}")
        for relative in inventory(source):
            path = source / relative
            protected[str(path)] = sha256_file(path)
    # Hash the existing implementations without importing or executing them.
    for path in EXAMPLES.rglob("*.py"):
        protected[str(path)] = sha256_file(path)
    for path in (profile_path, args.paper_path.resolve()):
        protected[str(path)] = sha256_file(path)
    shutil.copyfile(profile_path, root / "inputs/profile.json")
    shutil.copyfile(args.paper_path, root / "inputs/legodiffusion_paper.pdf")
    for name in (*NEW_FILES, "ddit_mock_simulator.py", "analyze_ddit_tetriserve_comparison.py"):
        shutil.copyfile(EXAMPLES / name, root / "inputs" / name)
    sources, workload_hashes = {}, {}
    for rate in rates:
        source = roots["gf_dit"] / "inputs" / f"{rate_dir(rate)}.json"
        shutil.copyfile(source, root / "inputs" / source.name)
        replay = replay_from_inputs(root, rate)
        sources[rate] = {}
        for policy, parent in roots.items():
            case = load_case(parent / "runs", rate, profile, policy)
            if case.arrivals != replay.arrivals:
                raise ValueError(f"Replay differs from {policy}/{rate}")
            if policy == "hungry_first" and case.summary.get("dit_resize_semantics") != "step_boundary":
                raise ValueError("Refusing pre-fix Hungry baseline")
            sources[rate][policy] = str(case.directory)
        workload_hashes[rate] = replay.workload_hash
    write_json(root / "inputs/protected_files.json", protected)
    manifest = {
        "experiment": EXPERIMENT, "implementation": "paper_reconstruction", "rates": rates,
        "new_runs_only": POLICY, "readonly_baselines": sources, "workload_sha256": workload_hashes,
        "profile_sha256": sha256_file(profile_path), "source_profile": str(profile_path),
        "paper": {"url": "https://arxiv.org/abs/2604.08123v1", "sha256": sha256_file(args.paper_path),
                  "source_path": str(args.paper_path.resolve()), "algorithm": "Figure 7 and Algorithm 1, Sections 5.1-5.2"},
        "source_sha256": {name: sha256_file(EXAMPLES / name) for name in NEW_FILES},
        "python": sys.version, "configuration": {
            "num_nodes": 2, "gpus_per_node": 8, "model_id": "z-image", "num_requests": 128,
            "resolutions": {"720p": 32, "2k": 96}, "steps": 50, "batch_size": 1,
            "te_mode": "common_fifo_lane", "allowed_widths": WIDTHS, "k_max": caps,
            "sort_key": ["original_request_arrival", "dag_depth", "trace_order"],
            "executor_tie_break": "ascending_physical_rank_id", "admission_rejection": False,
            "extra_data_fetch_s": 0, "extra_model_load_s": 0, "extra_migration_s": 0,
            "slo_reference": "TE + 50 * DiT[8] + VAE[8]", "slo_scales": SLO_SCALES,
        }, "limitations": LIMITATIONS,
    }
    write_json(root / "inputs/manifest.json", manifest)
    return manifest


def run_case(root, rate):
    manifest = read_manifest(root)
    if rate not in manifest["rates"]:
        raise ValueError("Rate is not in this experiment manifest")
    replay = replay_from_inputs(root, rate)
    out = root / "runs" / rate_dir(rate) / POLICY
    out.mkdir(parents=True, exist_ok=False)
    config = SimulationConfig(
        profile_path=str(root / "inputs/profile.json"), policy="naive_greedy",
        ratios=(0.25, 0.75), rate=rate, out_dir=str(out),
    )
    simulator = LegoDiffusionMockSimulator(config, replay)
    state = {"status": "running", "rate": rate, "experiment": EXPERIMENT,
             "config": asdict(simulator.config), "workload_sha256": replay.workload_hash}
    write_json(out / "manifest.json", state)
    started = time.monotonic()
    try:
        result = simulator.run()
        write_outputs(result, out)
        _write_jsonl(out / "legodiffusion_decisions.jsonl", result["decisions"])
        validation = audit_result(result, replay, simulator.profile)
        write_json(out / "validation.json", validation)
        state.update(status="completed", completed_count=validation["completed_count"],
                     queue_free_count=validation["queue_free_count"], inflight_rank_changes=0)
        print(json.dumps(result["summary"], indent=2), flush=True)
    except BaseException as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        _write_jsonl(out / "partial_op_trace.jsonl", simulator.op_trace_records)
        _write_jsonl(out / "partial_rank_switch.jsonl", simulator.rank_switch_records)
        _write_jsonl(out / "partial_decisions.jsonl", simulator.decisions)
        write_json(out / "failure_state.json", {
            "requests": [asdict(r) for r in simulator.requests], "events": simulator.events,
            "ready": [sorted(r) for r in simulator.ready],
            "running": {rid: asdict(r) for rid, r in simulator.running.items()},
        })
        raise
    finally:
        state["cpu_wall_s"] = time.monotonic() - started
        write_json(out / "manifest.json", state)


def enrich(rows, metrics, rate, policy):
    for row in rows:
        waits = [row[k] for k in ("wait_te", "wait_dit", "pause", "wait_vae")]
        if any(not math.isfinite(v) or v < -EPS for v in waits):
            raise RuntimeError(f"Invalid waiting interval: {rate}/{policy}/{row['request_id']}")
        row["positive_wait_s"] = sum(max(0, v) for v in waits)
        row["numerical_wait_residual_s"] = sum(min(0, v) for v in waits)
        row["queue_free"] = row["positive_wait_s"] <= EPS
        if row["inflight_rank_changes"] or not math.isclose(row["ownership"], row["gpu_seconds"], rel_tol=0, abs_tol=EPS):
            raise RuntimeError(f"Invalid execution/ownership evidence: {rate}/{policy}")
        if not math.isclose(row["latency"], row["positive_wait_s"] + row["te"] + row["dit"] + row["vae"], rel_tol=0, abs_tol=EPS):
            raise RuntimeError("Positive wait + service does not reconcile")
        for scale in SLO_SCALES:
            row[f"slo{scale}"] = int(row["latency"] <= scale * row["unit_slo"])
    for m in metrics:
        subset = [r for r in rows if m["resolution"] == "all" or r["resolution"] == m["resolution"]]
        m["display_policy"] = LABELS[policy]
        m["queue_free_count"] = sum(r["queue_free"] for r in subset)
        m["queue_free_case"] = m["queue_free_count"] == len(subset)
        m["mean_wait"] = sum(r["positive_wait_s"] for r in subset) / len(subset)
        for scale in SLO_SCALES:
            hits = sum(r[f"slo{scale}"] for r in subset)
            m[f"slo{scale}_count"] = hits
            m[f"slo{scale}"] = hits / len(subset)
        for width in WIDTHS:
            m[f"vae_fraction_k{width}"] = sum(r["vae_k"] == width for r in subset) / len(subset)


def analyze(root):
    from analyze_ddit_tetriserve_comparison import case_analysis, chart, jsonl, write_csv

    manifest = read_manifest(root)
    profile = DDiTProfile.load(root / "inputs/profile.json", "z-image")
    all_metrics, windows, drains, pairs, comparisons, decision_stats = [], [], [], [], [], []
    for rate in manifest["rates"]:
        print(f"Analyzing {rate}", flush=True)
        rows_by_policy, series, metrics_by_policy = {}, {}, {}
        for policy in POLICIES:
            directory = (root / "runs" / rate_dir(rate) / POLICY if policy == POLICY else
                         Path(manifest["readonly_baselines"][rate][policy]))
            output = root / "analysis" / rate_dir(rate) / policy
            rows, curve, metrics, w, drain = case_analysis(directory, profile, rate, policy, output)
            enrich(rows, metrics, rate, policy)
            saved = read_json(directory / "summary.json")
            for key in ("mean", "p50", "p99", "slo5", "slo10"):
                if not math.isclose(metrics[0][key], saved[key], rel_tol=0, abs_tol=EPS):
                    raise RuntimeError(f"Summary/raw-trace mismatch: {rate}/{policy}/{key}")
            write_csv(output / "requests.csv", rows)
            write_csv(output / "metrics.csv", metrics)
            rows_by_policy[policy] = {r["request_id"]: r for r in rows}
            series[LABELS[policy]] = curve
            metrics_by_policy[policy] = {m["resolution"]: m for m in metrics}
            all_metrics.extend(metrics)
            windows.extend(w)
            drains.append(drain)
        for arrival in replay_from_inputs(root, rate).arrivals:
            rid = arrival.request_id
            current = [rows_by_policy[p][rid] for p in POLICIES]
            if len({r["arrival_index"] for r in current}) != 1 or any(
                r["resolution"] != arrival.resolution or r["arrival"] != arrival.time for r in current
            ):
                raise RuntimeError("Paired input mismatch")
            pair = {"rate": rate, "request_id": rid, "resolution": arrival.resolution,
                    "arrival_index": current[0]["arrival_index"], "arrival_s": arrival.time}
            for policy, row in zip(POLICIES, current):
                for key in ("latency", "positive_wait_s", "wait_te", "wait_dit", "pause", "wait_vae",
                            "te", "dit", "vae", "gpu_seconds", "ownership", "billed_dit", "billed_vae",
                            "queue_free", "scale_ups", "scale_downs", "completion_index", "underopt_execution",
                            *(f"slo{s}" for s in SLO_SCALES), *(f"steps_k{k}" for k in WIDTHS)):
                    pair[f"{policy}_{key}"] = row[key]
            pairs.append(pair)
        for res in ("all", "720p", "2k"):
            lego = metrics_by_policy[POLICY][res]
            for reference in ("hungry_first", "gf_dit"):
                other = metrics_by_policy[reference][res]
                diff = {"rate": rate, "resolution": res, "reference": reference, "count": lego["count"]}
                for key in ("mean", "p50", "p99", "mean_dit", "mean_vae", "mean_gpu_seconds", "mean_wait"):
                    diff[f"lego_{key}"] = lego[key]
                    diff[f"reference_{key}"] = other[key]
                    diff[f"lego_{key}_reduction_pct"] = 100 * (other[key] - lego[key]) / other[key] if other[key] > EPS else None
                for scale in SLO_SCALES:
                    key = f"slo{scale}"
                    diff[f"lego_{key}"] = lego[key]
                    diff[f"reference_{key}"] = other[key]
                    diff[f"lego_{key}_gain_pp"] = 100 * (lego[key] - other[key])
                    eligible = [p for p in pairs if p["rate"] == rate and (res == "all" or p["resolution"] == res)]
                    diff[f"{key}_lego_only_count"] = sum(p[f"{POLICY}_{key}"] and not p[f"{reference}_{key}"] for p in eligible)
                    diff[f"{key}_reference_only_count"] = sum(p[f"{reference}_{key}"] and not p[f"{POLICY}_{key}"] for p in eligible)
                comparisons.append(diff)
        last = max(r["arrival"] for r in rows_by_policy[POLICY].values())
        for key in ("queue", "completed", "ownership"):
            chart(root / "analysis" / f"{rate_dir(rate)}_{key}.png", series, last, key,
                  f"Common backend: {rate} req/s, {key}")
        decisions = jsonl(root / "runs" / rate_dir(rate) / POLICY / "legodiffusion_decisions.jsonl")
        for stage in ("dit", "vae"):
            dispatches = [d for d in decisions if d["event"] == "dispatch" and d["stage"] == stage]
            for res in ("720p", "2k"):
                chosen = [d for d in dispatches if d["resolution"] == res]
                decision_stats.append({
                    "rate": rate, "stage": stage, "resolution": res, "dispatches": len(chosen),
                    "k_max": parallelism_caps(profile)[stage][res],
                    "multi_candidate_dispatches": sum(len(d["candidates"]) > 1 for d in chosen),
                    "mean_ready_candidates": sum(len(d["candidates"]) for d in chosen) / len(chosen),
                    "below_cap_dispatches": sum(d["k"] < d["k_max"] for d in chosen),
                    "dispatches_after_last_arrival": sum(d["time"] >= last for d in chosen),
                    **{f"dispatches_k{k}": sum(d["k"] == k for d in chosen) for k in WIDTHS},
                })
    for name, rows in (("metrics", all_metrics), ("paired_requests", pairs), ("comparisons", comparisons),
                       ("windows", windows), ("draining", drains), ("decision_summary", decision_stats)):
        write_csv(root / "analysis" / f"{name}.csv", rows)
    for metric in ("mean", "p50", "p99", "mean_dit", "mean_wait", "mean_gpu_seconds", "queue_free_count",
                   *(f"slo{s}" for s in SLO_SCALES)):
        wide = []
        for rate in manifest["rates"]:
            selected = {m["policy"]: m for m in all_metrics if m["rate"] == rate and m["resolution"] == "all"}
            wide.append({"rate": rate, **{LABELS[p]: selected[p][metric] for p in POLICIES}})
        write_csv(root / f"summary_{metric}.csv", wide)
    write_report(root, manifest, all_metrics, windows, drains)


def write_report(root, manifest, metrics, windows, drains):
    def metric(rate, policy, res="all"):
        return next(m for m in metrics if (m["rate"], m["policy"], m["resolution"]) == (rate, policy, res))

    lines = [
        "# LegoDiffusion-inspired scheduling: common-backend comparison", "",
        "Only the Lego-inspired policy was run. Corrected FlexDiT and GF-DiT data were read, not rerun.",
        "All time columns are seconds; GPU cost is GPU-seconds/request; SLO columns in these tables are percentages.",
        "CSV SLO fractions use 0..1. Positive gains in comparisons.csv favor Lego-inspired, not FlexDiT.", "",
        "## Scope and interpretation", "",
        *[f"- {item}" for item in LIMITATIONS], "",
        "Paper reference: https://arxiv.org/abs/2604.08123v1 (Figure 7, Algorithm 1).",
        "The maximum-width mapping is DiT 4/8 and VAE 4/1 for 720p/2k. TE is not part of the ready-node queue.",
        "A native LegoDiffusion comparison would additionally require author code and batching/loading/communication/admission profiles.", "",
        "## Overall results", "",
        "| Rate | Policy | Mean E2E | p50 | p99 | DiT service | Wait | GPU-s | SLO5 % | SLO10 % | No-wait requests |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rate in manifest["rates"]:
        for policy in POLICIES:
            m = metric(rate, policy)
            lines.append(f'| {rate} | {LABELS[policy]} | {m["mean"]:.3f} | {m["p50"]:.3f} | {m["p99"]:.3f} | {m["mean_dit"]:.3f} | {m["mean_wait"]:.3f} | {m["mean_gpu_seconds"]:.3f} | {100*m["slo5"]:.4f} | {100*m["slo10"]:.4f} | {m["queue_free_count"]}/128 |')
    lines += ["", "## SLO thresholds", "", "Each denominator is 128; SLO = VAE finish - original arrival <= scale * (TE + 50*DiT[8] + VAE[8]).",
              "", "| Rate | Policy | SLO1 % | SLO2 % | SLO3 % | SLO4 % | SLO5 % | SLO10 % |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for rate in manifest["rates"]:
        for policy in POLICIES:
            m = metric(rate, policy)
            lines.append("| " + " | ".join([rate, LABELS[policy]] + [f'{100*m[f"slo{s}"]:.4f}' for s in SLO_SCALES]) + " |")
    lines += ["", "## Low-load behavior", "",
              "| Rate | Resolution | Policy | E2E | DiT | VAE | GPU-s | No-wait | Scale-ups/request |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for rate in manifest["rates"]:
        if rate not in RATES[:3]:
            continue
        for res in ("720p", "2k"):
            for policy in POLICIES:
                m = metric(rate, policy, res)
                lines.append(f'| {rate} | {res} | {LABELS[policy]} | {m["mean"]:.6f} | {m["mean_dit"]:.6f} | {m["mean_vae"]:.6f} | {m["mean_gpu_seconds"]:.6f} | {m["queue_free_count"]}/{m["count"]} | {m["mean_scale_ups"]:.3f} |')
    low = [rate for rate in manifest["rates"] if rate in RATES[:3]]
    for rate in low:
        m = metric(rate, POLICY)
        lines.append(f'\nAt {rate}, {m["queue_free_count"]}/128 Lego-inspired requests have total positive waiting <= 1e-6 s; observed mean E2E is {m["mean"]:.6f}s.')
    lines += ["", "With no waiting and identical DiT widths, a 720p latency difference may come solely from VAE width. "
              "The faster four-GPU VAE can consume more GPU-seconds than a one-GPU VAE. Check both tables before attributing a difference to DiT scheduling.", "",
              "## Congestion and draining", "",
              "Original-arrival FCFS preserves older requests' priority at each step; burst ties are instead resolved by shallower DAG depth, then trace order. "
              "Every step releases its allocation, so this is not fixed-width whole-request FCFS and has no reservation for future expansion.",
              "FlexDiT keeps active allocations and prioritizes boundary-ready under-provisioned running requests; GF-DiT uses EDF best-fit then surplus expansion. "
              "The observed latency/resource tradeoffs must be attributed to these rules together with the common TE admission filter and VAE allocation.", "",
              "| Rate | Policy | Arrival-window queue nonempty % | Avg arrival-window queue | Backlog at last arrival | Drain time |",
              "|---|---|---:|---:|---:|---:|"]
    for rate in manifest["rates"]:
        for policy in POLICIES:
            w = next(w for w in windows if (w["rate"], w["policy"], w["window"]) == (rate, policy, "arrival"))
            d = next(d for d in drains if (d["rate"], d["policy"]) == (rate, policy))
            fraction, avg = w.get("nonempty_fraction_queue"), w.get("avg_queue")
            fraction = "N/A (burst)" if fraction is None else f"{100*fraction:.2f}"
            avg = "N/A" if avg is None else f"{avg:.3f}"
            lines.append(f'| {rate} | {LABELS[policy]} | {fraction} | {avg} | {d["backlog_at_last_arrival"]} | {d["drain_s"]:.3f} |')
    lines += ["", "All three policies continue their own scheduling after arrivals stop until every VAE completes, without dropping overdue requests or switching to a shared FIFO drain policy.",
              "Burst is a finite batch-draining workload, not an infinite-QPS or steady-state throughput measurement.", "",
              "## Rate-specific comparison with corrected FlexDiT", ""]
    for rate in manifest["rates"]:
        l, h = metric(rate, POLICY), metric(rate, "hungry_first")
        lines.append(f'- {rate}: FlexDiT minus Lego-inspired mean E2E = {h["mean"]-l["mean"]:+.3f}s, '
                     f'DiT service = {h["mean_dit"]-l["mean_dit"]:+.3f}s, waiting = {h["mean_wait"]-l["mean_wait"]:+.3f}s, '
                     f'VAE service = {h["mean_vae"]-l["mean_vae"]:+.3f}s, GPU-s/request = {h["mean_gpu_seconds"]-l["mean_gpu_seconds"]:+.3f}; '
                     f'SLO5 attainment difference = {100*(h["slo5"]-l["slo5"]):+.4f} pp.')
    lines += ["", "No significance claim is supported by one fixed seed and 128 requests per case. "
              "Lower service time alone is not an E2E/SLO/resource-efficiency victory. "
              "These restricted results cannot establish superiority over the complete LegoDiffusion system.", "",
              "## Evidence", "", "- metrics.csv: aggregate and per-resolution metrics.",
              "- paired_requests.csv: same-ID comparisons, waiting/service, SLO1/2/3/4/5/10 and per-width steps.",
              "- comparisons.csv: reductions and absolute SLO-point gains against each baseline.",
              "- decision_summary.csv and per-case legodiffusion_decisions.jsonl: policy decisions.",
              "- windows.csv, draining.csv and per-case queue_timeseries.csv: arrival and drain evidence.",
              "- Per-case validation.json and top-level integrity.json: execution and input/source preservation checks."]
    (root / "analysis/report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def child(root, stage, rate=None):
    label = stage + ("_" + rate_dir(rate) if rate else "")
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--out-dir", str(root), "--stage", stage]
    if rate:
        command += ["--rate", rate]
    with (root / "tmp" / f"{label}.log").open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=root / "tmp", env=child_env(root), stdout=stream,
                                stderr=subprocess.STDOUT, timeout=600 if stage == "case" else 300)
    if result.returncode:
        raise RuntimeError(f"{label} failed; see tmp/{label}.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-path", type=Path, default=EXAMPLES / "ddit_profile_a100_data.json")
    parser.add_argument("--gf-dit-root", type=Path, default=DEFAULT_GF)
    parser.add_argument("--flexdit-root", type=Path, default=DEFAULT_FLEX)
    parser.add_argument("--paper-path", type=Path, default=DEFAULT_PAPER)
    parser.add_argument("--rates", default=",".join(RATES))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--stage", choices=("case", "analysis"), help=argparse.SUPPRESS)
    parser.add_argument("--rate", choices=RATES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.stage:
        if args.out_dir is None:
            parser.error("Internal stages require --out-dir")
        read_manifest(args.out_dir)
        if args.stage == "case":
            if args.rate is None:
                parser.error("Case stage requires --rate")
            run_case(args.out_dir, args.rate)
        else:
            analyze(args.out_dir)
        return
    requested = [r.strip() for r in args.rates.split(",")]
    if len(set(requested)) != len(requested) or not requested or set(requested) - set(RATES):
        parser.error("--rates must be a nonempty unique subset of the agreed eight rates")
    rates = [r for r in RATES if r in requested]
    root = (args.out_dir or DESKTOP / time.strftime("legodiffusion_comparison_%Y%m%d_%H%M%S")).resolve()
    if DESKTOP.resolve() not in root.parents:
        raise ValueError("Output must be a new directory on Desktop")
    for protected_root in (REPO.resolve(), args.gf_dit_root.resolve(), args.flexdit_root.resolve()):
        if root == protected_root or root in protected_root.parents or protected_root in root.parents:
            raise ValueError("Output overlaps protected code or baseline data")
    root.mkdir(parents=True, exist_ok=False)
    for name in ("inputs", "runs", "analysis", "tmp"):
        (root / name).mkdir()
    os.environ.update(child_env(root))
    before = inventory(REPO)
    write_json(root / "inputs/workspace_before.json", before)
    protected = {}
    state = {"status": "preparing", "experiment": EXPERIMENT, "rates": rates, "completed_cases": [],
             "only_new_policy_run": POLICY, "tests_run": False, "synthetic_experiments_run": False}
    print(f"Output: {root}", flush=True)
    write_json(root / "status.json", state)
    try:
        prepare(root, args, rates, protected)
        (root / "usage.md").write_text(
            "# LegoDiffusion-inspired comparison\n\nRun from the repository with the bundled CPU Python (or Python 3.10+ and Pillow):\n\n"
            "```powershell\npython -B examples/multimodal_gen/run_ddit_legodiffusion_comparison.py `\n"
            "  --rates 0.02,0.04,0.06,0.2,0.6,1.0,2.0,burst `\n"
            '  --out-dir "C:\\Users\\woshi\\Desktop\\legodiffusion_comparison_new"\n```\n\n'
            "Optional --profile-path, --gf-dit-root, --flexdit-root and --paper-path override read-only inputs. "
            "Existing output directories are refused. Both baselines must match the replay/profile; FlexDiT must use the corrected step-boundary implementation.\n\n"
            "Outputs: inputs/ (provenance), runs/ (eight new cases), analysis/ (tables, plots, report), tmp/ (bounded subprocess logs). "
            "Top-level summary CSVs have rates as rows and policies as columns. Seconds and GPU-seconds are not milliseconds; SLO fractions use 0..1.\n\n"
            "No tests or synthetic experiments are run. Each formal case is validated before the next starts. "
            "No GPU server, model download or original baseline rerun is needed.\n", encoding="utf-8")
        state["status"] = "running"
        write_json(root / "status.json", state)
        for rate in rates:
            print(f"Running Lego-inspired {rate}", flush=True)
            child(root, "case", rate)
            state["completed_cases"].append(rate)
            write_json(root / "status.json", state)
            print(f"Completed Lego-inspired {rate}", flush=True)
        state["status"] = "analyzing"
        write_json(root / "status.json", state)
        child(root, "analysis")
        state["status"] = "completed"
    except BaseException as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        changed = [name for name, digest in protected.items() if not Path(name).is_file() or sha256_file(Path(name)) != digest]
        after = inventory(REPO)
        added, removed = sorted(set(after) - set(before)), sorted(set(before) - set(after))
        integrity = {"changed_protected_files": changed, "new_workspace_files": added,
                     "removed_workspace_files": removed, "protected_file_count": len(protected)}
        if changed or added or removed:
            state.update(status="failed", integrity_error=integrity)
        write_json(root / "integrity.json", integrity)
        write_json(root / "status.json", state)
    print(json.dumps(state, indent=2), flush=True)
    if state["status"] != "completed":
        raise RuntimeError("Experiment integrity failed")


if __name__ == "__main__":
    main()
