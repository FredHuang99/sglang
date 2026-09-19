"""Replay fixed Hungry against read-only GF-DiT results; artifacts stay on Desktop."""

from __future__ import annotations

import argparse
from collections import Counter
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

from ddit_mock_simulator import DDiTProfile, _write_jsonl, write_outputs
from run_ddit_tetriserve_low_load import audit_result, file_inventory, make_simulator
from tetriserve_mock.replay import Arrival, ReplayCase, load_case, rate_dir, sha256_file

REPO = Path(__file__).resolve().parents[2]
DESKTOP = Path.home() / "Desktop"
DEFAULT_GF = DESKTOP / "gf_dit_comparison_20260915_103844"
RATES = ("0.02", "0.04", "0.06", "0.2", "0.6", "1.0", "2.0", "burst")
EPS = 1e-6


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def replay_from_inputs(root, rate):
    raw = read_json(root / "inputs" / f"{rate_dir(rate)}.json")
    return ReplayCase(Path(raw["source_directory"]), rate,
                      tuple(Arrival(**a) for a in raw["arrivals"]), {}, [], raw["source_hashes"], {})


def run_case(root, rate):
    replay = replay_from_inputs(root, rate)
    out = root / "runs" / rate_dir(rate) / "hungry_first"
    out.mkdir(parents=True, exist_ok=False)
    simulator = make_simulator(replay, root / "inputs/profile.json", "hungry_first", out)
    manifest = {"status": "running", "rate": rate, "config": asdict(simulator.config),
                "workload_sha256": replay.workload_hash, "dit_resize_semantics": "step_boundary"}
    write_json(out / "manifest.json", manifest)
    started = time.monotonic()
    try:
        result = simulator.run()
        write_outputs(result, out)
        audit = audit_result(result, replay, simulator.profile, "hungry_first")
        if result["summary"].get("dit_resize_semantics") != "step_boundary":
            raise RuntimeError("Expected the corrected step-boundary simulator")
        write_json(out / "validation.json", audit)
        manifest.update(status="completed", completed_count=audit["completed_count"],
                        queue_free_count=audit["queue_free_count"], inflight_rank_changes=0)
        print(json.dumps({"rate": rate, **result["summary"]}), flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        _write_jsonl(out / "partial_op_trace.jsonl", simulator.op_trace_records)
        _write_jsonl(out / "partial_rank_switch.jsonl", simulator.rank_switch_records)
        write_json(out / "failure_state.json", {
            "requests": [asdict(r) for r in simulator.requests], "events": simulator.events,
            "executing": {rid: asdict(step) for rid, step in simulator.dit_step_pending.items()},
        })
        raise
    finally:
        manifest["cpu_wall_s"] = time.monotonic() - started
        write_json(out / "manifest.json", manifest)


def analyze(root):
    from analyze_ddit_tetriserve_comparison import case_analysis, chart, write_csv

    manifest = read_json(root / "inputs/manifest.json")
    gf_root = Path(manifest["gf_root"])
    profile = DDiTProfile.load(root / "inputs/profile.json", "z-image")
    all_metrics, comparisons, pairs, windows, drains, old_new, cohorts = [], [], [], [], [], [], []
    old_manifest = read_json(gf_root / "inputs/manifest.json")
    for rate in RATES:
        rows_by_policy, metrics_by_policy, series = {}, {}, {}
        for policy, parent in (("hungry_first", root), ("gf_dit", gf_root)):
            directory = parent / "runs" / rate_dir(rate) / policy
            rows, s, metrics, w, drain = case_analysis(
                directory, profile, rate, policy, root / "analysis" / rate_dir(rate) / policy)
            if any(r["inflight_rank_changes"] for r in rows):
                raise RuntimeError(f"In-flight resize remains in {rate}/{policy}")
            for row in rows:
                waits = [row[k] for k in ("wait_te", "wait_dit", "pause", "wait_vae")]
                if any(v < -EPS for v in waits):
                    raise RuntimeError("Negative wait cannot offset positive wait")
                row.update(total_positive_wait_s=sum(max(0, v) for v in waits),
                           slo5_budget_s=5 * row["unit_slo"],
                           slo5_margin_s=5 * row["unit_slo"] - row["latency"])
                if not math.isclose(row["gpu_seconds"], row["ownership"], rel_tol=0, abs_tol=EPS):
                    raise RuntimeError("Execution/ownership integrals disagree")
            for m in metrics:
                subset = [r for r in rows if m["resolution"] == "all" or r["resolution"] == m["resolution"]]
                m.update(slo5_count=sum(r["slo5"] for r in subset),
                         slo10_count=sum(r["slo10"] for r in subset),
                         queue_free_count=sum(r["total_positive_wait_s"] <= EPS for r in subset),
                         mean_total_wait_s=sum(r["total_positive_wait_s"] for r in subset) / len(subset))
            saved = read_json(directory / "summary.json")
            for key in ("mean", "p50", "p99", "slo5", "slo10"):
                if not math.isclose(metrics[0][key], saved[key], rel_tol=0, abs_tol=EPS):
                    raise RuntimeError(f"Raw-trace/summary mismatch: {rate}/{policy}/{key}")
            write_csv(root / "analysis" / rate_dir(rate) / policy / "requests.csv", rows)
            write_csv(root / "analysis" / rate_dir(rate) / policy / "metrics.csv", metrics)
            rows_by_policy[policy], metrics_by_policy[policy], series[policy] = rows, metrics, s
            all_metrics.extend(metrics)
            windows.extend(w)
            drains.append(drain)
        hmap = {r["request_id"]: r for r in rows_by_policy["hungry_first"]}
        gmap = {r["request_id"]: r for r in rows_by_policy["gf_dit"]}
        if hmap.keys() != gmap.keys():
            raise RuntimeError("Unmatched requests")
        for rid, h in hmap.items():
            g = gmap[rid]
            if (h["resolution"], h["arrival_index"]) != (g["resolution"], g["arrival_index"]) or not math.isclose(h["arrival"], g["arrival"], abs_tol=EPS, rel_tol=0):
                raise RuntimeError("Paired input mismatch")
            outcome = ("both" if g["slo5"] else "hungry_only") if h["slo5"] else ("gf_only" if g["slo5"] else "neither")
            pair = {"rate": rate, "request_id": rid, "resolution": h["resolution"],
                    "arrival_index": h["arrival_index"], "slo5_outcome": outcome}
            for key in ("arrival", "latency", "slo5", "slo10", "slo5_budget_s", "slo5_margin_s", "wait_te", "wait_dit", "pause", "wait_vae", "dit", "vae", "gpu_seconds", "ownership", "scale_ups", "scale_downs"):
                pair[f"hungry_{key}"], pair[f"gf_{key}"] = h[key], g[key]
            pairs.append(pair)
        for h, g in zip(metrics_by_policy["hungry_first"], metrics_by_policy["gf_dit"]):
            subset = [p for p in pairs if p["rate"] == rate and (h["resolution"] == "all" or p["resolution"] == h["resolution"])]
            counts = Counter(p["slo5_outcome"] for p in subset)
            comparisons.append({
                "rate": rate, "resolution": h["resolution"], "count": h["count"],
                "hungry_slo5_count": h["slo5_count"], "gf_slo5_count": g["slo5_count"],
                "hungry_slo5": h["slo5"], "gf_slo5": g["slo5"],
                "hungry_slo5_gain_pp": 100 * (h["slo5"] - g["slo5"]),
                **{name: counts[name] for name in ("both", "hungry_only", "gf_only", "neither")},
                **{f"hungry_{key}_reduction_pct": 100 * (g[key] - h[key]) / g[key] for key in ("mean", "p50", "p99", "mean_gpu_seconds")},
            })
            for outcome in ("both", "hungry_only", "gf_only", "neither"):
                selected = [p for p in subset if p["slo5_outcome"] == outcome]
                if selected:
                    cohorts.append({"rate": rate, "resolution": h["resolution"], "outcome": outcome, "count": len(selected),
                                    "mean_arrival_index": sum(p["arrival_index"] for p in selected) / len(selected),
                                    **{f"mean_{policy}_{key}": sum(p[f"{policy}_{key}"] for p in selected) / len(selected)
                                       for policy in ("hungry", "gf") for key in ("latency", "dit", "gpu_seconds", "wait_te", "wait_dit", "pause", "wait_vae", "slo5_margin_s")}})
        old = read_json(Path(old_manifest["sources"][rate]["hungry_first"]) / "summary.json")
        new = metrics_by_policy["hungry_first"][0]
        old_new.append({"rate": rate, "old_slo5_count": round(old["slo5"] * 128),
                        "fixed_slo5_count": new["slo5_count"], "old_slo5": old["slo5"], "fixed_slo5": new["slo5"],
                        "fix_slo5_gain_pp": 100 * (new["slo5"] - old["slo5"]),
                        **{f"{version}_{key}": source[key] for version, source in (("old", old), ("fixed", new)) for key in ("mean", "p50", "p99")}})
        last = max(r["arrival"] for r in hmap.values())
        for key in ("queue", "completed"):
            chart(root / "analysis" / f"{rate_dir(rate)}_{key}.png", series, last, key, f"Fixed Hungry vs GF-DiT: {rate}, {key}")
    for name, rows in (("metrics", all_metrics), ("slo5_comparison", comparisons), ("paired_requests", pairs),
                       ("slo5_cohorts", cohorts), ("windows", windows), ("draining", drains), ("hungry_old_vs_fixed", old_new)):
        write_csv(root / "analysis" / f"{name}.csv", rows)
    write_csv(root / "summary_slo5.csv", [r for r in comparisons if r["resolution"] == "all"])
    lines = ["# Fixed Hungry versus GF-DiT: SLO5", "",
             "Only Hungry was rerun (eight cases). GF-DiT and old Hungry results are read-only.",
             "SLO5 uses VAE completion minus original arrival <= 5 * (TE + 50 * DiT[8] + VAE[8]).",
             "Positive percentage-point differences favor corrected Hungry; denominators are 128 overall, 32 for 720p, 96 for 2k.", "",
             "| Rate | Resolution | Hungry passed | GF passed | Hungry SLO5 (%) | GF SLO5 (%) | Difference (pp) | H only / GF only |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in comparisons:
        lines.append(f'| {c["rate"]} | {c["resolution"]} | {c["hungry_slo5_count"]}/{c["count"]} | {c["gf_slo5_count"]}/{c["count"]} | {100*c["hungry_slo5"]:.4f} | {100*c["gf_slo5"]:.4f} | {c["hungry_slo5_gain_pp"]:+.4f} | {c["hungry_only"]} / {c["gf_only"]} |')
    lines += ["", "## Validity and interpretation", "",
              "Each new case passes arrival replay, 50-step completion, node-local ownership/execution, no in-flight resizing, and time/integral reconciliation checks.",
              "Both policies continue their own scheduling after arrivals stop, without dropping overdue requests, until all VAEs finish.",
              "Use per-request SLO5 margins and paired outcomes to distinguish a threshold crossing from an overall latency benefit.",
              "Only cases with all requests' positive waiting <= 1e-6 seconds are queue-free. Burst is finite batch draining, not steady-state throughput.",
              "The simulation excludes additional communication/migration, interference and scheduler CPU costs. One fixed 128-request trace per load supplies no statistical confidence interval.",
              "Historical Hungry metrics are included only to show the repair's effect; they are not the corrected comparison baseline."]
    (root / "analysis/report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def child_env(root):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    for key in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME"):
        env[key] = str(root / "tmp")
    return env


def child(root, stage, rate=None):
    label = stage + ("_" + rate_dir(rate) if rate else "")
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--out-dir", str(root), "--stage", stage]
    if rate is not None:
        command += ["--rate", rate]
    with (root / "tmp" / f"{label}.log").open("x", encoding="utf-8") as stream:
        result = subprocess.run(command, cwd=root / "tmp", env=child_env(root), stdout=stream,
                                stderr=subprocess.STDOUT, timeout=600 if stage == "case" else 300)
    if result.returncode:
        raise RuntimeError(f"{label} failed: see tmp/{label}.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gf-root", type=Path, default=DEFAULT_GF)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--stage", choices=("case", "analysis"))
    parser.add_argument("--rate", choices=RATES)
    args = parser.parse_args()
    if args.stage:
        if args.stage == "case":
            run_case(args.out_dir, args.rate)
        else:
            analyze(args.out_dir)
        return
    root = (args.out_dir or DESKTOP / time.strftime("hungry_fixed_vs_gf_%Y%m%d_%H%M%S")).resolve()
    gf = args.gf_root.resolve()
    if DESKTOP.resolve() not in root.parents:
        raise ValueError("Output must be a new Desktop directory")
    for protected in (REPO, gf):
        if root == protected or root in protected.parents or protected in root.parents:
            raise ValueError("Output overlaps protected data/code")
    root.mkdir(parents=True, exist_ok=False)
    for name in ("inputs", "runs", "analysis", "tmp"):
        (root / name).mkdir()
    os.environ.update(child_env(root))
    state = {"status": "preparing", "rates": RATES, "completed_cases": [], "only_hungry_rerun": True}
    print(f"Output: {root}", flush=True)
    write_json(root / "status.json", state)
    before = file_inventory(REPO)
    protected_files = {}
    try:
        original_manifest = read_json(gf / "inputs/manifest.json")
        current_profile = Path(__file__).with_name("ddit_profile_a100_data.json")
        if sha256_file(current_profile) != original_manifest["profile_sha256"]:
            raise ValueError("Profile differs from GF-DiT experiment")
        protected_files[str(current_profile)] = sha256_file(current_profile)
        for relative in file_inventory(gf):
            path = gf / relative
            protected_files[str(path)] = sha256_file(path)
        for path in Path(__file__).parent.rglob("*.py"):
            protected_files[str(path)] = sha256_file(path)
        shutil.copyfile(current_profile, root / "inputs/profile.json")
        shutil.copyfile(Path(__file__).with_name("ddit_mock_simulator.py"), root / "inputs/ddit_mock_simulator.py")
        shutil.copyfile(__file__, root / "inputs/run_ddit_hungry_fixed_comparison.py")
        profile = DDiTProfile.load(current_profile, "z-image")
        if profile.dit_step_num != 50:
            raise ValueError("Expected 50 steps")
        for rate in RATES:
            source = gf / "inputs" / f"{rate_dir(rate)}.json"
            shutil.copyfile(source, root / "inputs" / source.name)
            replay = replay_from_inputs(root, rate)
            baseline = load_case(gf / "runs", rate, profile, "gf_dit")
            if replay.arrivals != baseline.arrivals or replay.workload_hash != read_json(source)["workload_sha256"]:
                raise ValueError("GF input/trace mismatch")
            old_path = Path(original_manifest["sources"][rate]["hungry_first"]) / "summary.json"
            protected_files[str(old_path)] = sha256_file(old_path)
        write_json(root / "inputs/protected_files.json", protected_files)
        write_json(root / "inputs/workspace_before.json", before)
        write_json(root / "inputs/manifest.json", {"rates": RATES, "gf_root": str(gf),
                   "only_hungry_rerun": True, "dit_resize_semantics": "step_boundary",
                   "configuration": {"num_nodes": 2, "gpus_per_node": 8, "model_id": "z-image",
                                     "requests": 128, "steps": 50, "resolutions": {"720p": 32, "2k": 96},
                                     "te_mode": "lane", "vae_mode": "profile_opt_k", "policy": "hungry_first"},
                   "profile_sha256": sha256_file(current_profile),
                   "note": "GF configuration describes the comparison; Hungry uses its original profile-opt VAE and starvation policy."})
        state["status"] = "running"
        for rate in RATES:
            print(f"Running corrected Hungry {rate}", flush=True)
            child(root, "case", rate)
            state["completed_cases"].append(rate)
            write_json(root / "status.json", state)
            print(f"Completed corrected Hungry {rate}", flush=True)
        state["status"] = "analyzing"
        write_json(root / "status.json", state)
        child(root, "analysis")
        state["status"] = "completed"
    except BaseException as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        changed = [name for name, digest in protected_files.items() if not Path(name).is_file() or sha256_file(Path(name)) != digest]
        added = sorted(set(file_inventory(REPO)) - set(before))
        integrity = {"changed_protected_files": changed, "new_workspace_files": added}
        if changed or added:
            state.update(status="failed", integrity_error=integrity)
        write_json(root / "integrity.json", integrity)
        write_json(root / "status.json", state)
    print(json.dumps(state, indent=2), flush=True)
    if state["status"] != "completed":
        raise RuntimeError("Run integrity failed")


if __name__ == "__main__":
    main()
