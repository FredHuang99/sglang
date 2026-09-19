"""Run only the eight agreed GF-DiT cases; all generated files stay on Desktop."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import urllib.request

from ddit_mock_simulator import DDiTProfile, SimulationConfig, _write_jsonl, write_outputs
from gf_dit_mock.audit import audit_result, EPS
from gf_dit_mock.policy import POLICY, validate_profile
from gf_dit_mock.simulator import GFDiTMockSimulator
from gf_dit_mock.upstream import METHOD_FINGERPRINTS, UPSTREAM_COMMIT
from tetriserve_mock.replay import (
    Arrival, BASELINE_POLICIES, DEFAULT_RATES, ReplayCase, load_case, rate_dir,
    sha256_file,
)

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = Path(__file__).resolve().parent
DESKTOP = Path.home() / "Desktop"
LOW_RATES = ("0.02", "0.04", "0.06")
RATES = LOW_RATES + DEFAULT_RATES
PROFILE = EXAMPLES / "ddit_profile_a100_data.json"
BASELINE = Path.home() / "Downloads/atc26_ddit/zimage_a100_2nodes_128reqs_720p_2k_25_to_75"
LOW_ROOT = DESKTOP / "tetriserve_low_load_20260915_093351"
TETRI_ROOT = DESKTOP / "tetriserve_validation_20260914_193005/runs/comparison"
LIMITATIONS = [
    "GF-DiT EDF-BF policy on a common simulation backend, not native GPU serving.",
    "Only GF-DiT rerun; all existing comparison results remain read-only.",
    "FIFO node-local independent TE lanes replace GF-DiT's native shared-rank TE stage.",
    "Only DiT steps and single-rank VAE enter node-local EDF-BF; unprofiled prepare/finalize stages are omitted.",
    "No added migration, extra communication, interference, group-free runtime or scheduler CPU cost.",
    "Absolute deadline is arrival + 10B, never reset after TE; B uses the common eight-GPU reference.",
    "Legacy loaded Hungry/scale-up traces retain their known in-flight allocation limitation.",
    "Fixed arrivals, one finite trace per case; burst is batch draining, not steady-state throughput.",
    "No unit tests, test harness or extra synthetic runs were requested or executed.",
]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def inventory(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")
                  if p.is_file() and ".git" not in p.relative_to(root).parts)


def environment(root):
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    for key in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME", "HF_HOME", "RUFF_CACHE_DIR"):
        directory = root / "tmp" / key.lower()
        directory.mkdir(exist_ok=True)
        env[key] = str(directory)
    return env


def reserve_root(path, protected):
    output = path.resolve()
    if DESKTOP.resolve() not in output.parents:
        raise ValueError("All output must be in a new Desktop directory")
    for p in (*protected, REPO):
        p = p.resolve()
        if output == p or p in output.parents or output in p.parents:
            raise ValueError(f"Output overlaps protected tree: {p}")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("inputs", "runs", "analysis", "tmp"):
        (output / name).mkdir()
    return output


def method_hashes(source):
    return {n.name: hashlib.sha256(ast.dump(n, include_attributes=False).encode()).hexdigest()
            for cls in ast.parse(source).body if isinstance(cls, ast.ClassDef)
            for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHOD_FINGERPRINTS}


def assert_inputs_equal(left, right):
    if len(left.arrivals) != len(right.arrivals):
        raise ValueError("Different input populations")
    for a, b in zip(left.arrivals, right.arrivals):
        if a.request_id != b.request_id or a.resolution != b.resolution or not math.isclose(a.time, b.time, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f"Comparison workload mismatch: {a}, {b}")


def prepare(root, args, rates):
    for name in ("PIL", "networkx"):
        if importlib.util.find_spec(name) is None:
            raise RuntimeError(f"Missing CPU dependency: {name}; no serving environment will be installed")
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=REPO, capture_output=True,
                            text=True, timeout=15, check=True).stdout.strip()
    if branch != "flexdit_related":
        raise RuntimeError(f"Unexpected branch {branch!r}; refusing automatic checkout")
    profile = DDiTProfile.load(args.profile_path, "z-image")
    validate_profile(profile)
    (root / "inputs/profile.json").write_bytes(args.profile_path.read_bytes())
    write_json(root / "inputs/workspace_before.json", inventory(REPO))
    protected = {str(EXAMPLES / name): sha256_file(EXAMPLES / name) for name in (
        "ddit_mock_simulator.py", "analyze_ddit_tetriserve_comparison.py", "run_ddit_mock_sweep.py",
        "run_ddit_tetriserve_low_load.py", "run_ddit_tetriserve_comparison.py", "ddit_profile_a100_data.json",
    )}
    for p in (EXAMPLES / "tetriserve_mock").rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            protected[str(p)] = sha256_file(p)
    protected[str(args.profile_path)] = sha256_file(args.profile_path)
    provenance = {}
    upstream = {}
    for file in ("edf_best_fit.py", "edf_greedy.py"):
        url = f"https://raw.githubusercontent.com/SJTU-Liquid/GF-DiT/{UPSTREAM_COMMIT}/vllm_omni/diffusion/runtime_v2/policies/{file}"
        with urllib.request.urlopen(url, timeout=30) as response:
            raw = response.read()
        (root / "inputs" / file).write_bytes(raw)
        hashes = method_hashes(raw.decode("utf-8"))
        # The parent also defines a largest-fit dispatcher; it must not
        # overwrite the EDF-BF dispatcher selected from the derived class.
        selected = ({"_request_sort_key", "_pick_ranks_for_request"} if file == "edf_greedy.py"
                    else {"_take_dispatchable_tasks", "_best_fit_sp", "_estimate_finish_ms"})
        hashes = {name: digest for name, digest in hashes.items() if name in selected}
        upstream.update(hashes)
        provenance[file] = {"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "methods": hashes}
    if upstream != METHOD_FINGERPRINTS or method_hashes((EXAMPLES / "gf_dit_mock/upstream.py").read_text(encoding="utf-8")) != METHOD_FINGERPRINTS:
        raise RuntimeError("Author method fingerprint mismatch; refusing changed policy")
    write_json(root / "inputs/upstream_provenance.json", provenance)
    source = load_case(args.baseline_root, "0.2", profile)
    sources = {}
    for rate in rates:
        original = source if rate in LOW_RATES else load_case(args.baseline_root, rate, profile)
        replay = replace(original, rate=rate,
                         arrivals=tuple(Arrival(a.request_id, a.resolution, i / float(rate))
                                        for i, a in enumerate(original.arrivals)) if rate in LOW_RATES else original.arrivals,
                         summary={}, lifecycle=[], dit_compute={})
        write_json(root / "inputs" / f"{rate_dir(rate)}.json", {
            "rate": rate, "source_directory": str(original.directory), "source_hashes": original.hashes,
            "original_arrivals": [asdict(a) for a in original.arrivals],
            "arrivals": [asdict(a) for a in replay.arrivals], "workload_sha256": replay.workload_hash,
        })
        protected.update({str(original.directory / name): digest for name, digest in original.hashes.items()})
        available = {}
        candidates = ([(p, args.low_load_root / "runs") for p in ("hungry_first", "tetriserve")]
                      if rate in LOW_RATES else
                      [(p, args.baseline_root) for p in BASELINE_POLICIES] + [("tetriserve", args.tetriserve_root)])
        for policy, parent in candidates:
            directory = parent / rate_dir(rate) / policy
            if not directory.exists():
                available[policy] = None
                continue
            old = load_case(parent, rate, profile, policy)
            assert_inputs_equal(replay, old)
            available[policy] = str(directory)
            protected.update({str(directory / name): digest for name, digest in old.hashes.items()})
        sources[rate] = available
    # Snapshot the full original baseline, not only files needed for input replay.
    for relative in inventory(args.baseline_root):
        p = args.baseline_root / relative
        protected[str(p)] = sha256_file(p)
    write_json(root / "inputs/protected_files.json", protected)
    code = list((EXAMPLES / "gf_dit_mock").glob("*.py")) + [Path(__file__)]
    write_json(root / "inputs/functional_code.json", {str(p): sha256_file(p) for p in code})
    manifest = {
        "rates": rates, "sources": sources, "branch": branch, "policy": POLICY,
        "upstream_commit": UPSTREAM_COMMIT, "profile_sha256": sha256_file(root / "inputs/profile.json"),
        "configuration": {"num_nodes": 2, "gpus_per_node": 8, "model_id": "z-image", "steps": 50,
                          "requests": 128, "resolutions": {"720p": 32, "2k": 96}, "chunk_steps": 1,
                          "te_mode": "common_fifo_lane", "vae_mode": "single_rank_edf", "deadline_multiplier": 10},
        "limitations": LIMITATIONS,
    }
    write_json(root / "inputs/manifest.json", manifest)


def get_replay(root, rate):
    record = read_json(root / "inputs" / f"{rate_dir(rate)}.json")
    return ReplayCase(Path(record["source_directory"]), rate,
                      tuple(Arrival(**a) for a in record["arrivals"]), {}, [], record["source_hashes"], {})


def run_case(root, rate):
    replay = get_replay(root, rate)
    out = root / "runs" / rate_dir(rate) / POLICY
    out.mkdir(parents=True, exist_ok=False)
    config = SimulationConfig(profile_path=str(root / "inputs/profile.json"), policy="naive_greedy",
                              model_id="z-image", num_requests=128, ratios=(0.25, 0.75), rate=rate,
                              te_resource_mode="lane", out_dir=str(out))
    simulator = GFDiTMockSimulator(config, replay)
    manifest = {"status": "running", "rate": rate, "policy": POLICY, "only_gf_dit_rerun": True,
                "upstream_commit": UPSTREAM_COMMIT, "workload_sha256": replay.workload_hash,
                "profile_sha256": sha256_file(root / "inputs/profile.json")}
    write_json(out / "manifest.json", manifest)
    start = time.monotonic()
    try:
        result = simulator.run()
        # Preserve raw evidence before the end-of-case audit.
        write_outputs(result, out)
        _write_jsonl(out / "gf_dit_decisions.jsonl", result["decisions"])
        validation = audit_result(result, replay, simulator.profile)
        write_json(out / "validation.json", validation)
        manifest.update(status="completed", cpu_wall_s=time.monotonic() - start,
                        completed_count=128, queue_free=validation["queue_free_case"])
        write_json(out / "manifest.json", manifest)
        print(json.dumps({k: v for k, v in manifest.items() if k not in ("profile_sha256", "workload_sha256")}))
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), cpu_wall_s=time.monotonic() - start)
        write_json(out / "manifest.json", manifest)
        _write_jsonl(out / "partial_op_trace.jsonl", simulator.op_trace_records)
        _write_jsonl(out / "partial_rank_switch.jsonl", simulator.rank_switch_records)
        _write_jsonl(out / "partial_decisions.jsonl", simulator.decision_records)
        write_json(out / "failure_state.json", {"time": simulator.now,
                   "requests": [asdict(r) for r in simulator.requests], "events": simulator.events,
                   "running": {rid: asdict(r) for rid, r in simulator.running.items()}})
        raise


def run_child(root, stage, rate=None):
    label = stage + ("_" + rate_dir(rate) if rate else "")
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--_stage", stage, "--out-dir", str(root)]
    if rate:
        command += ["--rates", rate]
    limit = 600 if stage == "case" else 300
    with (root / "tmp" / f"{label}.log").open("w", encoding="utf-8") as output:
        try:
            result = subprocess.run(command, cwd=root / "tmp", env=environment(root), stdout=output,
                                    stderr=subprocess.STDOUT, timeout=limit, check=False)
        except subprocess.TimeoutExpired:
            write_json(root / "tmp" / f"{label}_status.json", {"status": "timeout", "wall_limit_s": limit})
            raise RuntimeError(f"{label} exceeded {limit}s; child killed and waited") from None
    write_json(root / "tmp" / f"{label}_status.json", {"exit_code": result.returncode})
    if result.returncode:
        raise RuntimeError(f"{label} failed; see tmp/{label}.log")


def decision_summary(path, rate):
    from analyze_ddit_tetriserve_comparison import jsonl
    counts = Counter()
    for tick in jsonl(path):
        counts["ticks"] += 1
        for item in tick["best_fit"]:
            counts[item["reason"]] += 1
        for item in tick["dispatches"]:
            is_dit = item["kind"] == "dit_step_chunk"
            if is_dit:
                k = item["final_sp"]
                counts[f"steps_k{k}"] += 1
                counts[f"overdue_steps_k{k}"] += int(item["deadline_passed"])
                counts["surplus_promoted_steps"] += int(k > item["initial_sp"])
            else:
                counts["vae_dispatches"] += 1
    return {"rate": rate, **counts}


def analyze(root):
    from analyze_ddit_tetriserve_comparison import case_analysis, chart, write_csv
    profile = DDiTProfile.load(root / "inputs/profile.json", "z-image")
    manifest = read_json(root / "inputs/manifest.json")
    metrics, windows, drains, pairs, comparisons, decisions = [], [], [], [], [], []
    for rate in manifest["rates"]:
        sources = {**manifest["sources"][rate], POLICY: str(root / "runs" / rate_dir(rate) / POLICY)}
        rate_rows, rate_metrics, plots = {}, {}, {}
        for policy, directory in sources.items():
            if directory is None:
                continue
            output = root / "analysis" / rate_dir(rate) / policy
            rows, series, m, w, drain = case_analysis(Path(directory), profile, rate, policy, output)
            for row in rows:
                raw = [row[k] for k in ("wait_te", "wait_dit", "pause", "wait_vae")]
                if any(v < -EPS for v in raw):
                    raise RuntimeError("Negative waiting in input analysis")
                row["positive_wait_s"] = sum(max(0, v) for v in raw)
                row["queue_free"] = row["positive_wait_s"] <= EPS
            for entry in m:
                subset = [r for r in rows if entry["resolution"] == "all" or r["resolution"] == entry["resolution"]]
                entry["queue_free_fraction"] = sum(r["queue_free"] for r in subset) / len(subset)
            write_csv(output / "requests.csv", rows)
            write_csv(output / "metrics.csv", m)
            metrics.extend(m)
            windows.extend(w)
            drains.append(drain)
            rate_rows[policy], rate_metrics[policy] = rows, m
            if policy in ("hungry_first", "tetriserve", POLICY):
                plots[policy] = series
        gf = {r["request_id"]: r for r in rate_rows[POLICY]}
        for policy, rows in rate_rows.items():
            if policy == POLICY:
                continue
            for old in rows:
                new = gf[old["request_id"]]
                pair = {"rate": rate, "baseline_policy": policy, "request_id": old["request_id"],
                        "resolution": old["resolution"]}
                for key in ("arrival", "latency", "wait", "wait_te", "wait_dit", "pause", "wait_vae",
                            "dit", "vae", "gpu_seconds", "ownership", "slo5", "slo10", "scale_ups", "scale_downs"):
                    pair[f"baseline_{key}"], pair[f"gf_{key}"] = old[key], new[key]
                pairs.append(pair)
            for old in rate_metrics[policy]:
                new = next(m for m in rate_metrics[POLICY] if m["resolution"] == old["resolution"])
                comparisons.append({
                    "rate": rate, "baseline_policy": policy, "resolution": old["resolution"],
                    **{f"gf_{k}_reduction_pct": 100 * (old[k] - new[k]) / old[k] for k in ("mean", "p50", "p90", "p99")},
                    "gf_gpu_seconds_increase_pct": 100 * (new["mean_gpu_seconds"] / old["mean_gpu_seconds"] - 1),
                    "gf_slo5_gain_pp": 100 * (new["slo5"] - old["slo5"]),
                    "gf_slo10_gain_pp": 100 * (new["slo10"] - old["slo10"]),
                })
        last = max(a.time for a in get_replay(root, rate).arrivals)
        for key in ("queue", "backlog", "completed", "ownership"):
            chart(root / "analysis" / f"{rate_dir(rate)}_{key}.png", plots, last, key, f"{rate} req/s: {key}")
        decisions.append(decision_summary(root / "runs" / rate_dir(rate) / POLICY / "gf_dit_decisions.jsonl", rate))
    for name, rows in (("metrics", metrics), ("windows", windows), ("draining", drains),
                       ("paired_requests", pairs), ("comparison", comparisons), ("gf_decision_statistics", decisions)):
        write_csv(root / "analysis" / f"{name}.csv", rows)
    columns = (*BASELINE_POLICIES, "tetriserve", POLICY)
    for key in ("mean", "p50", "p90", "p99", "slo5", "slo10", "mean_wait_te", "mean_wait_dit", "mean_pause",
                "mean_wait_vae", "mean_dit", "mean_vae", "mean_gpu_seconds", "mean_ownership", "queue_free_fraction", "makespan_s"):
        table = []
        for rate in manifest["rates"]:
            row = {"rate": rate}
            for policy in columns:
                match = next((m for m in metrics if m["rate"] == rate and m["policy"] == policy and m["resolution"] == "all"), None)
                row[policy] = None if match is None else match[key]
            table.append(row)
        write_csv(root / f"summary_{key}.csv", table)
    report = ["# GF-DiT EDF-BF on a common simulation backend", "", "Only GF-DiT was rerun. No unit tests or additional synthetic runs were executed.", "",
              "## Core results", "", "| Rate | Policy | Mean E2E (s) | p50 (s) | p99 (s) | SLO10 (%) | GPU-s/request | Queue-free (%) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for m in metrics:
        if m["resolution"] == "all" and m["policy"] in ("hungry_first", "tetriserve", POLICY):
            report.append(f'| {m["rate"]} | {m["policy"]} | {m["mean"]:.4f} | {m["p50"]:.4f} | {m["p99"]:.4f} | {100*m["slo10"]:.2f} | {m["mean_gpu_seconds"]:.4f} | {100*m["queue_free_fraction"]:.2f} |')
    report += ["", "## Interpretation and caveats", "",
               "Use paired_requests.csv and the per-resolution metrics to distinguish execution from waiting. A positive reduction in comparison.csv favors GF-DiT, not FlexDiT.",
               "Best-fit fallbacks and surplus expansion are separate decisions; an overdue eight-GPU dispatch does not mean the policy deliberately waited for expiry.",
               "The low-load cases test allocation and phase choices only when waiting and runtime resizing are absent. Do not infer starvation-priority benefits from such cases.",
               "Loaded legacy Hungry traces retain in-flight changes: their latency gains are descriptive, not a strictly unbiased causal comparison. Check both execution GPU-time and ownership integrals.",
               "", "## Limits", ""] + ["- " + s for s in LIMITATIONS]
    (root / "analysis/report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_findings(root)


def write_findings(root):
    """Render the initial interpretation from completed CSVs, without simulation."""
    def read_csv(name):
        with (root / "analysis" / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    metrics = read_csv("metrics.csv")
    comparisons = read_csv("comparison.csv")
    windows = read_csv("windows.csv")
    decisions = {r["rate"]: r for r in read_csv("gf_decision_statistics.csv")}
    rates = read_json(root / "inputs/manifest.json")["rates"]
    def metric(rate, policy, res="all"):
        return next(r for r in metrics if (r["rate"], r["policy"], r["resolution"]) == (rate, policy, res))

    lines = ["# Initial findings: GF-DiT versus existing results", "",
             "Eight formal GF-DiT cases ran once each. Existing policies were read, not rerun. No unit tests or synthetic experiments were run.", "",
             "## Main result", "",
             "The three queue-free loads match FlexDiT exactly in E2E latency and GPU-time. The five loaded GF-DiT cases outperform the existing Hungry traces in mean/p50/p99 latency and GPU-time. This is a descriptive common-backend result, not proof of native-system superiority; the old Hungry traces have known in-flight allocation limitations.", "",
             "Positive reductions below favor GF-DiT; the denominator is the existing Hungry result. SLO changes are absolute percentage points.", "",
             "| Rate | Mean reduction (%) | p50 reduction (%) | p99 reduction (%) | GPU-time reduction (%) | SLO5 change (pp) | SLO10 change (pp) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in comparisons:
        if row["baseline_policy"] == "hungry_first" and row["resolution"] == "all":
            lines.append(f'| {row["rate"]} | {float(row["gf_mean_reduction_pct"]):.2f} | {float(row["gf_p50_reduction_pct"]):.2f} | {float(row["gf_p99_reduction_pct"]):.2f} | {-float(row["gf_gpu_seconds_increase_pct"]):.2f} | {float(row["gf_slo5_gain_pp"]):.2f} | {float(row["gf_slo10_gain_pp"]):.2f} |')
    lines += ["", "## No-waiting regime", "",
              "At 0.02/0.04/0.06 req/s every GF request has zero lifecycle waiting and no executed-step resize. Like FlexDiT, GF's surplus pass chooses four GPUs for 720p and eight for 2k, with one GPU for VAE. Different decision mechanisms therefore converge to the same allocations. This does not establish an advantage of either starvation or EDF priority.", "",
              "GF selects a deadline-feasible smaller allocation in pass 1 and promotes it before actual dispatch in pass 2. These within-tick surplus promotions are NOT migrations between executed steps.", "",
              "| Resolution | Mean E2E (s) | DiT (s) | VAE (s) | GPU-s/request | SLO5/10 (%) |",
              "|---|---:|---:|---:|---:|---:|"]
    if "0.02" in rates:
        for res in ("720p", "2k", "all"):
            m = metric("0.02", POLICY, res)
            lines.append(f'| {res} | {float(m["mean"]):.6f} | {float(m["mean_dit"]):.6f} | {float(m["mean_vae"]):.6f} | {float(m["mean_gpu_seconds"]):.6f} | {100*float(m["slo5"]):.1f}/{100*float(m["slo10"]):.1f} |')
    lines += ["", "## Loaded regime: service versus waiting", "",
              "GF first assigns deadline-feasible widths across EDF-ready tasks, then distributes surplus. Each step releases ranks, so later steps may shrink, grow or pause. Hungry's existing implementation expands running requests toward their profile target before starting new waiting requests. The observed GF allocation mix favors smaller widths: longer per-request DiT service can still coexist with lower GPU-time and lower admission waiting.", "",
              "| Rate | Policy | DiT service (s) | Total waiting (s) | GPU-s/request | Steps on 1/2 GPUs (%) | Mean executed up/down changes |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for rate in ("0.2", "2.0", "burst"):
        if rate not in rates:
            continue
        for policy in ("hungry_first", POLICY):
            m = metric(rate, policy)
            waiting = sum(float(m[k]) for k in ("mean_wait_te", "mean_wait_dit", "mean_pause", "mean_wait_vae"))
            small = 100 * (float(m["step_fraction_k1"]) + float(m["step_fraction_k2"]))
            lines.append(f'| {rate} | {policy} | {float(m["mean_dit"]):.3f} | {waiting:.3f} | {float(m["mean_gpu_seconds"]):.3f} | {small:.2f} | {float(m["mean_scale_ups"]):.3f}/{float(m["mean_scale_downs"]):.3f} |')
    lines += ["", "## Queue and draining", "",
              "| Rate | Policy | Window | Mean queue | Peak queue | Queue nonempty (%) | Draining duration (s) |",
              "|---|---|---|---:|---:|---:|---:|"]
    for w in windows:
        if w["rate"] in ("0.2", "2.0", "burst") and w["policy"] in ("hungry_first", POLICY) and w["window"] == ("drain" if w["rate"] == "burst" else "arrival"):
            lines.append(f'| {w["rate"]} | {w["policy"]} | {w["window"]} | {float(w["avg_queue"]):.3f} | {float(w["max_queue"]):.0f} | {100*float(w["nonempty_fraction_queue"]):.2f} | {float(w["drain_s"]):.3f} |')
    lines += ["", "Neither policy switches to a shared FIFO drain policy or drops overdue requests after arrivals stop. Both continue their own policy until all VAEs complete. Burst is a finite batch-draining experiment; 0.2 is not classified as no-waiting merely because its input rate is lower.", "",
              "## Deadline behavior", "",
              "| Rate | Best-fit fallback decisions | 8-GPU steps | 8-GPU steps dispatched overdue |",
              "|---|---:|---:|---:|"]
    for rate in rates:
        d = decisions[rate]
        lines.append(f'| {rate} | {d.get("fastest_infeasible_fallback") or 0} | {d.get("steps_k8") or 0} | {d.get("overdue_steps_k8") or 0} |')
    lines += ["", "Infeasible-deadline fallback chooses the fastest currently feasible width, not always eight GPUs. Queued jobs can have expired deadlines before execution; this is not an intentional wait-for-expiry rule.", "",
              "## Limits", ""] + ["- " + s for s in LIMITATIONS]
    (root / "analysis/initial_findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(root / "analysis/postprocessing_code.json", {str(Path(__file__).resolve()): sha256_file(Path(__file__))})


def final_integrity(root):
    protected = read_json(root / "inputs/protected_files.json")
    changed = [name for name, digest in protected.items() if not Path(name).is_file() or sha256_file(Path(name)) != digest]
    before = set(read_json(root / "inputs/workspace_before.json"))
    added = sorted(set(inventory(REPO)) - before)
    noncode = [name for name in added if Path(name).suffix not in (".py", ".mjs", ".js")]
    result = {"protected_files_checked": len(protected), "changed_protected_files": changed,
              "new_workspace_files": added, "new_noncode_files": noncode,
              "no_tests_executed": True}
    write_json(root / "integrity.json", result)
    if changed or noncode:
        raise RuntimeError("Protected data/source or workspace isolation changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, default=BASELINE)
    parser.add_argument("--low-load-root", type=Path, default=LOW_ROOT)
    parser.add_argument("--tetriserve-root", type=Path, default=TETRI_ROOT)
    parser.add_argument("--profile-path", type=Path, default=PROFILE)
    parser.add_argument("--rates", default=",".join(RATES))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--_stage", choices=("case", "analysis", "findings"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    rates = tuple(s.strip() for s in args.rates.split(","))
    if len(set(rates)) != len(rates) or not rates or any(r not in RATES for r in rates):
        parser.error("Use unique rates from the agreed eight-rate set")
    rates = tuple(r for r in RATES if r in rates)
    if args._stage:
        if args.out_dir is None or not (args.out_dir / "inputs/manifest.json").is_file():
            parser.error("Internal stages require an initialized output root")
        if args._stage == "case":
            if len(rates) != 1:
                parser.error("A case stage accepts exactly one rate")
            run_case(args.out_dir, rates[0])
        elif args._stage == "analysis":
            analyze(args.out_dir)
        else:
            write_findings(args.out_dir)
            final_integrity(args.out_dir)
        return
    output = args.out_dir or DESKTOP / time.strftime("gf_dit_comparison_%Y%m%d_%H%M%S")
    root = reserve_root(output, (args.baseline_root, args.low_load_root, args.tetriserve_root))
    state = {"status": "preparing", "rates": rates, "completed_cases": [], "only_gf_dit_rerun": True,
             "limitations": LIMITATIONS, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(root / "status.json", state)
    print(f"Output: {root}", flush=True)
    try:
        os.environ.update(environment(root))
        prepare(root, args, rates)
        state["status"] = "running"
        write_json(root / "status.json", state)
        for rate in rates:
            print(f"Running GF-DiT {rate}", flush=True)
            run_child(root, "case", rate)
            state["completed_cases"].append(rate)
            write_json(root / "status.json", state)
            print(f"Completed GF-DiT {rate}", flush=True)
        state["status"] = "analyzing"
        write_json(root / "status.json", state)
        run_child(root, "analysis")
        final_integrity(root)
        state.update(status="completed", finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        (root / "usage.md").write_text(
            "# GF-DiT comparison\n\nOnly GF-DiT runs; other results are read-only.\n\n"
            "```powershell\npython -B examples/multimodal_gen/run_ddit_gf_dit_comparison.py\n```\n\n"
            "Defaults: 0.02,0.04,0.06,0.2,0.6,1.0,2.0,burst; two nodes x eight A100; Z-Image.\n"
            "Use --baseline-root, --low-load-root, --tetriserve-root, --profile-path and --out-dir to set paths. "
            "Existing outputs and paths inside protected trees are refused. CSV is authoritative; blank cells mean not run.\n"
            "See inputs/manifest.json for exact semantics and checksums; runs/ for raw evidence; analysis/ for paired results.\n",
            encoding="utf-8")
    except BaseException as error:
        state.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        if (root / "inputs/protected_files.json").is_file():
            try:
                final_integrity(root)
            except BaseException as integrity_error:
                state["integrity_error"] = repr(integrity_error)
        raise
    finally:
        write_json(root / "status.json", state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
