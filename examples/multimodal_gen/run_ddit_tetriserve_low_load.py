"""Bounded low-load policy replay; generated artifacts stay outside the repository."""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
import unittest
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path

from ddit_mock_simulator import (
    DDiTMockSimulator,
    DDiTProfile,
    SimRequest,
    SimulationConfig,
    write_outputs,
)
from tetriserve_mock.replay import Arrival, ReplayCase, load_case, rate_dir, sha256_file
from tetriserve_mock.simulator import TetriServeMockSimulator

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = Path(__file__).resolve().parent
PROFILE = EXAMPLES / "ddit_profile_a100_data.json"
POLICIES = ("hungry_first", "tetriserve")
RATES = ("0.02", "0.04", "0.06")
EPS = 1e-6
WAIT_FIELDS = ("wait_te", "wait_dit", "pause", "wait_vae")
TEST_FILE = REPO / "test/registered/unit/multimodal_gen/test_tetriserve_low_load.py"
LIMITATIONS = [
    "Both policies rerun on a common CPU discrete-event backend, not native GPU E2E.",
    "Fixed-interval retiming preserves legacy IDs and order; no new shuffle or Poisson arrivals.",
    "Hungry uses profile VAE opt-k; TetriServe retains final DiT ranks for VAE.",
    "No added migration, communication, interference, or scheduler CPU cost in simulated time.",
    "Any in-flight rank change invalidates the case; the legacy scheduler is not repaired.",
    "SLO5/10 use the eight-GPU reference; no planning tolerance in attainment.",
    "One finite trace per case; no confidence intervals or sustainable-throughput claim.",
]


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def retime(source, rate):
    numeric = float(rate)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError("Low-load rates must be finite and positive")
    # Historical outputs are provenance only, never the new execution result.
    return replace(
        source,
        rate=str(numeric),
        arrivals=tuple(
            Arrival(a.request_id, a.resolution, index / numeric)
            for index, a in enumerate(source.arrivals)
        ),
        summary={},
        lifecycle=[],
        dit_compute={},
    )


class HungryReplaySimulator(DDiTMockSimulator):
    def __init__(self, config, replay):
        self.replay = replay
        super().__init__(config)

    def _build_workload(self):
        return [
            SimRequest(
                request_id=a.request_id,
                resolution=a.resolution,
                arrival_time=a.time,
                total_steps=self.profile.dit_step_num,
                arrival_index=i,
                times={"add_time": a.time},
                phase="pending_te",
            )
            for i, a in enumerate(self.replay.arrivals)
        ]


def make_simulator(replay, profile_path, policy, out_dir):
    if policy not in POLICIES:
        raise ValueError(f"Unsupported policy: {policy}")
    config = SimulationConfig(
        profile_path=str(profile_path),
        policy="hungry_first" if policy == "hungry_first" else "naive_greedy",
        model_id="z-image",
        num_requests=len(replay.arrivals),
        resolutions=("720p", "2k"),
        ratios=(0.25, 0.75),
        rate=replay.rate,
        out_dir=str(out_dir),
        te_resource_mode="lane",
    )
    cls = HungryReplaySimulator if policy == "hungry_first" else TetriServeMockSimulator
    return cls(config, replay)


def wait_classification(row):
    raw = [float(row[key]) for key in WAIT_FIELDS]
    if any(not math.isfinite(v) or v < -EPS for v in raw):
        raise ValueError(f"Invalid negative/nonfinite waiting time: {raw}")
    total = sum(max(0.0, value) for value in raw)
    return {
        "wait_nonnegative_s": total,
        "wait_numerical_residual_s": sum(min(0.0, value) for value in raw),
        "queue_free": total <= EPS,
    }


def assert_disjoint(spans, label):
    grouped = defaultdict(list)
    for resource, start, end, rid in spans:
        if end < start - EPS:
            raise ValueError(f"Negative resource interval: {label}")
        if end - start > EPS:
            grouped[resource].append((start, end, rid))
    for resource, intervals in grouped.items():
        intervals.sort()
        for previous, current in zip(intervals, intervals[1:]):
            if current[0] < previous[1] - EPS:
                raise ValueError(
                    f"Overlapping {label} {resource}: {previous}, {current}"
                )


def require_close(actual, expected, label):
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=EPS):
        raise ValueError(f"{label}: {actual} != {expected}")


def audit_result(result, replay, profile, policy):
    from analyze_ddit_tetriserve_comparison import request_metrics

    arrivals = [r for r in result["op_trace"] if r["event"] == "arrival"]
    observed = [(r["request_id"], r["resolution"], r["time"]) for r in arrivals]
    expected = [(a.request_id, a.resolution, a.time) for a in replay.arrivals]
    if len(observed) != len(expected):
        raise ValueError("Missing or extra arrival records")
    for actual, target in zip(observed, expected):
        if actual[:2] != target[:2]:
            raise ValueError("Arrival ID/resolution/order changed")
        require_close(actual[2], target[2], "arrival time")
    rows = result["lifecycle"]
    if len(rows) != len(expected) or len({r["request_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate lifecycle rows")
    by_id = {r["request_id"]: r for r in rows}
    if set(by_id) != {a.request_id for a in replay.arrivals}:
        raise ValueError("Lifecycle IDs differ")
    if result["summary"]["completed_count"] != len(expected):
        raise ValueError("Not all requests completed")
    if Counter(a.resolution for a in replay.arrivals) != Counter(
        r["resolution"] for r in rows
    ):
        raise ValueError("Resolution distribution changed")
    records, switches = defaultdict(list), defaultdict(list)
    for record in result["op_trace"]:
        if record["request_id"] not in by_id:
            raise ValueError("Trace contains an unknown request")
        records[record["request_id"]].append(record)
    for record in result["rank_switch"]:
        if record["request_id"] not in by_id:
            raise ValueError("Rank switch contains an unknown request")
        switches[record["request_id"]].append(record)
    last = max(a.time for a in replay.arrivals)
    ownership, execution, te_lanes, checked = [], [], [], []
    for arrival in replay.arrivals:
        rid = arrival.request_id
        row, trace, changes = by_id[rid], records[rid], switches[rid]
        node = int(row["node_id"])
        if node not in (0, 1):
            raise ValueError("Invalid node")
        local = set(range(node * 8, (node + 1) * 8))
        require_close(row["add_time"], arrival.time, "lifecycle add time")
        if (
            int(row["steps"]) != profile.dit_step_num
            or row["resolution"] != arrival.resolution
        ):
            raise ValueError("Wrong lifecycle steps/resolution")
        for r in trace + changes:
            if "node_id" in r and r["node_id"] != node:
                raise ValueError("Request moved between nodes")
            for key in ("ranks", "old_ranks", "new_ranks"):
                if key in r and (
                    len(set(r[key])) != len(r[key]) or not set(r[key]) <= local
                ):
                    raise ValueError("Invalid/cross-node rank tuple")
        starts = [r for r in trace if r["event"] == "dit_step_start"]
        dones = [r for r in trace if r["event"] == "dit_step_done"]
        valid_steps = list(range(profile.dit_step_num))
        if (
            sorted(r["step"] for r in starts) != valid_steps
            or sorted(r["step"] for r in dones) != valid_steps
        ):
            raise ValueError("Missing or duplicate executed step")
        done_by_step = {r["step"]: r for r in dones}
        for start in starts:
            end = done_by_step[start["step"]]
            k = int(start["k"])
            if k not in (1, 2, 4, 8) or len(start["ranks"]) != k:
                raise ValueError("Invalid DiT parallelism")
            require_close(
                start["duration_s"],
                profile.per_step_time(arrival.resolution, k),
                "step profile",
            )
            finish = start["time"] + start["duration_s"]
            require_close(end["time"], finish, "step completion")
            if end["ranks"] != start["ranks"]:
                raise ValueError("Ranks changed during an in-flight step")
            if any(
                c["old_ranks"] != c["new_ranks"]
                and start["time"] + EPS < c["time"] < finish - EPS
                for c in changes
            ):
                raise ValueError("In-flight rank change detected")
            execution.extend(
                (rank, start["time"], finish, rid) for rank in start["ranks"]
            )
        for event, start_key, end_key in (
            ("text_encoder_start", "text_start", "text_end"),
            ("vae_start", "vae_start", "vae_end"),
        ):
            selected = [r for r in trace if r["event"] == event]
            done_event = (
                "text_encoder_done" if event == "text_encoder_start" else "vae_done"
            )
            completed = [r for r in trace if r["event"] == done_event]
            if len(selected) != 1 or len(completed) != 1:
                raise ValueError(f"Missing/duplicate {event} or completion")
            r = selected[0]
            require_close(row[start_key], r["time"], event)
            require_close(row[end_key], completed[0]["time"], done_event)
            cost = (
                profile.text_time(arrival.resolution)
                if event == "text_encoder_start"
                else profile.vae_time(arrival.resolution, r["k"])
            )
            require_close(r["duration_s"], cost, f"{event} profile")
            require_close(row[end_key] - row[start_key], cost, f"{event} duration")
            if event == "text_encoder_start":
                te_lanes.append((node, r["time"], r["time"] + cost, rid))
            else:
                final_ranks = sorted(max(starts, key=lambda s: s["step"])["ranks"])
                wanted = (
                    final_ranks[
                        : profile.opt_vae_count(arrival.resolution, (1, 2, 4, 8))
                    ]
                    if policy == "hungry_first"
                    else final_ranks
                )
                if r["ranks"] != wanted or r["k"] != len(wanted):
                    raise ValueError("VAE allocation differs from the original policy")
                execution.extend(
                    (rank, r["time"], r["time"] + cost, rid) for rank in r["ranks"]
                )
        computed, _, owned = request_metrics(row, trace, changes, profile, last)
        computed.update(wait_classification(computed))
        if computed["inflight_rank_changes"]:
            raise ValueError("In-flight rank change in independent accounting")
        require_close(
            computed["gpu_seconds"],
            computed["ownership"],
            "execution/ownership integral",
        )
        checked.append(computed)
        ownership.extend(owned)
    assert_disjoint(ownership, "rank ownership")
    assert_disjoint(execution, "rank execution")
    assert_disjoint(te_lanes, "TE lane")
    owned_lookup = defaultdict(list)
    for rank, start, end, rid in ownership:
        owned_lookup[(rank, rid)].append((start, end))
    for rank, start, end, rid in execution:
        covered = sum(
            max(0.0, min(end, b) - max(start, a)) for a, b in owned_lookup[(rank, rid)]
        )
        require_close(covered, end - start, "execution covered by ownership")
    return {
        "valid": True,
        "completed_count": len(checked),
        "resolution_counts": dict(Counter(r["resolution"] for r in checked)),
        "workload_sha256": replay.workload_hash,
        "queue_free_count": sum(r["queue_free"] for r in checked),
        "queue_free_case": all(r["queue_free"] for r in checked),
        "max_wait_s": max(r["wait_nonnegative_s"] for r in checked),
        "numerical_wait_residual_s": sum(
            r["wait_numerical_residual_s"] for r in checked
        ),
        "inflight_rank_changes": 0,
        "requests": checked,
    }


def reserve_root(out_dir, baseline_root, repo=REPO):
    output, baseline, repo = (
        Path(out_dir).resolve(),
        Path(baseline_root).resolve(),
        Path(repo).resolve(),
    )
    for protected in (baseline, repo):
        if (
            output == protected
            or protected in output.parents
            or output in protected.parents
        ):
            raise ValueError("Output must be separate from repository and baseline")
    output.mkdir(parents=True, exist_ok=False)
    return output


def file_inventory(root):
    result = []
    for base, directories, files in os.walk(root):
        directories[:] = [d for d in directories if d != ".git"]
        result.extend(str((Path(base) / f).relative_to(root)) for f in files)
    return sorted(result)


def tree_hashes(root):
    return {p: sha256_file(Path(root) / p) for p in file_inventory(root)}


def source_from_file(root):
    value = read_json(root / "inputs/source.json")
    return ReplayCase(
        Path(value["directory"]),
        value["rate"],
        tuple(Arrival(**a) for a in value["arrivals"]),
        {},
        [],
        value["hashes"],
        {},
    )


def run_case(root, rate, policy):
    from tetriserve_mock.policy import UPSTREAM_COMMIT

    profile_path = root / "inputs/profile.json"
    profile = DDiTProfile.load(profile_path, "z-image")
    replay = retime(source_from_file(root), rate)
    directory = root / "runs" / rate_dir(rate) / policy
    directory.mkdir(parents=True, exist_ok=False)
    simulator = make_simulator(replay, profile_path, policy, directory)
    manifest = {
        "status": "running",
        "both_policies_rerun": True,
        "config": asdict(simulator.config),
        "workload_sha256": replay.workload_hash,
        "source_case": str(replay.directory),
        "source_hashes": replay.hashes,
        "profile_sha256": sha256_file(profile_path),
        "upstream_commit": UPSTREAM_COMMIT,
        "deadline_multiplier": 10,
        "slo_reference_gpus": 8,
        "planning_tolerance": 0.07,
        "limitations": LIMITATIONS,
    }
    write_json(directory / "manifest.json", manifest)
    try:
        result = simulator.run()
        write_outputs(result, directory)
        if policy == "tetriserve":
            from ddit_mock_simulator import _write_jsonl

            _write_jsonl(
                directory / "tetriserve_decisions.jsonl", simulator.decision_records
            )
        audit = audit_result(result, replay, profile, policy)
        write_json(directory / "validation.json", audit)
        manifest.update(status="completed", queue_free=audit["queue_free_case"])
        print(
            f"Completed {rate}/{policy}: {audit['completed_count']}/128; queue_free={audit['queue_free_count']}/128",
            flush=True,
        )
    except Exception as error:
        manifest.update(status="failed", error=repr(error))
        write_json(
            directory / "failure.json",
            {
                "error": repr(error),
                "traceback": traceback.format_exc(),
                "requests": [asdict(r) for r in simulator.requests],
                "events": simulator.events,
                "op_trace": simulator.op_trace_records,
                "rank_switch": simulator.rank_switch_records,
                "decisions": getattr(simulator, "decision_records", []),
            },
        )
        raise
    finally:
        write_json(directory / "manifest.json", manifest)


def execute_test_file(path):
    # Same established CPU-only harness: omit CI registration/retry wrappers only.
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [
        n
        for n in tree.body
        if not (
            isinstance(n, ast.ImportFrom)
            and n.module in ("sglang.test.ci.ci_register", "sglang.test.test_utils")
        )
    ]
    namespace = {
        "__name__": "standalone_low_load_tests",
        "__file__": str(path),
        "CustomTestCase": unittest.TestCase,
        "register_cpu_ci": lambda **kwargs: None,
    }
    exec(compile(tree, str(path), "exec"), namespace)
    suite = unittest.TestSuite()
    for name, value in namespace.items():
        if name.startswith("Test") and isinstance(value, type):
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(value))
    return unittest.TextTestRunner(verbosity=2).run(suite)


def run_tests(root):
    evidence = []
    print(
        "CPU harness: original assertions/planners; CI retry/logging wrappers omitted.",
        flush=True,
    )
    for path in (TEST_FILE.with_name("test_tetriserve_mock.py"), TEST_FILE):
        result = execute_test_file(path)
        evidence.append(
            {
                "file": str(path),
                "count": result.testsRun,
                "passed": result.wasSuccessful(),
            }
        )
        write_json(root / "tests/unit_results.json", evidence)
        if not result.wasSuccessful():
            raise RuntimeError(f"Tests failed: {path}")
    for path in (Path(__file__), TEST_FILE):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def analyze(root, rates):
    from analyze_ddit_tetriserve_comparison import case_analysis, chart, write_csv

    profile = DDiTProfile.load(root / "inputs/profile.json", "z-image")
    metrics, windows, drains, pairs, comparisons = [], [], [], [], []
    per_rate = {}
    for rate in rates:
        records, series = {}, {}
        for policy in POLICIES:
            directory = root / "runs" / rate_dir(rate) / policy
            rows, timeline, m, w, drain = case_analysis(
                directory,
                profile,
                rate,
                policy,
                root / "analysis" / rate_dir(rate) / policy,
            )
            audit = read_json(directory / "validation.json")
            if not audit["valid"] or audit["inflight_rank_changes"]:
                raise RuntimeError("Cannot analyze invalid execution")
            classifications = {r["request_id"]: r for r in audit["requests"]}
            for row in rows:
                row.update(wait_classification(row))
                if (
                    row["queue_free"]
                    != classifications[row["request_id"]]["queue_free"]
                ):
                    raise ValueError("Independent queue-free classification disagrees")
            for item in m:
                selected = [
                    r
                    for r in rows
                    if item["resolution"] == "all"
                    or r["resolution"] == item["resolution"]
                ]
                item.update(
                    completed_count=len(selected),
                    queue_free_fraction=sum(r["queue_free"] for r in selected)
                    / len(selected),
                    max_wait_s=max(r["wait_nonnegative_s"] for r in selected),
                    mean_total_wait=sum(r["wait_nonnegative_s"] for r in selected)
                    / len(selected),
                )
            write_csv(
                root / "analysis" / rate_dir(rate) / policy / "requests.csv", rows
            )
            write_csv(root / "analysis" / rate_dir(rate) / policy / "metrics.csv", m)
            metrics.extend(m)
            windows.extend(w)
            drains.append(drain)
            records[policy], series[policy] = rows, timeline
        per_rate[rate] = records
        for key in ("queue", "backlog", "completed", "ownership"):
            chart(
                root / "analysis" / f"{rate_dir(rate)}_{key}.png",
                series,
                (len(records[POLICIES[0]]) - 1) / float(rate),
                key,
                f"Low-load comparison: {rate} req/s, {key}",
            )
        h = {r["request_id"]: r for r in records["hungry_first"]}
        t = {r["request_id"]: r for r in records["tetriserve"]}
        if list(h) != list(t):
            raise ValueError("Paired request order differs")
        for rid, a in h.items():
            b = t[rid]
            require_close(a["arrival"], b["arrival"], "paired arrival")
            pairs.append(
                {
                    "rate": rate,
                    "request_id": rid,
                    "resolution": a["resolution"],
                    "arrival": a["arrival"],
                    "both_queue_free": a["queue_free"] and b["queue_free"],
                    **{
                        f"{p}_{key}": row[key]
                        for p, row in (("hungry", a), ("tetriserve", b))
                        for key in (
                            "latency",
                            "wait_nonnegative_s",
                            "dit",
                            "vae",
                            "gpu_seconds",
                            "ownership",
                            "scale_ups",
                        )
                    },
                    "latency_reduction_pct": 100
                    * (b["latency"] - a["latency"])
                    / b["latency"],
                    "gpu_seconds_increase_pct": 100
                    * (a["gpu_seconds"] - b["gpu_seconds"])
                    / b["gpu_seconds"],
                }
            )
        for res in ("all", "720p", "2k"):
            a, b = [
                next(
                    m
                    for m in metrics
                    if m["rate"] == rate and m["policy"] == p and m["resolution"] == res
                )
                for p in POLICIES
            ]
            comparisons.append(
                {
                    "rate": rate,
                    "resolution": res,
                    **{
                        f"{key}_reduction_pct": 100 * (b[key] - a[key]) / b[key]
                        for key in ("mean", "p50", "p99")
                    },
                    "slo5_gain_pp": 100 * (a["slo5"] - b["slo5"]),
                    "slo10_gain_pp": 100 * (a["slo10"] - b["slo10"]),
                    "gpu_seconds_increase_pct": 100
                    * (a["mean_gpu_seconds"] - b["mean_gpu_seconds"])
                    / b["mean_gpu_seconds"],
                }
            )
    for name, rows in (
        ("metrics", metrics),
        ("windows", windows),
        ("draining", drains),
        ("paired_requests", pairs),
        ("comparison", comparisons),
    ):
        write_csv(root / "analysis" / f"{name}.csv", rows)
    names = (
        "mean",
        "p50",
        "p90",
        "p99",
        "slo5",
        "slo10",
        "mean_total_wait",
        "mean_dit",
        "mean_vae",
        "mean_gpu_seconds",
        "mean_ownership",
        "completed_count",
        "queue_free_fraction",
    )
    tables = []
    for key in names:
        table = [
            {
                "rate": rate,
                **{
                    p: next(
                        m[key]
                        for m in metrics
                        if m["rate"] == rate
                        and m["policy"] == p
                        and m["resolution"] == "all"
                    )
                    for p in POLICIES
                },
            }
            for rate in rates
        ]
        write_csv(root / f"summary_{key}.csv", table)
        tables.append(
            {
                "name": key,
                "values": [["Request rate", *POLICIES]]
                + [[float(r["rate"]), *(r[p] for p in POLICIES)] for r in table],
            }
        )
    write_json(root / "summary_tables.json", tables)
    write_report(root, rates, metrics, comparisons)
    print(
        json.dumps(
            {
                "cases": len(rates) * 2,
                "completed": sum(
                    m["count"] for m in metrics if m["resolution"] == "all"
                ),
                "comparisons": comparisons,
            },
            indent=2,
        )
    )


def write_report(root, rates, metrics, comparisons):
    lines = [
        "# Low-load policy comparison",
        "",
        "Both policies rerun; fixed arrivals, two 8-GPU A100 nodes, Z-Image, 32/96 requests, 50 steps.",
        "",
        "## Results",
        "",
        "| Rate | Resolution | Mean reduction (%) | p50 reduction (%) | p99 reduction (%) | GPU-seconds increase (%) | SLO10 gain (pp) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in comparisons:
        lines.append(
            f"| {r['rate']} | {r['resolution']} | {r['mean_reduction_pct']:.4f} | {r['p50_reduction_pct']:.4f} | {r['p99_reduction_pct']:.4f} | {r['gpu_seconds_increase_pct']:.4f} | {r['slo10_gain_pp']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Positive latency reduction favors Hungry; positive GPU-seconds increase means Hungry costs more.",
            "",
            "## Queue and allocation evidence",
        ]
    )
    for m in metrics:
        if m["resolution"] == "all":
            lines.append(
                f"- {m['rate']}/{m['policy']}: queue-free={m['queue_free_fraction']:.6f}, max wait={m['max_wait_s']:.9g}s, mean promotions={m['mean_scale_ups']:.6f}, SLO5/10={m['slo5']:.6f}/{m['slo10']:.6f}, in-flight changes={m['inflight_rank_changes']}."
            )
    historical = (
        Path.home()
        / "Desktop/tetriserve_validation_20260914_193005/analysis_verified/metrics.csv"
    )
    lines.extend(["", "## Comparison with prior loaded traces"])
    if historical.is_file():
        with historical.open(encoding="utf-8", newline="") as stream:
            old = [
                r
                for r in csv.DictReader(stream)
                if r["rate"] in ("0.2", "2.0", "burst")
                and r["policy"] in POLICIES
                and r["resolution"] == "all"
            ]
        write_json(
            root / "analysis/historical_reference.json",
            {"source": str(historical), "sha256": sha256_file(historical), "rows": old},
        )
        for r in old:
            waiting = sum(
                float(r[k])
                for k in (
                    "mean_wait_te",
                    "mean_wait_dit",
                    "mean_pause",
                    "mean_wait_vae",
                )
            )
            lines.append(
                f"- Prior {r['rate']}/{r['policy']}: mean E2E={float(r['mean']):.4f}s, mean waiting={waiting:.4f}s, GPU-seconds={float(r['mean_gpu_seconds']):.4f}; legacy in-flight changes={r['inflight_rank_changes']}."
            )
    else:
        lines.append("Historical analysis unavailable; no old case was rerun.")
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "Do not pool low-load and congested gains. Queue-free execution compares degree selection and phase allocation; without promotions it does not test starvation priority. Saturated SLOs cannot establish an attainment advantage. VAE policies differ, so E2E differences are not a DiT-only ablation. Ownership is simulated allocation, not measured SM utilization.",
            "",
            *[f"- {s}" for s in LIMITATIONS],
        ]
    )
    (root / "analysis/report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def child_environment(root):
    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=str(REPO / "python"),
        DDIT_LOW_LOAD_OUTPUT=str(root),
    )
    for key in (
        "TMP",
        "TEMP",
        "TMPDIR",
        "MPLCONFIGDIR",
        "XDG_CACHE_HOME",
        "TORCH_HOME",
        "HF_HOME",
        "RUFF_CACHE_DIR",
    ):
        env[key] = str(root / "tmp")
    return env


def run_child(root, command, label, timeout, env, *, allow_failure=False):
    destination = root / "tests" if label == "tests" else root / "tmp"
    log_path = destination / f"{label}.log"
    status = {"command": command, "timeout_s": timeout, "log": str(log_path)}
    start = time.monotonic()
    print(f"Starting {label} (timeout {timeout}s)", flush=True)
    try:
        with log_path.open("x", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                cwd=root / "tmp",
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        status["returncode"] = completed.returncode
    except subprocess.TimeoutExpired:
        status.update(
            returncode=124, error="Timed out; owned direct child killed and waited"
        )
    finally:
        status["wall_s"] = time.monotonic() - start
        write_json(destination / f"{label}_status.json", status)
    print(
        f"Finished {label}: exit={status['returncode']} wall={status['wall_s']:.2f}s",
        flush=True,
    )
    if status["returncode"] and not allow_failure:
        raise RuntimeError(f"{label} failed; see {log_path}")
    return status


def verify_excel(root):
    import zipfile

    from openpyxl import load_workbook
    from PIL import Image, ImageStat

    path = root / "summary.xlsx"
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt XLSX archive")
    tables = read_json(root / "summary_tables.json")
    workbook = load_workbook(path, read_only=True, data_only=True, keep_links=False)
    previews, checked_cells = [], 0
    try:
        if workbook.sheetnames != [table["name"] for table in tables]:
            raise ValueError("Exported workbook sheet list differs")
        for table in tables:
            actual = list(
                workbook[table["name"]].iter_rows(
                    min_row=4, max_row=7, min_col=1, max_col=3, values_only=True
                )
            )
            for actual_row, expected_row in zip(actual, table["values"]):
                for actual_value, expected_value in zip(actual_row, expected_row):
                    if isinstance(expected_value, (float, int)):
                        require_close(
                            actual_value, expected_value, "saved XLSX numeric cell"
                        )
                    elif actual_value != expected_value:
                        raise ValueError("Saved XLSX header differs")
                    checked_cells += 1
            preview_path = root / "tmp/excel_previews" / f"{table['name']}.png"
            with Image.open(preview_path) as img:
                rgb = img.convert("RGB")
                if min(rgb.size) < 50 or max(ImageStat.Stat(rgb).var) < 1:
                    raise ValueError("Blank or truncated spreadsheet preview")
                previews.append({"sheet": table["name"], "size": list(rgb.size)})
    finally:
        workbook.close()
    verification = {
        "valid": True,
        "sheets": len(tables),
        "verified_cells": checked_cells,
        "sha256": sha256_file(path),
        "previews": previews,
    }
    write_json(root / "tests/excel_verification.json", verification)
    return verification


def final_checks(root):
    from PIL import Image, ImageStat

    source = read_json(root / "inputs/source.json")
    baseline_root = Path(source["directory"]).parents[1]
    protected = read_json(root / "inputs/protected_sources.json")
    before = read_json(root / "inputs/workspace_before.json")
    added = sorted(set(file_inventory(REPO)) - set(before))
    checks = {
        "baseline_unchanged": tree_hashes(baseline_root)
        == read_json(root / "inputs/baseline_before.json"),
        "protected_sources_unchanged": all(
            sha256_file(Path(p)) == digest for p, digest in protected.items()
        ),
        "new_noncode_files": [
            p for p in added if Path(p).suffix not in (".py", ".js", ".mjs")
        ],
        "cases": [],
        "charts": [],
    }
    for rate in RATES:
        for policy in POLICIES:
            directory = root / "runs" / rate_dir(rate) / policy
            audit = read_json(directory / "validation.json")
            summary = read_json(directory / "summary.json")
            if (
                not audit["valid"]
                or audit["completed_count"] != 128
                or audit["resolution_counts"] != {"720p": 32, "2k": 96}
                or audit["inflight_rank_changes"]
            ):
                raise ValueError("Final case audit failed")
            with (root / "analysis" / rate_dir(rate) / policy / "metrics.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                aggregate = next(
                    r for r in csv.DictReader(stream) if r["resolution"] == "all"
                )
            for key in ("mean", "p50", "p90", "p99", "slo5", "slo10"):
                require_close(aggregate[key], summary[key], "summary/trace metric")
            checks["cases"].append(
                {"rate": rate, "policy": policy, "queue_free": audit["queue_free_case"]}
            )
    for path in sorted((root / "analysis").glob("*.png")):
        with Image.open(path) as img:
            if min(img.size) < 100 or max(ImageStat.Stat(img.convert("RGB")).var) < 1:
                raise ValueError(f"Invalid chart: {path}")
            checks["charts"].append({"path": str(path), "size": list(img.size)})
    if len(checks["charts"]) != 12:
        raise ValueError("Expected twelve queue/backlog/completion/ownership charts")
    files = [Path(__file__), TEST_FILE, EXAMPLES / "export_ddit_low_load_summary.mjs"]
    checks["final_wrapper_code_sha256"] = {str(p): sha256_file(p) for p in files}
    for path in files[:2]:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    if importlib.util.find_spec("ruff") is not None:
        run_child(
            root,
            [
                sys.executable,
                "-B",
                "-m",
                "ruff",
                "check",
                "--no-cache",
                "--select",
                "E9,F",
                *map(str, files[:2]),
            ],
            time.strftime("static_%Y%m%d_%H%M%S"),
            60,
            child_environment(root),
        )
        checks["ruff"] = "passed"
    else:
        checks["ruff"] = "unavailable; AST compilation passed"
    if (
        not checks["baseline_unchanged"]
        or not checks["protected_sources_unchanged"]
        or checks["new_noncode_files"]
    ):
        raise ValueError("Final workspace/input integrity failed")
    write_json(root / "tests/final_checks.json", checks)
    return checks


def export_excel(root, env):
    bundle = Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies"
    node = bundle / "node/bin/node.exe"
    if not node.is_file():
        node = bundle / "node/bin/node"
    marker = (
        Path.home()
        / ".codex/plugins/cache/openai-primary-runtime/spreadsheets/26.909.22227/skills/spreadsheets/container_tools/mark_artifact_operation_started.mjs"
    )
    if not node.is_file() or not marker.is_file():
        raise RuntimeError(
            "Bundled spreadsheet exporter unavailable; CSV summaries retained"
        )
    marker_status = root / "tmp/excel_marker_status.json"
    if not marker_status.is_file() or read_json(marker_status)["returncode"] != 0:
        run_child(
            root,
            [
                str(node),
                str(marker),
                "--operation-kind",
                "create",
                "--expected-output-count",
                "1",
                "--output-format",
                "xlsx",
            ],
            "excel_marker",
            30,
            env,
        )
    staged = root / "tmp/export_summary.mjs"
    shutil.copyfile(EXAMPLES / "export_ddit_low_load_summary.mjs", staged)
    label = (
        "excel"
        if not (root / "tmp/excel.log").exists()
        else time.strftime("excel_retry_%Y%m%d_%H%M%S")
    )
    destination = root / "summary.xlsx"
    before_mtime = destination.stat().st_mtime_ns if destination.exists() else None
    exported = run_child(
        root,
        [str(node), str(staged), str(root), str(bundle)],
        label,
        300,
        env,
        allow_failure=True,
    )
    if not destination.is_file() or destination.stat().st_mtime_ns == before_mtime:
        raise RuntimeError(
            "Exporter did not produce a fresh workbook; CSV summaries retained"
        )
    verify_excel(root)
    return {
        "status": "completed"
        if exported["returncode"] == 0
        else "completed_with_exporter_exit_warning",
        "exporter_returncode": exported["returncode"],
        "log": exported["log"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--source-rate", default="0.2")
    parser.add_argument("--rates", default=",".join(RATES))
    parser.add_argument("--profile-path", type=Path, default=PROFILE)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument(
        "--_stage",
        choices=("tests", "case", "analysis", "excel", "verify_excel", "finalize"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--_policy", choices=POLICIES, help=argparse.SUPPRESS)
    parser.add_argument("--_rate", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._stage:
        root = args.out_dir.resolve()
        if args._stage == "tests":
            run_tests(root)
        elif args._stage == "case":
            run_case(root, args._rate, args._policy)
        elif args._stage == "finalize":
            run_child(
                root,
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    str(Path(__file__).resolve()),
                    "--_stage",
                    "tests",
                    "--out-dir",
                    str(root),
                ],
                time.strftime("final_tests_%Y%m%d_%H%M%S"),
                300,
                child_environment(root),
            )
            final_checks(root)
        elif args._stage in ("excel", "verify_excel"):
            status = read_json(root / "status.json")
            if status["status"] != "completed" or len(status["completed_cases"]) != 6:
                raise ValueError(
                    "Excel-only recovery requires six validated completed cases"
                )
            if args._stage == "excel":
                exported = export_excel(root, child_environment(root))
            else:
                verify_excel(root)
                exported = {
                    "status": "completed_with_exporter_exit_warning",
                    "verification_only": True,
                }
            status.setdefault("export_history", []).append(
                {
                    "previous_status": status.get("excel_status"),
                    "previous_error": status.pop("excel_error", None),
                    "recovered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            status["excel_status"] = exported["status"]
            status["excel_details"] = exported
            write_json(root / "status.json", status)
        else:
            analyze(root, args.rates.split(","))
        return 0
    if args.baseline_root is None:
        parser.error("--baseline-root is required")
    rates = tuple(str(float(r)) for r in args.rates.split(","))
    if rates != RATES:
        parser.error("This experiment is locked to --rates 0.02,0.04,0.06")
    if str(float(args.source_rate)) != "0.2":
        parser.error("This experiment replays the agreed --source-rate 0.2")
    for module in ("networkx", "PIL"):
        if importlib.util.find_spec(module) is None:
            parser.error(f"Missing CPU dependency: {module}; no experiment started")
    source = load_case(
        args.baseline_root,
        args.source_rate,
        DDiTProfile.load(args.profile_path, "z-image"),
    )
    if DDiTProfile.load(args.profile_path, "z-image").dit_step_num != 50:
        parser.error("Expected 50 DiT steps")
    output = args.out_dir or Path.home() / "Desktop" / time.strftime(
        "tetriserve_low_load_%Y%m%d_%H%M%S"
    )
    inventory = file_inventory(REPO)
    baseline_hashes = tree_hashes(args.baseline_root)
    protected_paths = [
        EXAMPLES / "ddit_mock_simulator.py",
        args.profile_path.resolve(),
        *sorted((EXAMPLES / "tetriserve_mock").glob("*")),
    ]
    protected = {str(p): sha256_file(p) for p in protected_paths if p.is_file()}
    root = reserve_root(output, args.baseline_root)
    for name in ("tests", "inputs", "runs", "analysis", "tmp"):
        (root / name).mkdir()
    write_json(
        root / "inputs/source.json",
        {
            "directory": str(source.directory),
            "rate": source.rate,
            "hashes": source.hashes,
            "arrivals": [asdict(a) for a in source.arrivals],
            "workload_sha256": source.workload_hash,
        },
    )
    shutil.copyfile(args.profile_path, root / "inputs/profile.json")
    for rate in rates:
        replay = retime(source, rate)
        write_json(
            root / "inputs" / f"{rate_dir(rate)}.json",
            {
                "rate": rate,
                "workload_sha256": replay.workload_hash,
                "arrivals": [asdict(a) for a in replay.arrivals],
            },
        )
    write_json(root / "inputs/workspace_before.json", inventory)
    write_json(root / "inputs/baseline_before.json", baseline_hashes)
    write_json(root / "inputs/protected_sources.json", protected)
    env = child_environment(root)
    python = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve())]
    status = {
        "status": "running",
        "rates": rates,
        "policies": POLICIES,
        "completed_cases": [],
        "limitations": LIMITATIONS,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(root / "status.json", status)
    try:
        run_child(
            root,
            python + ["--_stage", "tests", "--out-dir", str(root)],
            "tests",
            300,
            env,
        )
        for rate in rates:
            for policy in POLICIES:
                run_child(
                    root,
                    python
                    + [
                        "--_stage",
                        "case",
                        "--_rate",
                        rate,
                        "--_policy",
                        policy,
                        "--out-dir",
                        str(root),
                    ],
                    f"{rate_dir(rate)}_{policy}",
                    600,
                    env,
                )
                status["completed_cases"].append([rate, policy])
                write_json(root / "status.json", status)
        run_child(
            root,
            python
            + [
                "--_stage",
                "analysis",
                "--rates",
                ",".join(rates),
                "--out-dir",
                str(root),
            ],
            "analysis",
            300,
            env,
        )
        status["status"] = "completed"
        try:
            exported = export_excel(root, env)
            status["excel_status"] = exported["status"]
            status["excel_details"] = exported
        except Exception as error:
            status.update(excel_status="failed_csv_preserved", excel_error=repr(error))
        final_checks(root)
    except Exception as error:
        status.update(
            status="failed", error=repr(error), traceback=traceback.format_exc()
        )
    finally:
        added = sorted(set(file_inventory(REPO)) - set(inventory))
        noncode = [p for p in added if Path(p).suffix not in (".py", ".js", ".mjs")]
        checks = {
            "baseline_unchanged": baseline_hashes == tree_hashes(args.baseline_root),
            "protected_sources_unchanged": all(
                sha256_file(Path(p)) == digest for p, digest in protected.items()
            ),
            "new_workspace_files": added,
            "new_noncode_files": noncode,
        }
        status["integrity"] = checks
        if (
            noncode
            or not checks["baseline_unchanged"]
            or not checks["protected_sources_unchanged"]
        ):
            status.update(
                status="failed",
                integrity_error="Input/source/workspace integrity failed",
            )
        write_json(root / "integrity.json", checks)
        write_json(root / "status.json", status)
    print(json.dumps({"output": str(root), **status}, indent=2), flush=True)
    return 0 if status["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
