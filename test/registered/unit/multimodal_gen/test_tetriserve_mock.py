"""CPU-only regression tests. Not run as part of the code-delivery stage."""

import ast
import hashlib
import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="stage-a-cpu-only")

ROOT = Path(__file__).resolve().parents[4]
EXAMPLES = ROOT / "examples" / "multimodal_gen"
sys.path.insert(0, str(EXAMPLES))

from ddit_mock_simulator import DDiTProfile, SimRequest, SimulationConfig
from tetriserve_mock.policy import (
    Dispatch,
    ProfileEstimator,
    ReadyTracker,
    SchedulingError,
    TetriServePlanner,
    policy_request,
    validate_profile,
)
from tetriserve_mock.replay import (
    Arrival,
    ReplayCase,
    load_case,
    reserve_output,
    verify_unchanged,
)
from tetriserve_mock.simulator import TetriServeMockSimulator
from tetriserve_mock.upstream import SIM_TIME, UpstreamPlanner


def tiny_profile(steps=6):
    return DDiTProfile(
        "z-image",
        {"720p": 4, "2k": 8},
        {"720p": 1, "2k": 1},
        {
            "720p": {1: 4.0, 2: 2.5, 4: 1.5, 8: 1.0},
            "2k": {1: 8.0, 2: 5.0, 4: 3.0, 8: 2.0},
        },
        {
            "720p": {1: 0.5, 2: 0.6, 4: 0.7, 8: 0.8},
            "2k": {1: 1.0, 2: 1.1, 4: 1.2, 8: 1.3},
        },
        {"720p": 0.1, "2k": 0.2},
        steps,
    )


def request(name="request", resolution="720p", steps=6, arrival=0.0):
    return SimRequest(name, resolution, arrival, steps, phase="dit_waiting", node_id=0)


def fake_replay(arrivals):
    return ReplayCase(Path("unused"), "burst", tuple(arrivals), {}, [], {}, {})


def write_baseline_fixture(root, profile):
    import csv

    directory = root / "rr_burst" / "naive_greedy"
    directory.mkdir(parents=True)
    summary = {
        "num_nodes": 2,
        "gpus_per_node": 8,
        "te_resource_mode": "lane",
        "num_requests": 2,
        "completed_count": 2,
        "policy": "naive_greedy",
        "rate": "burst",
        "model_id": "z-image",
    }
    (directory / "summary.json").write_text(json.dumps(summary))
    records, rows = [], []
    for name, resolution in (("z", "720p"), ("a", "2k")):
        records.append(
            {
                "event": "arrival",
                "request_id": name,
                "resolution": resolution,
                "time": 0,
            }
        )
        for step in range(profile.dit_step_num):
            records.append(
                {
                    "event": "dit_step_start",
                    "request_id": name,
                    "resolution": resolution,
                    "step": step,
                    "k": 1,
                    "duration_s": profile.per_step_time(resolution, 1),
                }
            )
        rows.append(
            {
                "request_id": name,
                "resolution": resolution,
                "steps": profile.dit_step_num,
                "vae_end": 100,
                "add_time": 0,
            }
        )
    (directory / "ddit_op_trace.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records)
    )
    (directory / "ddit_rank_switch.jsonl").write_text("")
    with (directory / "ddit_lifecycle.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return directory


class TestTetriServeSourceParity(CustomTestCase):
    def test_extracted_methods_match_fingerprints(self):
        source_path = EXAMPLES / "tetriserve_mock" / "upstream.py"
        source = source_path.read_text(encoding="utf-8")
        fingerprints = json.loads(
            source_path.with_name("upstream_methods.json").read_text()
        )
        cls = next(
            node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)
        )
        methods = {
            node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)
        }
        for name, expected in fingerprints["method_sha256"].items():
            snippet = ast.get_source_segment(source, methods[name])
            self.assertEqual(
                hashlib.sha256(snippet.encode()).hexdigest(), expected, name
            )

    def test_fixed_inputs_match_uninstrumented_author_planner(self):
        profile = tiny_profile()
        for free in ([0], [0, 3], [0, 2, 4, 6], list(range(8))):
            for now in (0.0, 40.0, 200.0):
                reqs = [request("first"), request("second", "2k")]
                with self.subTest(free=free, now=now):
                    reference = UpstreamPlanner(ProfileEstimator(profile))
                    reference.ranks = list(free)
                    reference.request_tracker = ReadyTracker(
                        [policy_request(r, profile) for r in reqs]
                    )
                    token = SIM_TIME.set(now)
                    try:
                        blocks = reference.dyn_slo_schedule_global()
                    finally:
                        SIM_TIME.reset(token)
                    expected = [
                        Dispatch(
                            b.requests[0].req_ids[0],
                            tuple(b.requests[0].parallel_ranks),
                            b.requests[0].end_step - b.requests[0].start_step,
                        )
                        for b in blocks
                    ]
                    planner = TetriServePlanner(profile)
                    self.assertEqual(planner.plan(now, free, reqs), expected)

    def test_ddl_fallback_and_tie_break(self):
        planner = TetriServePlanner(tiny_profile())
        hours, shape, duration = planner.get_optimal_shape_python(
            "x", 8, 2, -1, 4, 2.5, 1.5, 1
        )
        self.assertEqual(shape, [(8, 2)])
        self.assertEqual(duration, 2)
        self.assertEqual(hours, 16 / 3600)
        # 1*4 == 2*2 == 4*1 GPU-seconds; source iteration keeps the first equal optimum.
        self.assertEqual(
            planner.get_optimal_shape_python("x", 8, 1, 100, 4, 2, 1, 1)[1], [(4, 1)]
        )

    def test_planning_round_and_dispatched_block_are_distinct(self):
        planner = TetriServePlanner(tiny_profile())
        for res, round_steps, block_steps, pixels in (
            ("720p", 20, 10, 720 * 1280),
            ("2k", 2, 4, 1152 * 2048),
        ):
            reqs = [policy_request(request(resolution=res), planner.profile)]
            self.assertEqual(
                planner._calculate_round_duration([[6, 0, 0, 0]], reqs),
                round_steps * planner.profile.per_step_time(res, 1),
            )
            self.assertEqual(planner._get_step_granularity(pixels), block_steps)

    def test_bubble_does_not_upgrade_four_to_eight(self):
        planner = TetriServePlanner(tiny_profile())
        reqs = [policy_request(request(), planner.profile)]
        combos = [(0, (0, 1, 2, 3), 2, 3.0)]
        used, result = planner._scale_up_ranks_to_fill_bubble(
            combos, [[0, 0, 6, 0]], reqs, 4, 8
        )
        self.assertEqual(used, 4)
        self.assertEqual(result, combos)

    def test_candidate_count_is_free_gpu_count_and_order_is_not_edf(self):
        planner = TetriServePlanner(tiny_profile())
        reqs = [request("first", arrival=10), request("second", arrival=0)]
        planner.plan(10, [7], reqs)
        self.assertEqual(
            [r["request_id"] for r in planner.trace["candidates"]], ["first"]
        )

    def test_invalid_source_plan_is_not_silently_replaced(self):
        planner = TetriServePlanner(tiny_profile())
        with patch.object(planner, "dyn_slo_schedule_global", return_value=[]):
            with self.assertRaises(SchedulingError):
                planner.plan(0, [0], [request()])

    def test_incomplete_profile_is_rejected(self):
        profile = tiny_profile()
        del profile.dit_step_times["720p"][2]
        with self.assertRaises(ValueError):
            validate_profile(profile, ["720p"])


class TestTetriServeLifecycle(CustomTestCase):
    def make_sim(self, arrivals, profile=None):
        profile = profile or tiny_profile()
        config = SimulationConfig(
            "unused", num_requests=len(arrivals), policy="naive_greedy", rate="burst"
        )
        with patch.object(DDiTProfile, "load", return_value=profile):
            return TetriServeMockSimulator(config, fake_replay(arrivals))

    def test_trace_order_and_determinism(self):
        arrivals = [
            Arrival("z", "720p", 0),
            Arrival("a", "2k", 0),
            Arrival("m", "720p", 0),
        ]
        result1 = self.make_sim(arrivals).run()
        result2 = self.make_sim(arrivals).run()
        self.assertEqual(result1, result2)
        self.assertEqual(
            [r["request_id"] for r in result1["op_trace"] if r["event"] == "arrival"],
            ["z", "a", "m"],
        )
        self.assertEqual(result1["summary"]["completed_count"], 3)
        for row in result1["lifecycle"]:
            self.assertEqual(row["steps"], 6)
            self.assertEqual(row["final_dit_k"], row["vae_k"])
            self.assertEqual(
                row["slo10_met"], int(row["total_latency_s"] <= 10 * row["unit_slo_s"])
            )

    def test_final_block_holds_ranks_until_vae_completion(self):
        sim = self.make_sim([Arrival("x", "720p", 0)], tiny_profile(1))
        req = sim.requests[0]
        req.node_id, req.phase = 0, "dit_waiting"
        sim.nodes[0].dit_waiting.append("x")
        req.times.update(text_start=0, text_end=0.1)
        sim._start_block(0.1, Dispatch("x", (0, 1), 1))
        with self.assertRaises(SchedulingError):
            sim._start_block(0.2, Dispatch("x", (2, 3), 1))
        sim._block_done(2.6, req)
        self.assertEqual(req.phase, "vae")
        self.assertEqual(sim.nodes[0].owned_ranks("x"), (0, 1))
        sim._vae_done(3.2, req)
        self.assertFalse(sim.nodes[0].owned_ranks("x"))

    def test_node_binding_rejects_cross_node_dispatch(self):
        sim = self.make_sim([Arrival("x", "720p", 0)])
        req = sim.requests[0]
        req.node_id, req.phase = 1, "dit_waiting"
        sim.nodes[1].dit_waiting.append("x")
        with self.assertRaises(SchedulingError):
            sim._start_block(0, Dispatch("x", (0,), 1))

    def test_async_blocks_do_not_wait_for_global_round(self):
        sim = self.make_sim([Arrival("short", "720p", 0), Arrival("long", "2k", 0)])
        for req in sim.requests:
            req.node_id, req.phase = 0, "dit_waiting"
            sim.nodes[0].dit_waiting.append(req.request_id)
            sim.tracker_order[0].append(req.request_id)
            req.times.update(text_start=0, text_end=0)
        sim._start_block(0, Dispatch("short", (0,), 1))
        sim._start_block(0, Dispatch("long", (1,), 2))
        sim._block_done(4, sim._request("short"))
        sim._schedule_until_idle(4)
        self.assertIn("short", sim.blocks)
        self.assertEqual(sim.blocks["long"].ranks, (1,))
        self.assertEqual(sim.blocks["long"].end, 16)

    def test_failure_writes_diagnostic_not_success(self):
        sim = self.make_sim([Arrival("x", "720p", 0)])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sim.write_failure(path, SchedulingError("fixture"))
            self.assertEqual(
                json.loads((path / "failure.json").read_text())["status"], "failed"
            )
            self.assertFalse((path / "summary.json").exists())


class TestTetriServeOutputSafety(CustomTestCase):
    def test_replay_uses_arrival_order_and_detects_cost_mismatch(self):
        profile = tiny_profile()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = write_baseline_fixture(root, profile)
            case = load_case(root, "burst", profile, expected_count=2)
            self.assertEqual([a.request_id for a in case.arrivals], ["z", "a"])
            self.assertTrue(case.workload_hash)
            verify_unchanged(case)
            trace = directory / "ddit_op_trace.jsonl"
            records = [json.loads(line) for line in trace.read_text().splitlines()]
            records[1]["duration_s"] += 1
            trace.write_text("\n".join(json.dumps(r) for r in records))
            with self.assertRaises(ValueError):
                load_case(root, "burst", profile, expected_count=2)

    def test_comparison_has_no_legacy_simulation_call(self):
        # Guard the comparison entry point against accidentally using the old sweep.
        source = (EXAMPLES / "run_ddit_tetriserve_comparison.py").read_text(
            encoding="utf-8"
        )
        calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)]
        names = [n.func.id for n in calls if isinstance(n.func, ast.Name)]
        self.assertNotIn("run_simulation", names)
        self.assertIn("execute_case", names)

    def test_existing_and_baseline_directories_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "baseline"
            base.mkdir()
            with self.assertRaises(ValueError):
                reserve_output(base / "new_case", base)
            out = reserve_output(Path(tmp) / "out", base)
            with self.assertRaises(FileExistsError):
                reserve_output(out, base)

    def test_baseline_mutation_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "summary.json").write_text("changed")
            case = replace(
                fake_replay([]), directory=root, hashes={"summary.json": "incorrect"}
            )
            with self.assertRaises(RuntimeError):
                verify_unchanged(case)


class TestTetriServeTraceAccounting(CustomTestCase):
    def test_zero_wait_and_simultaneous_arrivals(self):
        from analyze_ddit_tetriserve_comparison import Interval, sweep, window_metrics

        spans = [
            Interval(0, 4, "backlog"),
            Interval(0, 2, "backlog"),
            Interval(0, 0, "wait_te"),
            Interval(0, 4, "ownership", 8),
        ]
        series = sweep(spans, 4)
        metrics = window_metrics(series, 0, 4)
        self.assertEqual(metrics["avg_queue"], 0)
        self.assertEqual(metrics["avg_backlog"], 1.5)
        self.assertEqual(metrics["max_backlog"], 2)

    def test_block_pause_and_no_double_counting(self):
        from analyze_ddit_tetriserve_comparison import merged_services

        records = [
            {"event": "dit_block_start", "time": 0, "duration_s": 2},
            {"event": "dit_step_start", "step": 0, "time": 0, "duration_s": 1},
            {"event": "dit_step_start", "step": 1, "time": 1, "duration_s": 1},
            {"event": "dit_step_start", "step": 2, "time": 5, "duration_s": 1},
        ]
        starts, spans = merged_services(records)
        self.assertEqual(len(starts), 3)
        self.assertEqual(spans, [(0, 2), (5, 6)])
        self.assertEqual(spans[1][0] - spans[0][1], 3)

    def test_service_crosses_last_arrival_boundary(self):
        from analyze_ddit_tetriserve_comparison import Interval, integral

        spans = [Interval(2, 8, "dit"), Interval(2, 8, "ownership", 4)]
        self.assertEqual(integral(spans, "dit", 0, 5), 3)
        self.assertEqual(integral(spans, "dit", 5, 8), 3)
        self.assertEqual(integral(spans, "ownership", 0, 5), 12)
        self.assertEqual(integral(spans, "ownership", 5, 8), 12)

    def test_burst_has_no_arrival_window(self):
        from analyze_ddit_tetriserve_comparison import Interval, sweep, window_metrics

        series = sweep([Interval(0, 3, "wait_te"), Interval(0, 6, "backlog")], 6)
        self.assertIsNone(window_metrics(series, 0, 0)["avg_queue"])
        self.assertEqual(window_metrics(series, 0, 6)["avg_queue"], 0.5)
        self.assertEqual(window_metrics(series, 0, 6)["nonempty_fraction_queue"], 0.5)

    def test_simultaneous_release_acquire_is_not_overlap(self):
        from analyze_ddit_tetriserve_comparison import Interval, sweep, window_metrics

        spans = [Interval(0, 2, "ownership", 16), Interval(2, 4, "ownership", 16)]
        self.assertEqual(window_metrics(sweep(spans, 4), 0, 4)["max_ownership"], 16)
        spans.append(Interval(1, 3, "ownership"))
        with self.assertRaises(ValueError):
            sweep(spans, 4)

    def test_billed_and_reserved_gpu_seconds_are_distinct(self):
        from analyze_ddit_tetriserve_comparison import Interval, integral

        spans = [
            Interval(0, 2, "billed_dit", 1),
            Interval(0, 1, "ownership", 1),
            Interval(1, 2, "ownership", 2),
        ]
        self.assertEqual(integral(spans, "billed_dit", 0, 2), 2)
        self.assertEqual(integral(spans, "ownership", 0, 2), 3)


if __name__ == "__main__":
    unittest.main()
