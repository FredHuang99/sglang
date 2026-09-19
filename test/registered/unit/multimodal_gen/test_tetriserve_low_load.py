"""CPU replay/audit tests; test artifacts use the caller's external temp directory."""

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

EXAMPLES = Path(__file__).resolve().parents[4] / "examples/multimodal_gen"
sys.path.insert(0, str(EXAMPLES))

from ddit_mock_simulator import DDiTMockSimulator, DDiTProfile
from run_ddit_tetriserve_low_load import (
    EPS,
    POLICIES,
    PROFILE,
    HungryReplaySimulator,
    assert_disjoint,
    audit_result,
    make_simulator,
    reserve_root,
    retime,
    run_child,
    wait_classification,
    write_json,
)
from tetriserve_mock.replay import Arrival, ReplayCase

register_cpu_ci(est_time=60, suite="stage-a-test-1")


def replay(arrivals):
    return ReplayCase(Path("unused-source"), "0.2", tuple(arrivals), {}, [], {}, {})


class TestLowLoadReplay(CustomTestCase):
    def test_retime_preserves_ids_resolution_and_order(self):
        source = replay([Arrival("z", "2k", 0), Arrival("a", "720p", 5)])
        for rate in ("0.02", "0.04", "0.06"):
            changed = retime(source, rate)
            self.assertEqual([a.request_id for a in changed.arrivals], ["z", "a"])
            self.assertEqual([a.resolution for a in changed.arrivals], ["2k", "720p"])
            self.assertEqual(changed.arrivals[1].time, 1 / float(rate))
            self.assertNotEqual(changed.workload_hash, source.workload_hash)
        self.assertEqual(source.arrivals[1].time, 5)

    def test_historical_execution_is_not_replayed(self):
        source = replay([Arrival("z", "2k", 0)])
        source.summary = {"p50": -1}
        source.lifecycle = [{"node_id": 77}]
        source.dit_compute = {"z": -10}
        changed = retime(source, "0.02")
        self.assertEqual(changed.summary, {})
        self.assertEqual(changed.lifecycle, [])
        self.assertEqual(changed.dit_compute, {})
        self.assertEqual(source.lifecycle, [{"node_id": 77}])

    def test_invalid_rates_rejected(self):
        for rate in ("0", "-1", "nan", "inf", "burst"):
            with self.assertRaises(ValueError):
                retime(replay([]), rate)

    def test_hungry_scheduler_methods_are_inherited(self):
        for name in (
            "_schedule_scale_up",
            "_schedule_te",
            "_schedule_dit_steps",
            "_transition_to_vae",
            "_process_event",
            "run",
        ):
            self.assertIs(
                getattr(HungryReplaySimulator, name), getattr(DDiTMockSimulator, name)
            )

    def test_output_directory_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, source = base / "repo", base / "source"
            repo.mkdir()
            source.mkdir()
            for bad in (repo, repo / "runs", source, source / "runs", base):
                with self.assertRaises(ValueError):
                    reserve_root(bad, source, repo)
            output = reserve_root(base / "external", source, repo)
            with self.assertRaises(FileExistsError):
                reserve_root(output, source, repo)

    def test_timeout_preserves_diagnostic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tmp").mkdir()
            with self.assertRaisesRegex(RuntimeError, "timed failed"):
                run_child(
                    root,
                    [sys.executable, "-B", "-c", "import time; time.sleep(5)"],
                    "timed",
                    0.05,
                    os.environ.copy(),
                )
            status = json.loads((root / "tmp/timed_status.json").read_text())
            self.assertEqual(status["returncode"], 124)
            self.assertTrue((root / "tmp/timed.log").exists())


class TestLowLoadAccounting(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = DDiTProfile.load(PROFILE, "z-image")
        cls.results = {}
        evidence = []
        for resolution in ("720p", "2k"):
            source = retime(replay([Arrival("isolation", resolution, 0)]), "0.02")
            for policy in POLICIES:
                simulator = make_simulator(source, PROFILE, policy, Path("unused"))
                result = simulator.run()
                cls.results[(resolution, policy)] = (source, result)
                checked = audit_result(result, source, cls.profile, policy)
                starts = [
                    r for r in result["op_trace"] if r["event"] == "dit_step_start"
                ]
                evidence.append(
                    {
                        "resolution": resolution,
                        "policy": policy,
                        "latency_s": result["lifecycle"][0]["total_latency_s"],
                        "dit_counts": sorted({s["k"] for s in starts}),
                        "vae_k": result["lifecycle"][0]["vae_k"],
                        "queue_free": checked["queue_free_case"],
                    }
                )
        if os.environ.get("DDIT_LOW_LOAD_OUTPUT"):
            write_json(
                Path(os.environ["DDIT_LOW_LOAD_OUTPUT"]) / "tests/isolation.json",
                evidence,
            )

    def test_isolation_matches_observed_allocation_cost(self):
        for (res, policy), (source, result) in self.results.items():
            row = result["lifecycle"][0]
            starts = [r for r in result["op_trace"] if r["event"] == "dit_step_start"]
            cost = (
                self.profile.text_time(res)
                + sum(self.profile.per_step_time(res, r["k"]) for r in starts)
                + self.profile.vae_time(res, row["vae_k"])
            )
            self.assertAlmostEqual(row["total_latency_s"], cost, places=7)
            self.assertTrue(
                audit_result(result, source, self.profile, policy)["queue_free_case"]
            )

    def test_deadline_moves_with_arrival(self):
        from tetriserve_mock.policy import TetriServePlanner

        source = replay([Arrival("shift", "2k", 123)])
        sim = make_simulator(source, PROFILE, "tetriserve", Path("unused"))
        planner = TetriServePlanner(self.profile)
        req = sim.requests[0]
        # Check the actual planner trace, not a duplicate deadline formula in the runner.
        planner.plan(124, tuple(range(8)), [req])
        text = json.dumps(planner.trace)
        self.assertTrue(text)
        self.assertEqual(req.arrival_time, 123)
        self.assertAlmostEqual(
            planner.trace["candidates"][0]["remaining_deadline_s"],
            10 * self.profile.unit_slo("2k") - 1,
            places=7,
        )

    def test_two_simultaneous_requests_are_node_local_and_deterministic(self):
        source = replay([Arrival("z", "2k", 0), Arrival("a", "720p", 0)])
        for policy in POLICIES:
            first = make_simulator(source, PROFILE, policy, Path("unused")).run()
            second = make_simulator(source, PROFILE, policy, Path("unused")).run()
            self.assertEqual(first, second)
            audit_result(first, source, self.profile, policy)
            self.assertEqual({r["node_id"] for r in first["lifecycle"]}, {0, 1})

    def test_missing_step_rejected(self):
        source, original = self.results[("720p", "hungry_first")]
        result = copy.deepcopy(original)
        result["op_trace"].remove(
            next(r for r in result["op_trace"] if r["event"] == "dit_step_start")
        )
        with self.assertRaisesRegex(ValueError, "Missing or duplicate executed step"):
            audit_result(result, source, self.profile, "hungry_first")

    def test_inflight_same_count_rank_change_rejected(self):
        source, original = self.results[("720p", "hungry_first")]
        result = copy.deepcopy(original)
        start = next(r for r in result["op_trace"] if r["event"] == "dit_step_start")
        change = copy.deepcopy(result["rank_switch"][0])
        change.update(
            time=start["time"] + start["duration_s"] / 2,
            old_ranks=start["ranks"],
            new_ranks=list(reversed(start["ranks"])),
        )
        result["rank_switch"].append(change)
        with self.assertRaisesRegex(ValueError, "In-flight rank change"):
            audit_result(result, source, self.profile, "hungry_first")

    def test_cross_node_text_event_rejected(self):
        source, original = self.results[("720p", "hungry_first")]
        result = copy.deepcopy(original)
        next(r for r in result["op_trace"] if r["event"] == "text_encoder_start")[
            "node_id"
        ] = 1
        with self.assertRaisesRegex(ValueError, "moved between nodes"):
            audit_result(result, source, self.profile, "hungry_first")

    def test_positive_wait_cannot_be_cancelled_by_negative_residual(self):
        row = dict(wait_te=1.2 * EPS, wait_dit=-0.5 * EPS, pause=0, wait_vae=0)
        self.assertFalse(wait_classification(row)["queue_free"])
        row["wait_dit"] = -2 * EPS
        with self.assertRaises(ValueError):
            wait_classification(row)

    def test_block_pause_is_waiting(self):
        row = dict(wait_te=0, wait_dit=0, pause=0.25, wait_vae=0)
        checked = wait_classification(row)
        self.assertFalse(checked["queue_free"])
        self.assertEqual(checked["wait_nonnegative_s"], 0.25)

    def test_disjoint_boundary_and_overlap(self):
        assert_disjoint([(0, 0, 1, "a"), (0, 1, 2, "b")], "test")
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            assert_disjoint([(0, 0, 1.1, "a"), (0, 1, 2, "b")], "test")
