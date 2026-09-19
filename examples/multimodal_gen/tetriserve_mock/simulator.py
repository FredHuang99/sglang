"""Block-event execution with unchanged legacy TE, routing, VAE and metrics."""

from __future__ import annotations

import json
import math
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ddit_mock_simulator import (
    DDiTMockSimulator,
    SimRequest,
    SimulationConfig,
    _write_jsonl,
    write_outputs,
)

from .policy import (
    POLICY,
    UPSTREAM_COMMIT,
    Dispatch,
    SchedulingError,
    TetriServePlanner,
    validate_profile,
)
from .replay import LIMITATIONS, ReplayCase, sha256_file, verify_unchanged, wait_metrics


@dataclass(frozen=True)
class RunningBlock:
    start: float
    end: float
    start_step: int
    steps: int
    ranks: tuple[int, ...]
    step_time: float


class TetriServeMockSimulator(DDiTMockSimulator):
    def __init__(self, config: SimulationConfig, replay: ReplayCase):
        if (
            config.num_nodes != 2
            or config.gpus_per_node != 8
            or config.te_resource_mode != "lane"
        ):
            raise ValueError(
                "This comparison requires two eight-GPU nodes and TE lane mode"
            )
        self.replay = replay
        # Initialize the legacy common backend with its supported greedy routing policy.
        # All DiT scheduling hooks below are replaced, never its old scale-up path.
        super().__init__(replace(config, policy="naive_greedy"))
        self.config = replace(config, policy=POLICY)
        validate_profile(self.profile, {a.resolution for a in replay.arrivals})
        self.planners = [TetriServePlanner(self.profile) for _ in self.nodes]
        self.blocks: dict[str, RunningBlock] = {}
        self.tracker_order = [[] for _ in self.nodes]
        self.decision_records = []
        self.compute = Counter()
        self.pause_wait = Counter()
        self.previous_block_end = {}
        self.block_count = Counter()
        self.now = 0.0

    def _build_workload(self):
        return [
            SimRequest(
                request_id=a.request_id,
                resolution=a.resolution,
                arrival_time=a.time,
                total_steps=self.profile.dit_step_num,
                arrival_index=index,
                times={"add_time": a.time},
                phase="pending_te",
            )
            for index, a in enumerate(self.replay.arrivals)
        ]

    def _te_done(self, now, req):
        super()._te_done(now, req)
        self.tracker_order[req.node_id].append(req.request_id)

    def _schedule_until_idle(self, now):
        self.now = now
        for node, planner in zip(self.nodes, self.planners):
            free = node.free_ranks(te_resource_mode="lane")
            ready = [
                self._request(request_id)
                for request_id in self.tracker_order[node.node_id]
                if self._request(request_id).phase == "dit_waiting"
            ]
            if not free or not ready:
                continue
            try:
                dispatches = planner.plan(now, free, ready)
            finally:
                self.decision_records.append(
                    {"node_id": node.node_id, **deepcopy(planner.trace)}
                )
            for dispatch in dispatches:
                self._start_block(now, dispatch)
        # Deliberately retain the old ordering: allocate DiT first, then admit TE.
        # One author planning call per node per event batch, not a synthetic round loop.
        self._schedule_te(now)
        self._check_ownership()

    def _start_block(self, now: float, dispatch: Dispatch):
        req = self._request(dispatch.request_id)
        node = self._node(req.node_id)
        if req.phase != "dit_waiting" or req.request_id in self.blocks:
            raise SchedulingError("Cannot dispatch an active/non-ready request")
        if not set(dispatch.ranks) <= set(node.free_ranks(te_resource_mode="lane")):
            raise SchedulingError(
                "Dispatch crosses its node or overlaps an occupied rank"
            )
        if not 0 < dispatch.steps <= req.total_steps - req.cur_step:
            raise SchedulingError("Invalid block step count")
        if req.request_id in self.previous_block_end:
            self.pause_wait[req.request_id] += (
                now - self.previous_block_end[req.request_id]
            )
        req.times.setdefault("dit_start", now)
        node.dit_waiting.remove(req.request_id)
        self._assign_ranks(req, dispatch.ranks, now, "tetriserve_block_dispatch")
        step_time = self.profile.dit_step_times[req.resolution][len(dispatch.ranks)]
        duration = dispatch.steps * step_time
        block = RunningBlock(
            now, now + duration, req.cur_step, dispatch.steps, req.ranks, step_time
        )
        self.blocks[req.request_id] = block
        self.block_count[req.request_id] += 1
        self.op_trace_records.append(
            {
                "time": now,
                "event": "dit_block_start",
                "request_id": req.request_id,
                "resolution": req.resolution,
                "node_id": req.node_id,
                "ranks": list(req.ranks),
                "k": len(req.ranks),
                "start_step": req.cur_step,
                "end_step": req.cur_step + dispatch.steps,
                "duration_s": duration,
            }
        )
        self._push_event(block.end, "dit_block_done", req.request_id)

    def _block_done(self, now, req):
        block = self.blocks.pop(req.request_id)
        if req.ranks != block.ranks or req.cur_step != block.start_step:
            raise SchedulingError("Request/ranks mutated during an executing block")
        if not math.isclose(now, block.end, rel_tol=0, abs_tol=1e-9):
            raise SchedulingError("Unexpected block completion time")
        # Emit equivalent per-step evidence for completed work, without waking the
        # scheduler at internal step boundaries. Sort these records on export.
        for offset in range(block.steps):
            step = block.start_step + offset
            common = {
                "request_id": req.request_id,
                "resolution": req.resolution,
                "node_id": req.node_id,
                "ranks": list(block.ranks),
                "k": len(block.ranks),
                "step": step,
                "trace_origin": "completed_block",
            }
            self.op_trace_records.append(
                {
                    **common,
                    "event": "dit_step_start",
                    "time": block.start + offset * block.step_time,
                    "duration_s": block.step_time,
                }
            )
            self.op_trace_records.append(
                {
                    **common,
                    "event": "dit_step_done",
                    "cur_step": step + 1,
                    "time": block.end
                    if offset + 1 == block.steps
                    else block.start + (offset + 1) * block.step_time,
                }
            )
        req.cur_step += block.steps
        self.compute[req.request_id] += block.steps * block.step_time
        self.previous_block_end[req.request_id] = now
        self.op_trace_records.append(
            {
                "time": now,
                "event": "dit_block_done",
                "request_id": req.request_id,
                "resolution": req.resolution,
                "node_id": req.node_id,
                "cur_step": req.cur_step,
                "ranks": list(req.ranks),
                "steps": block.steps,
            }
        )
        if req.cur_step == req.total_steps:
            req.times["dit_end"] = now
            self._transition_to_vae(now, req)
        else:
            node = self._node(req.node_id)
            self.rank_switch_records.append(
                {
                    "time": now,
                    "request_id": req.request_id,
                    "resolution": req.resolution,
                    "node_id": req.node_id,
                    "stage": "dit",
                    "step": req.cur_step,
                    "old_ranks": list(req.ranks),
                    "new_ranks": [],
                    "old_k": len(req.ranks),
                    "new_k": 0,
                    "reason": "tetriserve_block_release",
                    "policy": POLICY,
                }
            )
            for rank in req.ranks:
                node.owners[rank] = None
            req.ranks = ()
            req.phase = "dit_waiting"
            node.dit_waiting.append(req.request_id)

    def _process_event(self, now, event_type, request_id):
        self.now = now
        if event_type == "dit_block_done":
            self._block_done(now, self._request(request_id))
        else:
            super()._process_event(now, event_type, request_id)

    def _check_ownership(self):
        expected = {}
        for req in self.requests:
            if req.phase in ("dit", "vae"):
                if len(req.ranks) not in (1, 2, 4, 8):
                    raise SchedulingError("Active request has an invalid rank count")
                if not set(req.ranks) <= set(self._node(req.node_id).ranks):
                    raise SchedulingError("Cross-node rank allocation")
                if (
                    req.phase == "dit"
                    and self.blocks[req.request_id].ranks != req.ranks
                ):
                    raise SchedulingError("Block rank ownership changed")
                for rank in req.ranks:
                    if rank in expected:
                        raise SchedulingError("Overlapping active requests")
                    expected[rank] = req.request_id
            elif req.ranks:
                raise SchedulingError("Non-active request retains ranks")
        for node in self.nodes:
            for rank, owner in node.owners.items():
                if owner != expected.get(rank):
                    raise SchedulingError("Rank ownership table is inconsistent")

    def _lifecycle_row(self, req):
        row = super()._lifecycle_row(req)
        compute = self.compute[req.request_id]
        pause = self.pause_wait[req.request_id]
        unit_slo = self.profile.unit_slo(req.resolution, gpu_count=8)
        latency = row["total_latency_s"]
        row.update(
            dit_compute_s=compute,
            inter_block_wait_s=pause,
            vae_service_s=row["vae_latency_s"],
            block_count=self.block_count[req.request_id],
            unit_slo_s=unit_slo,
            deadline_s=req.arrival_time + 10 * unit_slo,
            slo5_met=None if latency is None else int(latency <= 5 * unit_slo),
            slo10_met=None if latency is None else int(latency <= 10 * unit_slo),
            total_wait_s=None
            if latency is None
            else row["queue_to_text_s"] + row["queue_to_dit_s"] + pause,
        )
        if latency is not None:
            accounted = (
                row["total_wait_s"]
                + row["text_latency_s"]
                + compute
                + row["vae_service_s"]
            )
            if not math.isclose(latency, accounted, rel_tol=1e-10, abs_tol=1e-8):
                raise SchedulingError(
                    "Lifecycle waiting/service time accounting mismatch"
                )
            if req.cur_step != req.total_steps:
                raise SchedulingError("Completed request has missing or extra steps")
        return row

    def _build_result(self):
        result = super()._build_result()
        result["op_trace"] = sorted(
            result["op_trace"], key=lambda record: record["time"]
        )
        result["summary"].update(wait_metrics(result["lifecycle"]))
        result["summary"]["upstream_commit"] = UPSTREAM_COMMIT
        return result

    def write_failure(self, out_dir: Path, error: Exception):
        state = {
            "status": "failed",
            "time": self.now,
            "error": repr(error),
            "requests": [asdict(req) for req in self.requests],
            "nodes": [asdict(node) for node in self.nodes],
            "executing_blocks": {
                key: asdict(value) for key, value in self.blocks.items()
            },
            "pending_events": self.events,
            "last_decisions": self.decision_records[-2:],
        }
        (out_dir / "failure.json").write_text(
            json.dumps(state, indent=2), encoding="utf-8"
        )
        _write_jsonl(out_dir / "tetriserve_decisions.jsonl", self.decision_records)
        _write_jsonl(
            out_dir / "ddit_op_trace.jsonl",
            sorted(self.op_trace_records, key=lambda r: r["time"]),
        )
        _write_jsonl(out_dir / "ddit_rank_switch.jsonl", self.rank_switch_records)


def execute_case(replay: ReplayCase, profile_path: Path, model_id: str, out_dir: Path):
    """Called only by explicitly launched CLI commands; directory must be reserved."""
    config = SimulationConfig(
        profile_path=str(profile_path.resolve()),
        model_id=model_id,
        policy="naive_greedy",
        num_nodes=2,
        gpus_per_node=8,
        num_requests=len(replay.arrivals),
        resolutions=("720p", "2k"),
        ratios=(0.25, 0.75),
        rate=replay.rate,
        seed=42,
        te_resource_mode="lane",
        out_dir=str(out_dir),
    )
    manifest = {
        "status": "running",
        "experiment": "TetriServe scheduling on common backend",
        "upstream_commit": UPSTREAM_COMMIT,
        "schedule_logic": "dyn_slo_schedule_global_dp",
        "gpu_branch": "A100 (non-H100)",
        "profile_path": str(profile_path.resolve()),
        "profile_sha256": sha256_file(profile_path),
        "baseline_case": str(replay.directory),
        "baseline_sha256": replay.hashes,
        "workload_sha256": replay.workload_hash,
        "config": {**asdict(config), "policy": POLICY},
        "deadline_multiplier": 10,
        "slo_reference_gpus": 8,
        "planning_slo_tolerance": 0.07,
        "round_steps": {"720p": 20, "2k": 2},
        "block_step_caps": {"720p": 10, "2k": 4},
        "bubble_allow_4_to_8": False,
        "migration_cost_s": 0,
        "scheduler_cost_s": 0,
        "limitations": LIMITATIONS,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    simulator = None
    try:
        simulator = TetriServeMockSimulator(config, replay)
        result = simulator.run()
        verify_unchanged(replay)
        write_outputs(result, out_dir)
        _write_jsonl(out_dir / "tetriserve_decisions.jsonl", simulator.decision_records)
        manifest["status"] = "completed"
        manifest["decision_count"] = len(simulator.decision_records)
        return result
    except Exception as error:
        manifest.update(status="failed", error=repr(error))
        if simulator is not None:
            simulator.write_failure(out_dir, error)
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
