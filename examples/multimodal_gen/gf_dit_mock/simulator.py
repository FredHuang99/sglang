"""Step-event GF-DiT execution, retaining common FIFO TE admission/routing."""

from collections import Counter
from dataclasses import dataclass, replace
from copy import deepcopy
import math

from ddit_mock_simulator import DDiTMockSimulator, SimRequest
from .policy import GFPlanner, POLICY, validate_profile
from .policy_types import InferenceTask, TaskKind


@dataclass(frozen=True)
class RunningTask:
    task: InferenceTask
    start: float
    end: float
    ranks: tuple[int, ...]
    step: int


class GFDiTMockSimulator(DDiTMockSimulator):
    def __init__(self, config, replay):
        if (config.num_nodes, config.gpus_per_node, config.te_resource_mode) != (2, 8, "lane"):
            raise ValueError("Only the agreed two-node common TE-lane setup is supported")
        self.replay = replay
        super().__init__(replace(config, policy="naive_greedy"))
        self.config = replace(config, policy=POLICY)
        validate_profile(self.profile)
        self.planners = [GFPlanner(self.profile) for _ in self.nodes]
        self.running = {}
        self.compute = Counter()
        self.decision_records = []
        self.now = 0.0

    def _build_workload(self):
        return [SimRequest(
            request_id=a.request_id, resolution=a.resolution, arrival_time=a.time,
            total_steps=self.profile.dit_step_num, arrival_index=i,
            times={"add_time": a.time}, phase="pending_te",
        ) for i, a in enumerate(self.replay.arrivals)]

    def _te_done(self, now, req):
        super()._te_done(now, req)
        self.planners[req.node_id].submit(req)

    def _schedule_until_idle(self, now):
        self.now = now
        for node, planner in zip(self.nodes, self.planners):
            if not planner.ready_by_request:
                continue
            try:
                dispatches = planner.plan(now, node.free_ranks(te_resource_mode="lane"))
            finally:
                self.decision_records.append({"node_id": node.node_id, **deepcopy(planner.trace)})
            for task in dispatches:
                self._start_task(now, task, planner.topology.get_group(task.group_id).ranks)
        self._schedule_te(now)
        self._check_ownership()

    def _switch_record(self, now, req, old, new, stage, reason):
        self.rank_switch_records.append({
            "time": now, "request_id": req.request_id, "resolution": req.resolution,
            "node_id": req.node_id, "stage": stage, "step": req.cur_step,
            "old_ranks": list(old), "new_ranks": list(new),
            "old_k": len(old), "new_k": len(new), "reason": reason, "policy": POLICY,
        })

    def _start_task(self, now, task, ranks):
        req = self._request(task.request_id)
        node = self._node(req.node_id)
        if req.request_id in self.running or req.ranks:
            raise RuntimeError("Attempted in-flight allocation")
        if not set(ranks) <= set(node.free_ranks(te_resource_mode="lane")):
            raise RuntimeError("Cross-node/overlapping dispatch")
        if task.kind == TaskKind.DIT_STEP_CHUNK:
            if req.phase != "dit_waiting" or task.step_range.start != req.cur_step:
                raise RuntimeError("Incorrect ready DiT step")
            if task.step_range.end != req.cur_step + 1 or req.cur_step >= req.total_steps:
                raise RuntimeError("Only one unexecuted step may be dispatched")
            if req.request_id in node.dit_waiting:
                node.dit_waiting.remove(req.request_id)
            req.times.setdefault("dit_start", now)
            self._assign_ranks(req, ranks, now, "gf_edf_bf_dispatch")
            duration = self.profile.dit_step_times[req.resolution][len(ranks)]
            event = "dit_step_start"
        elif task.kind == TaskKind.VAE_DECODE:
            if req.phase != "vae_waiting" or req.cur_step != req.total_steps or len(ranks) != 1:
                raise RuntimeError("Incorrect VAE dispatch")
            req.ranks = tuple(ranks)
            req.vae_ranks = req.ranks
            node.owners[ranks[0]] = req.request_id
            req.phase = "vae"
            req.times["vae_start"] = now
            self._switch_record(now, req, (), ranks, "vae", "gf_edf_vae_dispatch")
            duration = self.profile.vae_times[req.resolution][1]
            event = "vae_start"
        else:
            raise RuntimeError(f"Unmodeled execution task: {task.kind}")
        self.running[req.request_id] = RunningTask(task, now, now + duration, tuple(ranks), req.cur_step)
        self.op_trace_records.append({
            "time": now, "event": event, "request_id": req.request_id,
            "resolution": req.resolution, "node_id": req.node_id,
            "ranks": list(ranks), "k": len(ranks), "step": req.cur_step,
            "duration_s": duration,
        })
        self._push_event(now + duration, "gf_task_done", req.request_id)

    def _task_done(self, now, req):
        running = self.running.pop(req.request_id)
        if req.ranks != running.ranks or req.cur_step != running.step:
            raise RuntimeError("Ranks/step changed during execution")
        if not math.isclose(now, running.end, rel_tol=0, abs_tol=1e-9):
            raise RuntimeError("Unexpected completion time")
        is_dit = running.task.kind == TaskKind.DIT_STEP_CHUNK
        if is_dit:
            req.cur_step += 1
            self.compute[req.request_id] += running.end - running.start
            self.op_trace_records.append({
                "time": now, "event": "dit_step_done", "request_id": req.request_id,
                "resolution": req.resolution, "node_id": req.node_id,
                "ranks": list(running.ranks), "k": len(running.ranks),
                "step": running.step, "cur_step": req.cur_step,
            })
            if req.cur_step == req.total_steps:
                req.times["dit_end"] = now
                req.final_dit_ranks = running.ranks
                req.phase = "vae_waiting"
            else:
                req.phase = "dit_waiting"
        else:
            req.times["vae_end"] = now
            req.phase = "done"
            self.completed.add(req.request_id)
            self.op_trace_records.append({
                "time": now, "event": "vae_done", "request_id": req.request_id,
                "resolution": req.resolution, "node_id": req.node_id,
                "ranks": list(running.ranks), "k": 1,
            })
        node = self._node(req.node_id)
        for rank in running.ranks:
            if node.owners[rank] != req.request_id:
                raise RuntimeError("Lost rank ownership during execution")
            node.owners[rank] = None
        self._switch_record(now, req, running.ranks, (), "dit" if is_dit else "vae", "gf_task_release")
        req.ranks = ()
        self.planners[req.node_id].complete(running.task)

    def _process_event(self, now, event_type, request_id):
        self.now = now
        if event_type == "gf_task_done":
            self._task_done(now, self._request(request_id))
        else:
            super()._process_event(now, event_type, request_id)

    def _check_ownership(self):
        expected = {}
        for req in self.requests:
            if req.request_id in self.running:
                running = self.running[req.request_id]
                if req.phase not in ("dit", "vae") or req.ranks != running.ranks:
                    raise RuntimeError("Running task and request disagree")
                if len(req.ranks) not in (1, 2, 4, 8):
                    raise RuntimeError("Invalid rank count")
                if not set(req.ranks) <= set(self._node(req.node_id).ranks):
                    raise RuntimeError("Cross-node execution")
                for rank in req.ranks:
                    if rank in expected:
                        raise RuntimeError("Overlapping active requests")
                    expected[rank] = req.request_id
            elif req.ranks or req.phase in ("dit", "vae"):
                raise RuntimeError("Non-executing request retains resources")
        for node, planner in zip(self.nodes, self.planners):
            for rank, owner in node.owners.items():
                if owner != expected.get(rank):
                    raise RuntimeError("Resource table mismatch")
            local_running = {rid for rid in self.running if self._request(rid).node_id == node.node_id}
            if local_running != set(planner.request_inflight):
                raise RuntimeError("Planner and executor inflight sets disagree")

    def _lifecycle_row(self, req):
        row = super()._lifecycle_row(req)
        compute = self.compute[req.request_id]
        pause = row["dit_latency_s"] - compute
        vae_wait = req.times["vae_start"] - req.times["dit_end"]
        for value in (pause, vae_wait, row["queue_to_text_s"], row["queue_to_dit_s"]):
            if value < -1e-6:
                raise RuntimeError("Negative waiting duration")
        unit = self.profile.unit_slo(req.resolution, gpu_count=8)
        wait = sum(max(0, v) for v in (pause, vae_wait, row["queue_to_text_s"], row["queue_to_dit_s"]))
        row.update(
            dit_compute_s=compute, inter_block_wait_s=max(0, pause),
            queue_to_vae_s=vae_wait, vae_service_s=row["vae_latency_s"], total_wait_s=wait,
            unit_slo_s=unit, deadline_s=req.arrival_time + 10 * unit,
            slo5_met=int(row["total_latency_s"] <= 5 * unit),
            slo10_met=int(row["total_latency_s"] <= 10 * unit),
        )
        accounted = wait + row["text_latency_s"] + compute + row["vae_service_s"]
        if not math.isclose(accounted, row["total_latency_s"], rel_tol=0, abs_tol=1e-6):
            raise RuntimeError("Waiting and service do not reconcile with E2E")
        return row

    def _build_result(self):
        result = super()._build_result()
        result["decisions"] = self.decision_records
        result["summary"].update(
            queue_free=all(row["total_wait_s"] <= 1e-6 for row in result["lifecycle"]),
            max_wait_s=max(row["total_wait_s"] for row in result["lifecycle"]),
            mean_total_wait_s=sum(row["total_wait_s"] for row in result["lifecycle"]) / len(self.requests),
        )
        return result
