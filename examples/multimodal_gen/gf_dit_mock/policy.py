"""Minimal protocol adapter; allocation decisions stay in upstream methods."""

from collections import deque
from dataclasses import asdict
import math

from .policy_types import (
    ExecutionGroup, InferenceTask, RequestMeta, StepRange, TaskKind, TaskStatus,
    Topology,
)
from .upstream import UpstreamMethods

POLICY = "gf_dit"
SHAPE_KEYS = {"720p": 720 * 1280, "2k": 1152 * 2048}


def validate_profile(profile):
    if profile.model_id.lower() != "z-image" or profile.dit_step_num != 50:
        raise ValueError("This experiment requires Z-Image and 50 steps")
    for res in SHAPE_KEYS:
        values = [profile.text_encoder_times[res]]
        for k in (1, 2, 4, 8):
            values.extend((profile.dit_step_times[res][k], profile.vae_times[res][k]))
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(f"Incomplete/non-positive cost profile: {res}")


class GFPlanner(UpstreamMethods):
    _SINGLE_RANK_TASK_KINDS = (TaskKind.TEXT_ENCODE, TaskKind.VAE_DECODE, TaskKind.FINALIZE)
    _DIT_TASK_KINDS = (TaskKind.DIT_PREPARE, TaskKind.TIMESTEP_PREPARE, TaskKind.DIT_STEP_CHUNK)
    _STANDARD_TASK_KINDS = _SINGLE_RANK_TASK_KINDS + _DIT_TASK_KINDS

    def __init__(self, profile):
        self.profile = profile
        self.allowed_sp_sizes = (8, 4, 2, 1)
        self.task_runtime_estimator = self._safe_estimate
        self.topology = Topology()
        self.ready_by_request = {}
        self.request_meta = {}
        self.request_inflight = {}
        self.request_last_group = {}
        self._request_tasks = {}
        self._next_index = {}
        self._dispatch_trace = False
        self._free = set()
        self.now_ms = 0.0
        self._order = 0
        self.trace = {}

    def submit(self, req):
        self._order += 1
        # The shape key indexes the common resolution table; it is not a
        # native model token count. The estimator never executes a kernel.
        key = SHAPE_KEYS[req.resolution]
        self.request_meta[req.request_id] = RequestMeta(
            deadline_ms=1000 * (req.arrival_time + 10 * self.profile.unit_slo(req.resolution, gpu_count=8)),
            priority=0, arrival_ms=1000 * req.arrival_time, order=self._order,
            latent_seq_len=key, voxels=key,
        )
        tasks = [InferenceTask(
            f"{req.request_id}:dit:{step}", req.request_id,
            TaskKind.DIT_STEP_CHUNK, StepRange(step, step + 1),
        ) for step in range(req.total_steps)]
        tasks.append(InferenceTask(f"{req.request_id}:vae", req.request_id, TaskKind.VAE_DECODE))
        self._request_tasks[req.request_id] = tasks
        self._next_index[req.request_id] = 0
        self._make_ready(req.request_id)

    def _make_ready(self, request_id):
        tasks = self._request_tasks[request_id]
        index = self._next_index[request_id]
        if index < len(tasks):
            task = tasks[index]
            task.status = TaskStatus.READY
            self.ready_by_request[request_id] = deque([task])

    def complete(self, task):
        if task.status != TaskStatus.DISPATCHED or self.request_inflight.get(task.request_id) != 1:
            raise RuntimeError("Completion without exactly one dispatched task")
        task.status = TaskStatus.FINISHED
        self.request_inflight.pop(task.request_id)
        self.request_last_group[task.request_id] = task.group_id
        self._next_index[task.request_id] += 1
        self._make_ready(task.request_id)

    def _safe_estimate(self, parallel_spec, seq_len, stage):
        res = next((r for r, key in SHAPE_KEYS.items() if key == seq_len), None)
        if res is None:
            raise ValueError(f"Unknown profile shape key: {seq_len}")
        if stage == "dit_step_chunk":
            value = self.profile.dit_step_times[res][parallel_spec.sp]
        elif stage == "vae_decode" and parallel_spec.sp == 1:
            value = self.profile.vae_times[res][1]
        else:
            raise ValueError(f"Unmodeled stage must not enter planning: {stage}")
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid cost estimate; zero-cost fallback is disabled")
        return value * 1000

    def _free_rank_set(self):
        return set(self._free)

    def _ensure_group_for_ranks(self, *, ranks, supported_task_kinds):
        ranks = tuple(ranks)
        name = "gf_" + "_".join(map(str, ranks))
        if name not in self.topology.groups:
            self.topology.groups[name] = ExecutionGroup(name, ranks)
        return self.topology.groups[name]

    def _select_placement(self, task, free_ranks):
        # Common task graphs are unpinned. Preserve explicit-group behavior if
        # this branch is reached; do not reinterpret it as a new allocation.
        group = self.topology.get_group(task.group_id)
        if set(group.ranks) <= free_ranks:
            return group.group_id, group.ranks
        return None

    def _dispatch_task(self, task, request_id, group_id, ranks):
        queue = self.ready_by_request[request_id]
        if queue[0] is not task or self.request_inflight.get(request_id, 0):
            raise RuntimeError("Invalid/inflight dispatch")
        queue.popleft()
        if not queue:
            self.ready_by_request.pop(request_id)
        task.group_id = group_id
        task.status = TaskStatus.DISPATCHED
        self.request_inflight[request_id] = 1

    def _best_fit_sp(self, request_id, task, budget):
        # Instrumentation observes the upstream result without changing it.
        selected = super()._best_fit_sp(request_id, task, budget)
        candidates = sorted(k for k in self.allowed_sp_sizes if k <= budget)
        meta = self.request_meta[request_id]
        estimates = ({str(k): self._estimate_finish_ms(request_id, k) for k in candidates}
                     if task.kind in self._DIT_TASK_KINDS else {})
        reason = "wait_no_budget" if selected is None else "single_rank_vae"
        if selected is not None and estimates:
            reason = ("deadline_best_fit" if any(t <= meta.deadline_ms for t in estimates.values())
                      else "fastest_infeasible_fallback")
        self.trace["best_fit"].append({
            "request_id": request_id, "task_id": task.task_id, "budget": budget,
            "sp": selected, "reason": reason, "estimate_finish_ms": estimates,
        })
        return selected

    def plan(self, now, free_ranks):
        self.now_ms = now * 1000
        self._free = set(free_ranks)
        ready = [(rid, queue[0]) for rid, queue in self.ready_by_request.items()
                 if queue and not self.request_inflight.get(rid, 0)]
        ready.sort(key=lambda rt: self._request_sort_key(rt[0]))
        self.trace = {
            "time": now, "free_ranks": sorted(free_ranks), "best_fit": [],
            "ready_edf": [{"request_id": rid, "task_id": task.task_id,
                           "kind": task.kind.value, "metadata": asdict(self.request_meta[rid]),
                           "slack_ms": self.request_meta[rid].deadline_ms - self.now_ms}
                          for rid, task in ready],
            "inflight": sorted(self.request_inflight),
        }
        dispatched = self._take_dispatchable_tasks()
        initial = {r["request_id"]: r["sp"] for r in self.trace["best_fit"]}
        self.trace["dispatches"] = [{
            "request_id": t.request_id, "task_id": t.task_id, "kind": t.kind.value,
            "ranks": list(self.topology.get_group(t.group_id).ranks),
            "initial_sp": initial.get(t.request_id),
            "final_sp": len(self.topology.get_group(t.group_id).ranks),
            "deadline_passed": self.now_ms > self.request_meta[t.request_id].deadline_ms,
            "estimated_finish_ms": self._estimate_finish_ms(
                t.request_id, len(self.topology.get_group(t.group_id).ranks)),
        } for t in dispatched]
        return dispatched
