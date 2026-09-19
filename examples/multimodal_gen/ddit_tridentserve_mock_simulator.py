"""Released TridentServe online ILP and a scale-up-only FlexDiT ablation.

Both use the existing immutable-step CPU backend; none of its policy methods
are edited. TridentServe's allocation persists across all DiT steps.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math
from types import SimpleNamespace

from ddit_mock_simulator import DDiTMockSimulator, SimRequest
from gf_dit_mock.audit import audit_result as common_audit, close
from tridentserve_upstream import K_SET, passes_filter, select_tasks_multi

NATIVE = "tridentserve"
UNIFIED = "tridentserve_unified"
NO_SCALE = "flexdit_no_scale_up"
POLICIES = (NATIVE, UNIFIED, NO_SCALE)
REFERENCE = "hungry_first"
SLO_SCALES = (1, 2, 3, 4, 5, 10)
EPS = 1e-6
EXPERIMENT = "TridentServe's released scheduling component on a common simulation backend"


def validate_profile(profile):
    if profile.model_id != "z-image" or profile.dit_step_num != 50:
        raise ValueError("Expected the approved z-image, 50-step profile")
    for res, opt in (("720p", 4), ("2k", 8)):
        if profile.opt_gpu_count(res, K_SET) != opt or profile.opt_vae_count(res, K_SET) != 1:
            raise ValueError("Profile parallelism differs from approved setup")
        values = [profile.text_encoder_times[res]]
        for table in (profile.dit_step_times, profile.vae_times):
            values.extend(table[res][k] for k in K_SET)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Missing/nonpositive profile cost")


class ReplaySimulator(DDiTMockSimulator):
    def __init__(self, config, replay, label):
        if (config.num_nodes, config.gpus_per_node, config.te_resource_mode, config.allowed_gpu_counts) != (2, 8, "lane", K_SET):
            raise ValueError("Only the approved node-local two-node configuration is supported")
        self.replay, self.label = replay, label
        super().__init__(replace(config, policy="hungry_first"))
        validate_profile(self.profile)

    def _build_workload(self):
        return [SimRequest(request_id=a.request_id, resolution=a.resolution, arrival_time=a.time,
                           total_steps=self.profile.dit_step_num, arrival_index=i,
                           times={"add_time": a.time}, phase="pending_te")
                for i, a in enumerate(self.replay.arrivals)]

    def _lifecycle_row(self, req):
        row = super()._lifecycle_row(req)
        row.update(policy=self.label, deadline_s=req.arrival_time + 10 * self.profile.unit_slo(req.resolution, gpu_count=8))
        return row

    def _build_result(self):
        result = super()._build_result()
        result["summary"].update(policy=self.label, experiment=EXPERIMENT,
                                 dit_resize_semantics="whole_dit_fixed_allocation")
        for row in result["rank_switch"]:
            row["policy"] = self.label
        for scale in SLO_SCALES:
            hits = sum(r["total_latency_s"] <= scale * self.profile.unit_slo(r["resolution"], gpu_count=8)
                       for r in result["lifecycle"])
            result["summary"][f"slo{scale}"] = hits / len(self.requests)
        return result


class FlexDiTNoScaleUp(ReplaySimulator):
    def __init__(self, config, replay):
        super().__init__(config, replay, NO_SCALE)

    def _schedule_scale_up(self, now):
        return False


class TridentServeMockSimulator(ReplaySimulator):
    def __init__(self, config, replay, unified=False):
        super().__init__(config, replay, UNIFIED if unified else NATIVE)
        self.unified = unified
        self.interval, self.last_schedule = 0.5, 0.0
        self.ready_order = []
        self.next_wakeup = None
        self.decisions = []
        self.wait_intervals = []
        self.wait_snapshot = []
        self.wait_clock = 0.0
        self.wait_totals = Counter()

    def _task(self, req):
        height, width = {"720p": (720, 1280), "2k": (1152, 2048)}[req.resolution]
        return {"task_id": req.request_id, "resolution": req.resolution, "node_id": req.node_id,
                "ddl": req.arrival_time + 10 * self.profile.unit_slo(req.resolution, gpu_count=8),
                "input_config": SimpleNamespace(height=height, width=width, num_frames=1),
                "t": {k: (req.total_steps - req.cur_step) * self.profile.per_step_time(req.resolution, k) for k in K_SET},
                "allowed_widths": tuple(k for k in K_SET if k <= self._opt_k(req))}

    def _te_done(self, now, req):
        super()._te_done(now, req)
        self.ready_order.append(req.request_id)

    def _schedule_scale_up(self, now):
        return False

    def _ensure_wakeup(self, now):
        if self.ready_order and self.next_wakeup is None:
            when = self.last_schedule + self.interval
            if when <= now + 1e-12:
                raise RuntimeError("Scheduler did not advance its dispatch clock")
            self.next_wakeup = when
            self._push_event(when, "trident_dispatch_wakeup", "__scheduler__")

    def _schedule_dit_starts(self, now):
        if not self.ready_order:
            return False
        if now + 1e-12 < self.last_schedule + self.interval:
            self._ensure_wakeup(now)
            return False
        self.last_schedule = now
        tasks = [self._task(self._request(rid)) for rid in self.ready_order]
        free = [len(node.free_ranks(te_resource_mode="lane")) for node in self.nodes]
        decision = {"event": "ilp_round", "policy": self.label, "interval_s": self.interval}
        self.decisions.append(decision)
        selected = select_tasks_multi(now, free, tasks, unified=self.unified, evidence=decision)
        # Drain the entire cached allocation in the author's returned order.
        for rid, k, node_id in selected:
            req = self._request(rid)
            node = self._node(node_id)
            if req.node_id != node_id or req.phase != "dit_waiting" or req.cur_step != 0:
                raise RuntimeError("Invalid stage-level ILP dispatch")
            ranks = self._select_preferred_rank_tuple(node.free_ranks(te_resource_mode="lane"), k)
            if len(ranks) != k:
                raise RuntimeError("ILP selected more ranks than available")
            self.ready_order.remove(rid)
            node.dit_waiting.remove(rid)
            req.times["dit_start"] = now
            self._assign_ranks(req, ranks, now, "trident_whole_dit_ilp")
            chosen = next(c for c in decision["candidates"] if c["request_id"] == rid)
            width = next(w for w in chosen["widths"] if w["k"] == k)
            self.decisions.append({"event": "dit_dispatch", "time": now, "request_id": rid,
                                   "resolution": req.resolution, "node_id": node_id, "ranks": list(ranks),
                                   "k": k, "steps": req.total_steps, "deadline_s": chosen["deadline_s"],
                                   "deadline_slack_s": chosen["deadline_slack_s"], **width})
        self._ensure_wakeup(now)
        return bool(selected)

    def _transition_to_vae(self, now, req):
        node = self._node(req.node_id)
        old = req.ranks
        req.final_dit_ranks = old
        for rank in old:
            node.owners[rank] = None
        # The released stage-level path returns the DiT executor, then takes
        # a one-GPU executor on the same node. No full-DiT reservation remains.
        ranks = self._select_preferred_rank_tuple(node.free_ranks(te_resource_mode="lane"), 1)
        if len(ranks) != 1:
            raise RuntimeError("No VAE rank after releasing the full DiT allocation")
        node.owners[ranks[0]] = req.request_id
        req.ranks = req.vae_ranks = ranks
        req.phase = "vae"
        req.times["vae_start"] = now
        self.rank_switch_records.append({"time": now, "request_id": req.request_id,
            "resolution": req.resolution, "node_id": req.node_id, "stage": "vae", "step": req.cur_step,
            "old_ranks": list(old), "new_ranks": list(ranks), "old_k": len(old), "new_k": 1,
            "reason": "release_dit_then_allocate_same_node_vae", "policy": self.label})
        duration = self.profile.vae_time(req.resolution, 1)
        self.op_trace_records.append({"time": now, "event": "vae_start", "request_id": req.request_id,
            "resolution": req.resolution, "node_id": req.node_id, "ranks": list(ranks), "k": 1, "duration_s": duration})
        self.decisions.append({"time": now, "event": "vae_dispatch", "request_id": req.request_id,
            "resolution": req.resolution, "node_id": req.node_id, "released_dit_ranks": list(old), "ranks": list(ranks)})
        self._push_event(now + duration, "vae_done", req.request_id)

    def _account_wait_until(self, now):
        duration = now - self.wait_clock
        if duration < -1e-9:
            raise RuntimeError("Simulation clock moved backwards")
        if duration > 1e-12:
            for snapshot in self.wait_snapshot:
                row = {**snapshot, "start": self.wait_clock, "end": now, "duration_s": duration}
                self.wait_intervals.append(row)
                self.wait_totals[row["request_id"], row["kind"]] += duration
        self.wait_clock = now

    def _process_event(self, now, event_type, request_id):
        self._account_wait_until(now)
        if event_type == "trident_dispatch_wakeup":
            if self.next_wakeup is None or abs(now - self.next_wakeup) > 1e-9:
                raise RuntimeError("Unmatched scheduler wakeup")
            self.next_wakeup = None
            return
        super()._process_event(now, event_type, request_id)

    def _schedule_until_idle(self, now):
        super()._schedule_until_idle(now)
        self.wait_snapshot = []
        for rid in self.ready_order:
            req = self._request(rid)
            task = self._task(req)
            free = self._node(req.node_id).free_ranks(te_resource_mode="lane")
            widths = [k for k in K_SET if passes_filter(task, k, self.unified)]
            if not widths:
                raise RuntimeError("No feasible width for a queued request")
            capacity = len(free) >= min(widths)
            self.wait_snapshot.append({"request_id": rid, "node_id": req.node_id, "resolution": req.resolution,
                "free_ranks": list(free), "kind": "dispatch_interval_with_capacity" if capacity else "resource_unavailable"})

    def _build_result(self):
        result = super()._build_result()
        for row in result["lifecycle"]:
            for kind in ("dispatch_interval_with_capacity", "resource_unavailable"):
                row[f"dit_wait_{kind}_s"] = self.wait_totals[row["request_id"], kind]
            close(row["dit_wait_dispatch_interval_with_capacity_s"] + row["dit_wait_resource_unavailable_s"],
                  row["queue_to_dit_s"], "DiT dispatch waiting decomposition")
        result["decisions"] = self.decisions
        result["dispatch_wait_intervals"] = self.wait_intervals
        rounds = [d for d in self.decisions if d["event"] == "ilp_round"]
        result["summary"].update(schedule_interval_s=self.interval, ilp_rounds=len(rounds),
            solver_wall_s=sum(d["solver_wall_s"] for d in rounds), solver_time_in_simulation=False,
            unified_candidates=self.unified)
        return result


def audit_result(result, replay, profile):
    validated = common_audit(result, replay, profile)
    for req in result["lifecycle"]:
        changes = [r for r in result["rank_switch"] if r["request_id"] == req["request_id"] and r["stage"] == "dit"]
        if len(changes) != 1 or changes[0]["old_ranks"] or changes[0]["step"] != 0:
            raise RuntimeError("Whole-DiT fixed-allocation invariant violated")
    validated["whole_dit_fixed_allocation"] = True
    return validated
