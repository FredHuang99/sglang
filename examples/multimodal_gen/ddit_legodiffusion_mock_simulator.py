"""Paper-derived LegoDiffusion node scheduling on the common CPU backend.

Reference: arXiv:2604.08123v1, Figure 7 and Algorithm 1 (Sections 5.1-5.2).
This is not extracted author code. Batch=1, resident models, common TE lanes,
node-local SP, and disabled admission rejection are explicit restrictions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import json
import math

from ddit_mock_simulator import DDiTMockSimulator, SimRequest

POLICY = "legodiffusion"
WIDTHS = (1, 2, 4, 8)
SLO_SCALES = (1, 2, 3, 4, 5, 10)
EPS = 1e-6
EXPERIMENT = "LegoDiffusion-inspired node scheduling on a common simulation backend"
LIMITATIONS = (
    "Paper-derived reconstruction, not author-code transplantation or native system reproduction.",
    "Original request arrival is inherited by every ready node; ties use DAG depth then trace order.",
    "Maximum useful width is the smallest width attaining minimum profiled invocation latency per shape/stage.",
    "The paper's primarily two-GPU CFG parallelism is mapped to common 1/2/4/8-rank SP costs.",
    "Batch size is one; model state is resident; extra data-fetch/loading/migration/scheduler costs are zero.",
    "TE uses the common FIFO independent lane and binds each request to one of two eight-GPU nodes.",
    "No admission rejection, adapters, cross-workflow batching, model eviction, NVSHMEM, or fault recovery.",
    "All requests continue under the same policy through VAE completion, including overdue requests.",
    "Eight-GPU SLO reference is used for measurement, not for this policy's scheduling decisions.",
    "One finite trace per rate; burst is batch draining, not steady-state throughput.",
)


def parallelism_caps(profile):
    if profile.model_id != "z-image" or profile.dit_step_num != 50:
        raise ValueError("Expected the agreed z-image, 50-step profile")
    caps = {"dit": {}, "vae": {}}
    for res in ("720p", "2k"):
        te = profile.text_encoder_times[res]
        if not math.isfinite(te) or te <= 0:
            raise ValueError(f"Invalid text-encoder cost: {res}")
        for stage, table in (("dit", profile.dit_step_times), ("vae", profile.vae_times)):
            values = table[res]
            if any(k not in values or not math.isfinite(values[k]) or values[k] <= 0 for k in WIDTHS):
                raise ValueError(f"Missing/non-positive {stage} profile: {res}")
            caps[stage][res] = min(WIDTHS, key=lambda k: (values[k], k))
    return caps


@dataclass(frozen=True)
class Invocation:
    request_id: str
    stage: str
    step: int
    node_id: int
    depth: int
    ranks: tuple[int, ...]
    start: float
    end: float


class LegoDiffusionMockSimulator(DDiTMockSimulator):
    def __init__(self, config, replay):
        if (config.num_nodes, config.gpus_per_node, config.te_resource_mode) != (2, 8, "lane"):
            raise ValueError("Only the agreed two-node, eight-GPU, TE-lane setup is supported")
        if config.allowed_gpu_counts != WIDTHS:
            raise ValueError("Only profiled 1/2/4/8-rank execution is supported")
        self.replay = replay
        super().__init__(replace(config, policy="naive_greedy"))
        self.config = replace(config, policy=POLICY)
        self.caps = parallelism_caps(self.profile)
        self.ready = [set() for _ in self.nodes]
        self.running: dict[str, Invocation] = {}
        self.compute = Counter()
        self.decisions = []

    def _build_workload(self):
        return [SimRequest(
            request_id=a.request_id, resolution=a.resolution, arrival_time=a.time,
            total_steps=self.profile.dit_step_num, arrival_index=i,
            times={"add_time": a.time}, phase="pending_te",
        ) for i, a in enumerate(self.replay.arrivals)]

    @staticmethod
    def _stage(req):
        if req.phase == "dit_waiting":
            return "dit"
        if req.phase == "vae_waiting":
            return "vae"
        raise RuntimeError(f"Non-ready request selected: {req.request_id}/{req.phase}")

    @staticmethod
    def _depth(req):
        # TE=0, DiT invocations=1..50, VAE=51; omitted zero-cost DAG ops do
        # not change the relative ordering of nodes in this basic workflow.
        return req.cur_step + 1

    def _sort_key(self, req):
        return (req.arrival_time, self._depth(req), req.arrival_index)

    def _te_done(self, now, req):
        super()._te_done(now, req)
        self.ready[req.node_id].add(req.request_id)

    def _schedule_until_idle(self, now):
        for node in self.nodes:
            ready = self.ready[node.node_id]
            while ready:
                free = sorted(node.free_ranks(te_resource_mode="lane"))
                if not free:
                    break
                ordered = sorted((self._request(rid) for rid in ready), key=self._sort_key)
                req = ordered[0]
                stage = self._stage(req)
                cap = self.caps[stage][req.resolution]
                width = max(k for k in WIDTHS if k <= min(cap, len(free)))
                ranks = tuple(free[:width])
                table = self.profile.dit_step_times if stage == "dit" else self.profile.vae_times
                duration = table[req.resolution][width]
                self.decisions.append({
                    "time": now, "event": "dispatch", "node_id": node.node_id,
                    "request_id": req.request_id, "resolution": req.resolution,
                    "stage": stage, "step": req.cur_step, "sort_key": list(self._sort_key(req)),
                    "candidates": [{"request_id": r.request_id, "stage": self._stage(r),
                                    "sort_key": list(self._sort_key(r))} for r in ordered],
                    "free_ranks": free, "k_max": cap, "k": width, "ranks": list(ranks),
                    "duration_s": duration, "batch_size": 1,
                    "executor_score_s": {"data_fetch": 0.0, "model_load": 0.0, "inference": duration},
                    "executor_tie_break": "ascending_physical_rank_id",
                    "reason": "fcfs_request_arrival_then_depth_work_conserving",
                })
                self._start_invocation(now, req, stage, ranks, duration)
        self._schedule_te(now)
        self._check_ownership()

    def _switch_record(self, now, req, old, new, stage, reason):
        self.rank_switch_records.append({
            "time": now, "request_id": req.request_id, "resolution": req.resolution,
            "node_id": req.node_id, "stage": stage, "step": req.cur_step,
            "old_ranks": list(old), "new_ranks": list(new),
            "old_k": len(old), "new_k": len(new), "reason": reason, "policy": POLICY,
        })

    def _start_invocation(self, now, req, stage, ranks, duration):
        node = self._node(req.node_id)
        if req.request_id in self.running or req.ranks or req.request_id not in self.ready[node.node_id]:
            raise RuntimeError("Attempted duplicate or in-flight dispatch")
        if not set(ranks) <= set(node.free_ranks(te_resource_mode="lane")):
            raise RuntimeError("Non-local/overlapping allocation")
        depth = self._depth(req)
        if stage == "dit":
            if req.phase != "dit_waiting" or req.cur_step >= req.total_steps:
                raise RuntimeError("No unexecuted DiT step")
            node.dit_waiting.remove(req.request_id)
            req.times.setdefault("dit_start", now)
            self._assign_ranks(req, ranks, now, "lego_ready_node_dispatch")
            event = "dit_step_start"
        else:
            if req.phase != "vae_waiting" or req.cur_step != req.total_steps:
                raise RuntimeError("VAE prerequisites incomplete")
            req.ranks = ranks
            req.vae_ranks = ranks
            req.phase = "vae"
            req.times["vae_start"] = now
            for rank in ranks:
                node.owners[rank] = req.request_id
            self._switch_record(now, req, (), ranks, "vae", "lego_ready_node_dispatch")
            event = "vae_start"
        self.ready[node.node_id].remove(req.request_id)
        self.running[req.request_id] = Invocation(
            req.request_id, stage, req.cur_step, node.node_id, depth, ranks, now, now + duration,
        )
        self.op_trace_records.append({
            "time": now, "event": event, "request_id": req.request_id,
            "resolution": req.resolution, "node_id": node.node_id, "step": req.cur_step,
            "ranks": list(ranks), "k": len(ranks), "duration_s": duration, "depth": depth,
        })
        self._push_event(now + duration, "lego_invocation_done", req.request_id)

    def _invocation_done(self, now, req):
        run = self.running[req.request_id]
        if (req.ranks, req.cur_step, req.node_id, req.phase) != (run.ranks, run.step, run.node_id, run.stage):
            raise RuntimeError("Invocation state changed while executing")
        if not math.isclose(now, run.end, rel_tol=0, abs_tol=1e-9):
            raise RuntimeError("Unexpected invocation completion time")
        node = self._node(req.node_id)
        if run.stage == "dit":
            req.cur_step += 1
            self.compute[req.request_id] += run.end - run.start
            self.op_trace_records.append({
                "time": now, "event": "dit_step_done", "request_id": req.request_id,
                "resolution": req.resolution, "node_id": node.node_id, "step": run.step,
                "cur_step": req.cur_step, "ranks": list(run.ranks), "k": len(run.ranks),
            })
            if req.cur_step == req.total_steps:
                req.times["dit_end"] = now
                req.final_dit_ranks = run.ranks
                req.phase = "vae_waiting"
            else:
                req.phase = "dit_waiting"
                node.dit_waiting.append(req.request_id)
            self.ready[node.node_id].add(req.request_id)
        else:
            req.times["vae_end"] = now
            req.phase = "done"
            self.completed.add(req.request_id)
            self.op_trace_records.append({
                "time": now, "event": "vae_done", "request_id": req.request_id,
                "resolution": req.resolution, "node_id": node.node_id,
                "ranks": list(run.ranks), "k": len(run.ranks),
            })
        for rank in run.ranks:
            if node.owners[rank] != req.request_id:
                raise RuntimeError("Lost ownership before invocation completion")
            node.owners[rank] = None
        self._switch_record(now, req, run.ranks, (), run.stage, "lego_invocation_release")
        self.decisions.append({
            "time": now, "event": "release", "request_id": req.request_id,
            "node_id": node.node_id, "stage": run.stage, "step": run.step,
            "ranks": list(run.ranks), "free_ranks": sorted(node.free_ranks(te_resource_mode="lane")),
            "next_phase": req.phase,
        })
        req.ranks = ()
        del self.running[req.request_id]

    def _process_event(self, now, event_type, request_id):
        if event_type == "lego_invocation_done":
            self._invocation_done(now, self._request(request_id))
        else:
            super()._process_event(now, event_type, request_id)

    def _check_ownership(self):
        owners = {}
        expected_ready = [set() for _ in self.nodes]
        expected_dit = [set() for _ in self.nodes]
        expected_te = {}
        for req in self.requests:
            if req.request_id in self.running:
                run = self.running[req.request_id]
                if (req.ranks, req.cur_step, req.node_id, req.phase) != (run.ranks, run.step, run.node_id, run.stage):
                    raise RuntimeError("Execution snapshot disagrees with request")
                if len(req.ranks) not in WIDTHS or not set(req.ranks) <= set(self.nodes[req.node_id].ranks):
                    raise RuntimeError("Invalid execution width or node")
                for rank in req.ranks:
                    if rank in owners:
                        raise RuntimeError("Overlapping invocations")
                    owners[rank] = req.request_id
            elif req.ranks or req.phase in ("dit", "vae"):
                raise RuntimeError("Non-executing request retains resources")
            if req.phase in ("dit_waiting", "vae_waiting"):
                expected_ready[req.node_id].add(req.request_id)
            if req.phase == "dit_waiting":
                expected_dit[req.node_id].add(req.request_id)
            if req.phase == "text_encoder":
                if req.node_id in expected_te:
                    raise RuntimeError("Overlapping TE lane use")
                expected_te[req.node_id] = req.request_id
        for node in self.nodes:
            if self.ready[node.node_id] != expected_ready[node.node_id]:
                raise RuntimeError("Ready-node set disagrees with request phases")
            if len(node.dit_waiting) != len(set(node.dit_waiting)) or set(node.dit_waiting) != expected_dit[node.node_id]:
                raise RuntimeError("Common DiT waiting state disagrees with ready nodes")
            if node.te_busy_request != expected_te.get(node.node_id):
                raise RuntimeError("TE lane state mismatch")
            if any(owner != owners.get(rank) for rank, owner in node.owners.items()):
                raise RuntimeError("Resource table disagrees with execution")

    def _lifecycle_row(self, req):
        row = super()._lifecycle_row(req)
        compute = self.compute[req.request_id]
        pause = row["dit_latency_s"] - compute
        vae_wait = req.times["vae_start"] - req.times["dit_end"]
        waits = (row["queue_to_text_s"], row["queue_to_dit_s"], pause, vae_wait)
        if any(not math.isfinite(v) or v < -EPS for v in waits):
            raise RuntimeError("Negative/nonfinite wait")
        unit = self.profile.unit_slo(req.resolution, gpu_count=8)
        total_wait = sum(max(0, v) for v in waits)
        row.update(
            dit_compute_s=compute, inter_block_wait_s=max(0, pause),
            queue_to_vae_s=vae_wait, vae_service_s=row["vae_latency_s"],
            total_wait_s=total_wait, numerical_wait_residual_s=sum(min(0, v) for v in waits),
            unit_slo_s=unit, measurement_slo10_deadline_s=req.arrival_time + 10 * unit,
            queue_free=total_wait <= EPS,
        )
        row.update({f"slo{s}_met": int(row["total_latency_s"] <= s * unit) for s in SLO_SCALES})
        if not math.isclose(total_wait + row["text_latency_s"] + compute + row["vae_service_s"], row["total_latency_s"], rel_tol=0, abs_tol=EPS):
            raise RuntimeError("Wait + service does not reconcile with E2E")
        return row

    def _build_result(self):
        self._check_ownership()
        if self.running or any(self.ready) or self.events or self.pending_te:
            raise RuntimeError("Completed case still retains work")
        result = super()._build_result()
        rows = result["lifecycle"]
        result["decisions"] = self.decisions
        result["summary"].update(
            experiment=EXPERIMENT, implementation="paper_reconstruction", k_max=self.caps,
            queue_free_count=sum(r["queue_free"] for r in rows),
            queue_free=all(r["queue_free"] for r in rows), max_wait_s=max(r["total_wait_s"] for r in rows),
            dit_resize_semantics="step_boundary", admission_rejection=False,
        )
        for scale in SLO_SCALES:
            hits = sum(r[f"slo{scale}_met"] for r in rows)
            result["summary"].update({f"slo{scale}": hits / len(rows), f"slo{scale}_count": hits})
        return result


def audit_result(result, replay, profile):
    """Validate the completed formal case, without a test runner or extra run."""
    from analyze_ddit_tetriserve_comparison import request_metrics
    from gf_dit_mock.audit import close, disjoint

    expected = [(a.request_id, a.resolution, a.time) for a in replay.arrivals]
    actual = [(r["request_id"], r["resolution"], r["time"]) for r in result["op_trace"] if r["event"] == "arrival"]
    if actual != expected or len({r[0] for r in actual}) != 128:
        raise RuntimeError("Arrival ID/order/time mismatch")
    if Counter(r[1] for r in actual) != {"720p": 32, "2k": 96}:
        raise RuntimeError("Unexpected resolution mix")
    if len(result["lifecycle"]) != 128 or result["summary"]["completed_count"] != 128:
        raise RuntimeError("Incomplete population")
    records, changes = defaultdict(list), defaultdict(list)
    for r in result["op_trace"]:
        records[r["request_id"]].append(r)
    for r in result["rank_switch"]:
        changes[r["request_id"]].append(r)
    rows = {r["request_id"]: r for r in result["lifecycle"]}
    if set(rows) != {r[0] for r in expected}:
        raise RuntimeError("Lifecycle IDs differ")
    checked, ownership, execution, te_lanes = [], [], [], []
    last = max(a.time for a in replay.arrivals)
    for rid, res, arrival in expected:
        row, trace, switches = rows[rid], records[rid], changes[rid]
        node = row["node_id"]
        if node not in (0, 1) or row["resolution"] != res or row["steps"] != 50:
            raise RuntimeError("Invalid completed lifecycle")
        close(row["add_time"], arrival, "arrival")
        for r in trace + switches:
            if "node_id" in r and r["node_id"] != node:
                raise RuntimeError("Request crossed node")
            for name in ("ranks", "old_ranks", "new_ranks"):
                if name in r and (len(r[name]) != len(set(r[name])) or not set(r[name]) <= set(range(node * 8, (node + 1) * 8))):
                    raise RuntimeError("Invalid rank set")
        starts = [r for r in trace if r["event"] == "dit_step_start"]
        ends = [r for r in trace if r["event"] == "dit_step_done"]
        if [r["step"] for r in starts] != list(range(50)) or [r["step"] for r in ends] != list(range(50)):
            raise RuntimeError("Missing/repeated/out-of-order DiT step")
        invocations = [(a, b, profile.dit_step_times[res][a["k"]]) for a, b in zip(starts, ends)]
        for start_event, done_event, start_key, end_key in (
            ("text_encoder_start", "text_encoder_done", "text_start", "text_end"),
            ("vae_start", "vae_done", "vae_start", "vae_end"),
        ):
            a = [r for r in trace if r["event"] == start_event]
            b = [r for r in trace if r["event"] == done_event]
            if len(a) != 1 or len(b) != 1:
                raise RuntimeError("Missing/repeated TE/VAE event")
            a, b = a[0], b[0]
            close(a["time"], row[start_key], "stage start")
            close(b["time"], row[end_key], "stage end")
            if start_event == "text_encoder_start":
                close(a["duration_s"], profile.text_encoder_times[res], "TE cost")
                close(b["time"] - a["time"], a["duration_s"], "TE interval")
                te_lanes.append((node, a["time"], b["time"], rid))
            else:
                if a["ranks"] != json.loads(row["vae_ranks"]) or a["k"] != row["vae_k"]:
                    raise RuntimeError("VAE lifecycle disagrees with dispatch")
                invocations.append((a, b, profile.vae_times[res][a["k"]]))
        for a, b, cost in invocations:
            if a["k"] not in WIDTHS or len(a["ranks"]) != a["k"] or a["ranks"] != b["ranks"]:
                raise RuntimeError("In-flight/invalid invocation ranks")
            close(a["duration_s"], cost, "invocation cost")
            close(b["time"], a["time"] + cost, "invocation completion")
            if any(c["old_ranks"] != c["new_ranks"] and a["time"] + EPS < c["time"] < b["time"] - EPS for c in switches):
                raise RuntimeError("Rank mutation during invocation")
            execution.extend((rank, a["time"], b["time"], rid) for rank in a["ranks"])
        computed, _, owned = request_metrics(row, trace, switches, profile, last)
        raw = [computed[k] for k in ("wait_te", "wait_dit", "pause", "wait_vae")]
        if any(not math.isfinite(v) or v < -EPS for v in raw):
            raise RuntimeError("Invalid wait accounting")
        computed["queue_free"] = sum(max(0, v) for v in raw) <= EPS
        close(computed["gpu_seconds"], computed["ownership"], "GPU-time accounting")
        close(computed["latency"], row["total_latency_s"], "E2E accounting")
        checked.append(computed)
        ownership.extend(owned)
    for spans, label in ((ownership, "ownership"), (execution, "execution"), (te_lanes, "TE lane")):
        disjoint(spans, label)
    owned = defaultdict(list)
    for rank, a, b, rid in ownership:
        owned[(rank, rid)].append((a, b))
    for rank, a, b, rid in execution:
        close(sum(max(0, min(b, y) - max(a, x)) for x, y in owned[(rank, rid)]), b - a, "execution ownership coverage")
    dispatches = [r for r in result["decisions"] if r["event"] == "dispatch"]
    releases = [r for r in result["decisions"] if r["event"] == "release"]
    if len(dispatches) != 128 * 51 or len(releases) != len(dispatches):
        raise RuntimeError("Incomplete decision trace")
    caps = parallelism_caps(profile)
    for d in dispatches:
        keys = [tuple(c["sort_key"]) for c in d["candidates"]]
        if keys != sorted(keys) or d["request_id"] != d["candidates"][0]["request_id"]:
            raise RuntimeError("FCFS/depth ordering mismatch")
        cap = caps[d["stage"]][d["resolution"]]
        width = max(k for k in WIDTHS if k <= min(cap, len(d["free_ranks"])))
        if d["k_max"] != cap or d["k"] != width or d["ranks"] != sorted(d["free_ranks"])[:width]:
            raise RuntimeError("Work-conserving width/rank selection mismatch")
    return {
        "valid": True, "completed_count": 128, "steps_per_request": 50,
        "resolution_counts": {"720p": 32, "2k": 96}, "workload_sha256": replay.workload_hash,
        "queue_free_count": sum(r["queue_free"] for r in checked),
        "inflight_rank_changes": 0, "node_local": True, "rank_disjoint": True,
        "time_and_resource_accounting": True, "dispatches": len(dispatches),
        "max_wait_s": max(r["wait"] for r in checked), "requests": checked,
    }
