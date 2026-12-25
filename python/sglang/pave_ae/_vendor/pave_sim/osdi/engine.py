"""OsdiSimulator: the archived event engine plus configuration ladders, pluggable controllers,
migration on/off, arbitrary target deployments (Cornserve-style) and parked requests.

Reused unchanged from pave_sim.engine.Simulator: request execution, progress observation, waiting-request
re-routing, token/step-boundary migration, safe-boundary bookkeeping, group launch barriers, the run loop.
Replaced here: construction (explicit initial deployment), monitor tick (controller instead of the two-bin
rule), transition start (any set of conversion groups), launch delay (startup scale), transition completion,
endpoint checks, and routing when a stage has no ready instance (requests are parked, not rejected).
"""
from __future__ import annotations

import bisect
import copy
import itertools
import math
import random
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

from ..engine import PRIORITIES, Simulator
from ..inputs import template_counts
from ..monitor import Monitor, WorkEstimator
from ..selection import choose_forward, score_sources
from ..state import STAGES, ConversionGroup, Transition
from ..timing import SEMANTICS, seconds, ticks
from .routing import OsdiScheduler

ROUTINGS = ("least_waiting", "shortest_queue", "estimated_completion", "capacity_weighted", "round_robin", "iwrr")
SELECTIONS = ("min_disruption", "random_feasible", "fixed")


@dataclass(frozen=True)
class OsdiSpec:
    generator: str
    scenario: str
    rate_per_min: float
    policy: str
    routing: str
    seed: int = 0
    window_s: float = 60.0
    margin: float = 0.15
    migrate: bool = True
    source_selection: str = "min_disruption"
    source_selection_seed: int = 0
    source_backend: str = "enumerate"
    startup_mode: str = "all_optimized"
    startup_scale: float = 1.0
    allow_pe_conversion: bool = False
    initial_deployment: str = "custom"
    strategy: str = "OSDI"

    @property
    def scheduler(self) -> str:
        return self.routing

    @property
    def can_flip(self) -> bool:
        return self.policy not in ("static",)

    def startup_optimized(self, stages) -> bool:
        stages = set(stages)
        if self.startup_mode == "none_optimized":
            return False
        return self.startup_mode == "all_optimized" or (self.startup_mode == "pe_only_optimized" and stages == {"PE"})

    def validate(self) -> None:
        if self.routing not in ROUTINGS:
            raise ValueError(f"Unknown routing {self.routing}")
        if self.source_selection not in SELECTIONS:
            raise ValueError(f"Unknown source selection {self.source_selection}")
        if self.startup_scale < 0:
            raise ValueError("startup_scale must be >= 0")


def placement_key(raw: dict) -> tuple:
    return raw["node"], tuple(raw["gpu_ids"]), raw["template"]


class OsdiSimulator(Simulator):
    def __init__(self, settings, spec: OsdiSpec, case, trace, journal, *, run_id, controller, initial_instances,
                 ladder=None, weight_fn=None, max_events=None):
        spec.validate()
        self.run_id, self.max_events = run_id, max_events
        self.settings, self.spec, self.case, self.journal = settings, spec, case, journal
        self.requests = {r.id: r for r in trace.requests(settings, spec.rate_per_min)}
        self.arrival_ticks = sorted(ticks(r.arrival_s) for r in self.requests.values())
        self.monitor = Monitor(spec.window_s, settings.input_tokens, (settings.short_output_tokens, settings.long_output_tokens), case.profiles)
        self.estimator = WorkEstimator(self.monitor)
        self.scheduler = OsdiScheduler(spec.routing, self.estimator, spec.seed, weight_fn)
        self.source_selection_rng = random.Random(spec.source_selection_seed)
        self.clock_tick, self.sequence, self.completed = 0, 0, 0
        self.period_ticks = ticks(self.period, positive=True)
        self.monitor_index = 1
        self.events, self.attempts, self.flips = [], [], []
        self.pending = deque()
        self.arrived: set[int] = set()
        self.attempt_for: dict[int, int] = {}
        self.physicals, self.live, self.lanes = {}, {}, {}
        self.epochs: Counter = Counter()
        self.transition = None
        self.lineage = []
        self.ladder = ladder
        self.deployment = {"instances": copy.deepcopy(initial_instances), "cpu_te": copy.deepcopy(case.source["cpu_te"])}
        self.level = ladder.level_of(initial_instances) if ladder else None
        self.active_bin = settings.short_output_tokens if not self.level else settings.long_output_tokens
        self.converted: list[tuple[dict, list[str]]] = []   # (donor raw, launched PE uids), for ladder down-steps
        source_pe = {raw["id"] for raw in case.source["instances"] if "PE" in raw["stages"]}
        initial_ids = {raw["id"] for raw in initial_instances}
        self.base_pe = source_pe if source_pe <= initial_ids else {raw["id"] for raw in initial_instances if "PE" in raw["stages"]}
        self.gpu_set = {(raw["node"], g) for raw in initial_instances for g in raw["gpu_ids"]}
        self.parked = {stage: deque() for stage in STAGES}
        self.level_log = [(0.0, self.level)]
        for raw in initial_instances:
            self.create_physical(raw, 0, ready=True)
        for index in range(case.source["cpu_te"]["instances"]):
            raw = {"id": f"cpu-te-{index + 1:03d}", "node": "CPU", "gpu_ids": [], "hardware": "CPU", "template": "TE_CPU",
                   "bundle_size": 0, "stages": {"TE": {"latency_s": case.source["cpu_te"]["latency_s"]}}}
            self.create_physical(raw, 0, ready=True)
        if ladder is not None and self.level:
            for donor, rep_ids in ladder.conversions[self.level]:
                self.converted.append((copy.deepcopy(donor), [self.live[i].uid for i in rep_ids]))
        for request in self.requests.values():
            self.schedule(request.arrival_s, "arrival", {"request": request.id})
        self.schedule_tick(self.period_ticks, "monitor", {})
        original = self.monitor.complete_pe

        def hook(time, lane, request_id, output):
            original(time, lane, request_id, output)
            self.controller.observe_pe(time, output)
        self.monitor.complete_pe = hook
        self.controller = controller
        controller.bind(self)

    @property
    def period(self) -> float:
        return self.settings.monitor_period_s or 10.0

    # ------------------------------------------------------------------ helpers used by controllers
    def arrivals_between(self, lo_s: float, hi_s: float) -> int:
        return bisect.bisect_right(self.arrival_ticks, ticks(hi_s)) - bisect.bisect_right(self.arrival_ticks, ticks(lo_s))

    def waiting_total(self) -> int:
        return sum(len(l.waiting()) for l in self.lanes.values() if l.state != "retired") + sum(len(q) for q in self.parked.values())

    def oldest_wait_s(self, stage: str) -> float:
        oldest = 0.0
        for lane in self.lanes.values():
            if lane.stage != stage or lane.state == "retired":
                continue
            for rid in lane.waiting():
                oldest = max(oldest, self.clock - self.attempts[self.attempt_for[rid]]["enter_s"])
        return oldest

    def idle_since(self, physical) -> float | None:
        """Time since when every lane of this physical instance has been idle (None if busy now)."""
        last = physical.ready_s or physical.created_s
        for uid in physical.lanes:
            lane = self.lanes[uid]
            if lane.current or lane.waiting():
                return None
            if lane.history:
                end = lane.history[-1].end_s
                last = max(last, end if end is not None else self.clock)
        return last

    # ------------------------------------------------------------------ routing with parking
    def route(self, request_id: int, recovery: bool, reason: str) -> None:
        stage = self.requests[request_id].stage
        if not any(l.stage == stage and l.ready for l in self.lanes.values()):
            self.parked[stage].append((request_id, recovery, reason))
            self.emit("parked", time_s=self.clock, request_id=request_id, stage=stage, reason=reason)
            return
        super().route(request_id, recovery, reason)

    def unpark(self) -> None:
        for stage, queue in self.parked.items():
            if queue and any(l.stage == stage and l.ready for l in self.lanes.values()):
                while queue:
                    self.pending.append(queue.popleft())

    # ------------------------------------------------------------------ monitor and decisions
    def monitor_tick(self) -> None:
        if self.completed == len(self.requests):
            return
        self.monitor.maintain(self.clock)
        for physical in list(self.live.values()):
            for uid in physical.lanes:
                self.monitor.sample(self.lanes[uid], self.clock, self.active_bin)
        decision = self.controller.tick(self.clock)
        self.emit("monitor", time_s=self.clock, level=self.level, transition_in_progress=self.transition is not None,
                  controller=self.controller.state(), decision=decision)
        if decision is not None and self.transition is None:
            self.begin_transition(decision)
        self.monitor_index = self.clock_tick // self.period_ticks + 1
        self.schedule_tick(self.monitor_index * self.period_ticks, "monitor", {})

    def ready_candidates(self, recipe) -> list:
        return sorted((p for p in self.live.values() if p.state == "ready" and p.raw["hardware"] == recipe.hardware
                       and p.raw["template"] == recipe.source_template and p.raw["bundle_size"] == recipe.width
                       and all(self.lanes[u].ready for u in p.lanes)), key=lambda p: p.raw["id"])

    def plan_groups(self, decision: dict) -> tuple[list[ConversionGroup], dict]:
        fid = len(self.flips)
        selection = {"policy": self.spec.source_selection}
        groups = []
        if decision["kind"] == "ladder":
            recipe = self.ladder.recipe
            k, k2 = self.level, decision["to_level"]
            if k2 > k:
                n = k2 - k
                if decision.get("sources"):
                    chosen = [self.physicals[u] for u in decision["sources"]]
                    picks = [(p.raw, recipe.replacements(p.raw), p.uid) for p in chosen]
                elif self.spec.source_selection == "fixed":
                    cands = self.ready_candidates(recipe)
                    if len(cands) < n:
                        raise RuntimeError("Not enough ready donors")
                    picks = [(p.raw, recipe.replacements(p.raw), p.uid) for p in cands[:n]]
                else:
                    case = SimpleNamespace(recipes=(replace(recipe, quantity=n),))
                    picks, selection = choose_forward(case, list(self.live.values()), self.lanes, self.estimator, self.clock,
                                                      self.active_bin, self.observe, self.emit, policy=self.spec.source_selection,
                                                      rng=self.source_selection_rng, backend=self.spec.source_backend)
                for i, (original, targets, uid) in enumerate(picks):
                    groups.append(ConversionGroup(f"flip-{fid}-group-{i}", copy.deepcopy(original), targets, [uid]))
            elif k2 < k:
                n = k - k2
                entries = list(self.converted)
                if decision.get("sources"):
                    want = set(decision["sources"])
                    revert = [e for e in entries if set(e[1]) & want]
                elif self.spec.source_selection == "fixed" or n == len(entries):
                    revert = entries[-n:] if self.spec.source_selection == "fixed" else entries
                    srcs = [self.physicals[u] for e in revert for u in e[1]]
                    selection = score_sources(srcs, list(self.live.values()), self.lanes, self.estimator, self.clock, self.active_bin, self.observe)
                else:
                    best = None
                    for combo in itertools.combinations(range(len(entries)), n):
                        srcs = [self.physicals[u] for i in combo for u in entries[i][1]]
                        score = score_sources(srcs, list(self.live.values()), self.lanes, self.estimator, self.clock, self.active_bin, self.observe)
                        if score["feasible"]:
                            key = (score["score_s"], combo)
                            if best is None or key < best[0]:
                                best = (key, combo, score)
                    if best is None:
                        raise RuntimeError("No feasible reverse source set")
                    revert = [entries[i] for i in best[1]]
                    selection = best[2]
                if len(revert) != n:
                    raise RuntimeError("Reverse selection size mismatch")
                for i, (original, uids) in enumerate(revert):
                    groups.append(ConversionGroup(f"flip-{fid}-group-{i}", copy.deepcopy(original), [copy.deepcopy(original)], list(uids)))
            else:
                raise RuntimeError("Empty ladder transition")
        elif decision["kind"] == "deployment":
            target = decision["target_instances"]
            live = {placement_key(p.raw): p for p in self.live.values() if p.raw["hardware"] != "CPU"}
            want = {placement_key(r): r for r in target}
            removed = [p for key, p in live.items() if key not in want]
            added = [r for key, r in want.items() if key not in live]
            # connected components of the GPU-overlap graph between removed and added placements
            items = [("r", p.raw["node"], set(p.raw["gpu_ids"]), p) for p in removed] + [("a", r["node"], set(r["gpu_ids"]), r) for r in added]
            parent = list(range(len(items)))

            def find(i):
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i
            for i, j in itertools.combinations(range(len(items)), 2):
                if items[i][1] == items[j][1] and items[i][2] & items[j][2]:
                    parent[find(i)] = find(j)
            comps = {}
            for i in range(len(items)):
                comps.setdefault(find(i), []).append(items[i])
            for gi, comp in enumerate(sorted(comps.values(), key=lambda c: min(min(x[2]) for x in c))):
                sources = [x[3] for x in comp if x[0] == "r"]
                targets = [copy.deepcopy(x[3]) for x in comp if x[0] == "a"]
                if not sources:
                    raise RuntimeError("Target placement on a free GPU is not supported")
                groups.append(ConversionGroup(f"flip-{fid}-group-{gi}", copy.deepcopy(sources[0].raw), targets, [p.uid for p in sources]))
        else:
            raise ValueError(decision["kind"])
        return groups, selection

    def begin_transition(self, decision: dict) -> None:
        groups, selection = self.plan_groups(decision)
        if not groups:
            return
        to_level = decision.get("to_level")
        if decision["kind"] == "ladder":
            direction = "add_pe" if to_level > self.level else "remove_pe"
            target_bin = self.settings.long_output_tokens if to_level > 0 else self.settings.short_output_tokens
        else:
            direction = "redeploy"
            target_bin = self.active_bin
        record = {"flip_id": len(self.flips), "kind": decision["kind"], "direction": direction, "detected_s": self.clock,
                  "from_level": self.level, "to_level": to_level, "reason": decision.get("reason"), "migrate": self.spec.migrate,
                  "controller_state": self.controller.state(), "selection": selection, "groups": [], "completed_s": None,
                  "target_bin": target_bin}
        self.flips.append(record)
        self.transition = Transition(record["flip_id"], target_bin, groups, record)
        self.transition.decision = decision
        for group in groups:
            grec = {"group_id": group.id, "node": group.original["node"], "gpu_ids": sorted({g for u in group.sources for g in self.physicals[u].raw["gpu_ids"]}),
                    "source_uids": group.sources, "source_templates": [self.physicals[u].raw["template"] for u in group.sources],
                    "target_templates": [t["template"] for t in group.targets], "safe_boundaries_s": {}, "actual_safe_s": {},
                    "migrated_waiting": {s: [] for s in STAGES}, "migrated_running": {s: [] for s in STAGES},
                    "finished_in_place": {s: [] for s in STAGES}, "launch_started_s": None, "targets": [], "ready_s": None}
            record["groups"].append(grec)
            for uid in group.sources:
                physical = self.physicals[uid]
                if physical.state != "ready":
                    raise RuntimeError("Converting a non-ready source")
                if physical.raw["id"] in self.base_pe and not self.spec.allow_pe_conversion:
                    raise RuntimeError("Attempt to convert an original PE")
                physical.state = "draining"
                for lane_id in physical.lanes:
                    lane = self.lanes[lane_id]
                    lane.state = "draining"
                    if lane.current is None:
                        grec["safe_boundaries_s"][lane_id] = self.clock
                        grec["actual_safe_s"][lane_id] = self.clock
                    elif self.spec.migrate:
                        grec["safe_boundaries_s"][lane_id] = lane.current.boundary(self.clock)
                    else:
                        grec["safe_boundaries_s"][lane_id] = lane.current.finish_s
        self.emit("flip_begin", time_s=self.clock, **{k: v for k, v in record.items() if k != "controller_state"})
        for group in groups:
            for uid in group.sources:
                for lane_id in self.physicals[uid].lanes:
                    lane = self.lanes[lane_id]
                    while lane.waiting():
                        request_id = (lane.recovery if lane.recovery else lane.queue).popleft()
                        request = self.requests[request_id]
                        attempt = self.attempts[self.attempt_for.pop(request_id)]
                        attempt.update(exit_s=self.clock, exit_reason="migrated_waiting", executed_service_s=0.0,
                                       generated_on_exit=request.generated, steps_on_exit=request.steps)
                        self.emit("queue_exit", time_s=self.clock, **attempt)
                        self.group_record(group)["migrated_waiting"][lane.stage].append(request_id)
                        request.owner = None
                        self.pending.append((request_id, False, "waiting_migration"))
                    if lane.current and lane.stage in ("PE", "DiT") and self.spec.migrate:
                        self.schedule_tick(lane.current.boundary_tick(self.clock_tick), "boundary", {"lane": lane.uid, "version": lane.version})
        self.check_groups()

    def record_safe_lane(self, lane, request_id, *, migrated):
        if self.transition is not None and lane.state == "draining" and not migrated:
            group = next(g for g in self.transition.groups if lane.physical_uid in g.sources)
            self.group_record(group)["finished_in_place"][lane.stage].append(request_id)
        super().record_safe_lane(lane, request_id, migrated=migrated)

    def launch_group(self, payload: dict) -> None:
        if self.transition is None or self.transition.id != payload["flip"]:
            return
        group = next(g for g in self.transition.groups if g.id == payload["group"])
        record = self.group_record(group)
        record["launch_started_s"] = self.clock
        if set(record["actual_safe_s"]) != set(record["safe_boundaries_s"]):
            raise RuntimeError("Launching a group without every module's actual safe time")
        for uid in group.sources:
            physical = self.physicals[uid]
            for lane_id in physical.lanes:
                lane = self.lanes[lane_id]
                if lane.current or lane.waiting():
                    raise RuntimeError("A GPU group launched before all its modules were safe")
                lane.state = "retired"
                lane.version += 1
            physical.state, physical.retired_s = "retired", self.clock
            del self.live[physical.raw["id"]]
            self.emit("instance_retired", time_s=self.clock, instance_uid=uid)
        for raw in group.targets:
            physical = self.create_physical(raw, self.clock, ready=False)
            group.launched.append(physical.uid)
            optimized = self.spec.startup_optimized(raw["stages"])
            delay = self.case.profiles.startup(raw, optimized) * self.spec.startup_scale
            delay_ticks = ticks(delay, positive=delay != 0)
            delay = seconds(delay_ticks)
            target_record = {"instance_uid": physical.uid, "placement_id": raw["id"], "template": raw["template"], "startup_s": delay,
                             "launch_started_s": self.clock, "ready_s": None, "startup_mode": self.spec.startup_mode,
                             "optimized": optimized, "startup_scale": self.spec.startup_scale}
            record["targets"].append(target_record)
            self.emit("launch_start", time_s=self.clock, group_id=group.id, **target_record)
            self.schedule_tick(self.clock_tick + delay_ticks, "ready", {"physical": physical.uid, "group": group.id, "flip": self.transition.id})

    def ready(self, payload: dict) -> None:
        if self.transition is None or self.transition.id != payload["flip"]:
            return
        group = next(g for g in self.transition.groups if g.id == payload["group"])
        physical = self.physicals[payload["physical"]]
        if physical.state != "launching":
            raise RuntimeError("Duplicate launch completion")
        physical.state, physical.ready_s = "ready", self.clock
        for lane_id in physical.lanes:
            self.lanes[lane_id].state = "ready"
        record = self.group_record(group)
        next(r for r in record["targets"] if r["instance_uid"] == physical.uid)["ready_s"] = self.clock
        self.emit("instance_ready", time_s=self.clock, instance_uid=physical.uid, group_id=group.id)
        if all(self.physicals[uid].state == "ready" for uid in group.launched):
            group.finished = True
            record["ready_s"] = self.clock
        if all(g.finished for g in self.transition.groups):
            tr = self.transition
            decision = tr.decision
            if decision["kind"] == "ladder":
                if decision["to_level"] > self.level:
                    self.converted += [(copy.deepcopy(g.original), list(g.launched)) for g in tr.groups]
                else:
                    gone = {u for g in tr.groups for u in g.sources}
                    self.converted = [e for e in self.converted if not set(e[1]) & gone]
                self.level = decision["to_level"]
            live = [p.raw for p in self.live.values() if p.raw["hardware"] != "CPU"]
            self.deployment["instances"] = copy.deepcopy(live)
            if decision["kind"] == "deployment":
                if "virtual_level" in decision:          # pave|indep_plan: controller keeps its ladder-level bookkeeping
                    self.level = decision["virtual_level"]
                    self.virtual_level = True
                else:
                    self.level = self.ladder.level_of(live) if self.ladder else None
            self.active_bin = tr.target_bin
            tr.record["completed_s"] = self.clock
            tr.record["to_level"] = self.level
            self.level_log.append((self.clock, self.level))
            self.emit("flip_complete", time_s=self.clock, flip_id=tr.id, level=self.level)
            self.transition = None
            self.check_endpoint()
            self.controller.on_complete(tr.record)
        self.unpark()

    def check_endpoint(self) -> None:
        actual = [p.raw for p in self.live.values() if p.raw["hardware"] != "CPU"]
        if self.level is not None and self.ladder is not None and not getattr(self, "virtual_level", False):
            expected = self.ladder.levels[self.level]["instances"]
            if template_counts(actual) != template_counts(expected):
                raise RuntimeError("Live layout differs from its ladder level")
        occupied = [(i["node"], g) for i in actual for g in i["gpu_ids"]]
        if len(occupied) != len(set(occupied)) or set(occupied) != self.gpu_set:
            raise RuntimeError("Live layout does not cover the original GPUs exactly once")
        for stage in ("PE", "TE", "DiT", "VAE"):
            if not any(stage in p.raw["stages"] for p in self.live.values() if p.state == "ready"):
                raise RuntimeError(f"No ready {stage} instance after a transition")

    def check_state(self) -> None:
        owners, occupied = {}, set()
        for physical in self.live.values():
            for gpu in physical.raw["gpu_ids"]:
                location = physical.raw["node"], gpu
                if location in occupied:
                    raise RuntimeError("Two live physical instances own the same GPU")
                occupied.add(location)
            for uid in physical.lanes:
                lane = self.lanes[uid]
                if lane.current is not None and lane.state == "launching":
                    raise RuntimeError("A launching lane is executing")
                ids = lane.waiting() + ((lane.current.request_id,) if lane.current else ())
                for request_id in ids:
                    if request_id in owners or self.requests[request_id].owner != uid:
                        raise RuntimeError("Request has duplicate or inconsistent ownership")
                    if self.requests[request_id].stage != lane.stage:
                        raise RuntimeError("Request resides in the wrong module")
                    owners[request_id] = uid
        if not self.spec.allow_pe_conversion and not self.base_pe <= set(self.live):
            raise RuntimeError("Restricted flip modified original PE")
        parked = {rid for q in self.parked.values() for rid, _, _ in q}
        for request_id in self.arrived:
            request = self.requests[request_id]
            held = request_id in owners or request_id in parked
            if held == (request.finished_s is not None):
                raise RuntimeError("Arrived request is lost or both owned and complete")
            if not 0 <= request.generated <= request.output_tokens or not 0 <= request.steps <= 50:
                raise RuntimeError("Request progress is outside valid bounds")
        if self.completed < len(self.arrived) and not any(lane.current for lane in self.lanes.values()) and self.transition is None:
            raise RuntimeError("Unfinished requests cannot make execution progress")

    def run(self) -> dict:
        result = super().run()
        result["simulation_semantics"] = {**SEMANTICS, "arrival_mode": "explicit_request_list", "engine": "osdi27"}
        result["level_log"] = self.level_log
        result["final_level"] = self.level
        return result
