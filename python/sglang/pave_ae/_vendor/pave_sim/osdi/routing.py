"""Routing policies added for the OSDI'27 baselines (the archived three live in pave_sim.scheduling).

shortest_queue : join the shortest queue, counting the request in service (Splitwise JSQ; SGLang max_free_slots).
              The archived least_waiting counts only waiting requests, so a busy instance with an empty queue ties
              with an idle one; it is kept for regression runs only.
round_robin : Cornserve task manager (index = counter % #executors, per stage).
iwrr        : Helix interleaved weighted round-robin; weight = planned capacity of the instance for that stage
              (smooth weighted round-robin, which spreads picks without bursts).
"""
from __future__ import annotations

from ..scheduling import Scheduler


class OsdiScheduler(Scheduler):
    def __init__(self, name, estimator, seed, weight_fn=None):
        super().__init__(name if name in ("least_waiting", "estimated_completion", "capacity_weighted") else "least_waiting", estimator, seed)
        self.policy = name
        self.weight_fn = weight_fn
        self.rr = {}
        self.current_weight = {}

    def choose(self, candidates, incoming, now, active_bin, observe):
        if self.policy in ("least_waiting", "estimated_completion", "capacity_weighted"):
            self.name = self.policy
            return super().choose(candidates, incoming, now, active_bin, observe)
        ready = sorted((lane for lane in candidates if lane.ready), key=lambda lane: lane.order)
        if not ready:
            raise RuntimeError("No ready, non-draining instance can accept this stage")
        stage = ready[0].stage
        if self.policy == "shortest_queue":
            scores = [len(lane.waiting()) + (1 if lane.current else 0) for lane in ready]
            best = min(range(len(ready)), key=lambda i: (scores[i], ready[i].order))
            return ready[best], [{"lane": lane.uid, "score": sc} for lane, sc in zip(ready, scores)]
        if self.policy == "round_robin":
            index = self.rr.get(stage, 0) % len(ready)
            self.rr[stage] = self.rr.get(stage, 0) + 1
            return ready[index], [{"lane": lane.uid, "rr_index": i} for i, lane in enumerate(ready)]
        if self.policy == "iwrr":
            weights = [self.weight_fn(lane) for lane in ready]
            total = sum(weights)
            for lane, w in zip(ready, weights):
                self.current_weight[lane.uid] = self.current_weight.get(lane.uid, 0.0) + w
            best = max(range(len(ready)), key=lambda i: (self.current_weight[ready[i].uid], -ready[i].order))
            self.current_weight[ready[best].uid] -= total
            return ready[best], [{"lane": lane.uid, "weight": w} for lane, w in zip(ready, weights)]
        raise ValueError(f"Unknown routing policy {self.policy}")
