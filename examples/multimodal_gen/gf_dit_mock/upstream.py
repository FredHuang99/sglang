# SPDX-License-Identifier: Apache-2.0
# Derived verbatim from SJTU-Liquid/GF-DiT runtime_v2/policies at:
# 442531e499891d4ffa654e87c076f03326a37b98
# edf_best_fit.py: dispatch, best-fit, finish estimate.
# edf_greedy.py: sticky placement and EDF ordering.
# Only import/base-class scaffolding is replaced by the CPU adapter.
from __future__ import annotations

import math
from typing import Any

from .policy_types import InferenceTask, ParallelSpec, TaskKind, TaskStatus

UPSTREAM_COMMIT = "442531e499891d4ffa654e87c076f03326a37b98"
METHOD_FINGERPRINTS = {
    "_take_dispatchable_tasks": "b6a885aa684a9e9f354a12a8820164d7f53ab3c3b4d147651cbdc806be170c8c",
    "_best_fit_sp": "20e29dbcdba06a40c1e95a37f495eb48a2c904a4023bbd980d7d3a7788cf2028",
    "_estimate_finish_ms": "79061960fb2606a0941b119e63068562ced600cacaaca2ae18b2da313eefb03d",
    "_pick_ranks_for_request": "fa4eaffba4d2c025f183cce1c84bc4868c331da2ee6ad20f6ae2a39a3244964e",
    "_request_sort_key": "bfee8f2a901a4db320726f9f27cd4755620417d85cafeec715bc3959b844eddd"
}

class UpstreamMethods:
    def _take_dispatchable_tasks(self):
        free_ranks = self._free_rank_set()
        trace_free0 = sorted(free_ranks) if self._dispatch_trace else None
        trace_inflight: list[str] = []
        ready: list[tuple[str, InferenceTask]] = []
        for request_id, queue in self.ready_by_request.items():
            if not queue:
                continue
            if self.request_inflight.get(request_id, 0) > 0:
                if self._dispatch_trace:
                    trace_inflight.append(request_id)
                continue
            ready.append((request_id, queue[0]))
        ready.sort(key=lambda rt: self._request_sort_key(rt[0]))

        out: list[InferenceTask] = []

        # Tasks pinned to an explicit group bypass best-fit; materialize them
        # eagerly so PASS 1 operates on the reduced free-rank budget.
        remaining_ready: list[tuple[str, InferenceTask]] = []
        for request_id, task in ready:
            if task.group_id is None:
                remaining_ready.append((request_id, task))
                continue
            placement = self._select_placement(task, free_ranks)
            if placement is None:
                continue
            group_id, ranks = placement
            self._dispatch_task(task, request_id, group_id, ranks)
            free_ranks.difference_update(ranks)
            out.append(task)

        # PASS 1: tentative sp_size per remaining request, no claims yet.
        plans: list[dict[str, Any]] = []
        budget = len(free_ranks)
        for request_id, task in remaining_ready:
            sp = self._best_fit_sp(request_id, task, budget)
            if sp is None:
                continue
            plans.append({"request_id": request_id, "task": task, "sp_size": sp})
            budget -= sp

        # PASS 2: redistribute remaining budget to most-urgent DiT placement
        # (plans preserves EDF order from remaining_ready).
        #
        # Only upgrade to a bigger SP if the cost model says it's actually
        # faster than the current SP for THIS request. For Qwen Image and
        # other small-latent workloads, wider SP can be SLOWER per step
        # because the GFC/NCCL collective overhead dominates the per-rank
        # compute savings (e.g., Qwen S@512x512: SP1 155ms, SP2 161ms, SP4
        # 192ms per step). Upgrading those to a wider SP both costs more
        # ranks AND makes the request itself slower -- pure loss.
        sorted_allowed_asc = sorted(self.allowed_sp_sizes)
        while budget > 0:
            grew = False
            for entry in plans:
                if entry["task"].kind not in self._DIT_TASK_KINDS:
                    continue
                cur = entry["sp_size"]
                request_id = entry["request_id"]
                cur_finish = self._estimate_finish_ms(request_id, cur)
                # Smallest bigger sp that BOTH fits the budget and is actually
                # faster than the current sp for this request.
                chosen = None
                for s in sorted_allowed_asc:
                    if s <= cur:
                        continue
                    delta = s - cur
                    if delta > budget:
                        break  # candidates are sorted; later are even larger
                    if self._estimate_finish_ms(request_id, s) < cur_finish:
                        chosen = s
                        break
                if chosen is None:
                    continue
                entry["sp_size"] = chosen
                budget -= chosen - cur
                grew = True
                break  # restart from most-urgent
            if not grew:
                break

        # PASS 3: materialize.
        for entry in plans:
            sp = entry["sp_size"]
            task = entry["task"]
            if task.kind in self._SINGLE_RANK_TASK_KINDS:
                ranks = (min(free_ranks),)
                group = self._ensure_group_for_ranks(
                    ranks=ranks,
                    supported_task_kinds=self._STANDARD_TASK_KINDS,
                )
            else:
                ranks = self._pick_ranks_for_request(
                    entry["request_id"], sp, free_ranks
                )
                group = self._ensure_group_for_ranks(
                    ranks=ranks,
                    supported_task_kinds=self._DIT_TASK_KINDS,
                )
            free_ranks.difference_update(ranks)
            self._dispatch_task(task, entry["request_id"], group.group_id, ranks)
            out.append(task)
        if self._dispatch_trace:
            self._emit_dispatch_trace(trace_free0, ready, out, trace_inflight)
        return out

    def _best_fit_sp(
        self,
        request_id: str,
        task: InferenceTask,
        budget: int,
    ) -> int | None:
        if budget <= 0:
            return None
        if task.kind in self._SINGLE_RANK_TASK_KINDS:
            sp = 1 if 1 in self.allowed_sp_sizes else min(self.allowed_sp_sizes)
            return sp if sp <= budget else None
        if task.kind not in self._DIT_TASK_KINDS:
            return None
        candidates = sorted(s for s in self.allowed_sp_sizes if s <= budget)
        if not candidates:
            return None
        meta = self.request_meta.get(request_id)
        if (
            meta is None
            or not math.isfinite(meta.deadline_ms)
            or self.task_runtime_estimator is None
        ):
            # Degrade to parent's largest-fit.
            return candidates[-1]
        for sp in candidates:
            if self._estimate_finish_ms(request_id, sp) <= meta.deadline_ms:
                return sp
        # No sp meets the deadline (request is doomed): pick the sp that
        # FINISHES SOONEST per the cost model, not blindly the largest or
        # smallest. Cost-aware argmin gives S -> SP1 (narrow is fastest for
        # small, avoids wide-SP waste) and L -> SP4 (wide is fastest for large,
        # clears the doomed job from the system ASAP). Largest-fit over-widens L
        # to SP8 (slower than SP4); smallest-fit under-widens L to SP1 (much
        # slower). argmin is the least-bad on both axes.
        return min(candidates, key=lambda s: self._estimate_finish_ms(request_id, s))

    def _estimate_finish_ms(self, request_id: str, sp_size: int) -> float:
        meta = self.request_meta.get(request_id)
        if meta is None or self.task_runtime_estimator is None:
            return math.inf
        sp1 = ParallelSpec(tp=1, sp=1, cfg=1)
        dit_spec = ParallelSpec(tp=1, sp=sp_size, cfg=1)
        total_ms = 0.0
        for t in self._request_tasks.get(request_id, ()):
            if t.status == TaskStatus.FINISHED:
                continue
            kind = t.kind
            if kind == TaskKind.DIT_STEP_CHUNK:
                chunk_steps = 1
                if t.step_range is not None:
                    chunk_steps = max(1, t.step_range.end - t.step_range.start)
                stage = str(t.payload.get("cost_model_stage") or "dit_step_chunk")
                total_ms += self._safe_estimate(
                    dit_spec, meta.latent_seq_len, stage,
                ) * chunk_steps
            elif kind == TaskKind.DIT_PREPARE:
                total_ms += self._safe_estimate(
                    dit_spec, meta.latent_seq_len, "dit_prepare",
                )
            elif kind == TaskKind.TIMESTEP_PREPARE:
                total_ms += self._safe_estimate(
                    dit_spec, meta.num_steps, "timestep_prepare",
                )
            elif kind == TaskKind.TEXT_ENCODE:
                total_ms += self._safe_estimate(sp1, meta.text_seq_len, "text_encode")
            elif kind == TaskKind.VAE_DECODE:
                total_ms += self._safe_estimate(sp1, meta.voxels, "vae_decode")
            elif kind == TaskKind.FINALIZE:
                total_ms += self._safe_estimate(sp1, 1, "finalize")
        return self.now_ms + total_ms

    def _pick_ranks_for_request(
        self,
        request_id: str,
        sp_size: int,
        free_ranks: set[int],
    ) -> tuple[int, ...]:
        # Pick `sp_size` ranks for this request, preferring the same set the
        # request's previous task ran on when it is still entirely free at the
        # same width. Without this, a request that just finished a DiT chunk on
        # rank 2 gets re-dispatched to rank 0 the next tick (because the free
        # set's lowest is 0) -- forcing the artifact to migrate 2->0 even
        # though rank 2 stayed free. Under heavy load (edf_best_fit case) that
        # gratuitous churn dominates the migration count: measured 2026-05-23,
        # best_fit without stickiness ran 227 migrations vs greedy's 201 in
        # the same 4-GPU run, costing ~6 extra S-class SLO misses.
        last_group_id = self.request_last_group.get(request_id)
        if last_group_id is not None:
            try:
                last_ranks = tuple(self.topology.get_group(last_group_id).ranks)
            except (KeyError, AttributeError):
                last_ranks = ()
            if (
                len(last_ranks) == sp_size
                and set(last_ranks).issubset(free_ranks)
            ):
                return last_ranks
        return tuple(sorted(free_ranks)[:sp_size])

    def _request_sort_key(self, request_id: str) -> tuple[float, int, float, int, str]:
        meta = self.request_meta.get(request_id)
        if meta is None:
            return (math.inf, 0, 0.0, 0, request_id)
        return (meta.deadline_ms, -meta.priority, meta.arrival_ms, meta.order, request_id)
