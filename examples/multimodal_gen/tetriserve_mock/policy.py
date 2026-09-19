"""Clock/profile adapters and validation; no replacement scheduling heuristic."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

from ddit_mock_simulator import DDiTProfile, SimRequest

from .inputs import InputConfig
from .requests import UnScheduledRequest
from .upstream import SIM_TIME, UpstreamPlanner

UPSTREAM_COMMIT = "414ec2956c09466ccd7842fda9851511462bd42a"
POLICY = "tetriserve"
RESOLUTION_SHAPES = {"720p": (720, 1280), "2k": (1152, 2048)}


class SchedulingError(RuntimeError):
    """The published policy produced an invalid or non-progressing plan."""


def validate_profile(profile: DDiTProfile, resolutions) -> None:
    for resolution in resolutions:
        if resolution not in RESOLUTION_SHAPES:
            raise ValueError(f"No explicit pixel shape for {resolution!r}")
        values = [profile.text_encoder_times.get(resolution)]
        for k in (1, 2, 4, 8):
            values.extend(
                [
                    profile.dit_step_times.get(resolution, {}).get(k),
                    profile.vae_times.get(resolution, {}).get(k),
                ]
            )
        if any(v is None or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError(
                f"Incomplete/non-positive TE/DiT/VAE profile: {resolution}"
            )
        if profile.opt_gpus_num.get(resolution) not in (1, 2, 4, 8):
            raise ValueError(f"Invalid opt-k for TE node selection: {resolution}")
    if profile.dit_step_num <= 0:
        raise ValueError("dit_step_num must be positive")


class ProfileEstimator:
    def __init__(self, profile: DDiTProfile):
        self.profile = profile
        self.by_pixels = {h * w: res for res, (h, w) in RESOLUTION_SHAPES.items()}

    def estimate_cost(
        self,
        *,
        bs,
        image_size,
        running_steps,
        gpu_num,
        fixed_gpu_num,
        is_text_encoding_time_included=False,
    ):
        if bs != 1 or gpu_num != fixed_gpu_num or is_text_encoding_time_included:
            raise ValueError("Only batch-one, DiT-only, fixed-k costs are supported")
        resolution = self.by_pixels[image_size]
        duration = self.profile.dit_step_times[resolution][gpu_num] * running_steps
        # Scheduling uses the product only; actual kernel U/R costs are in the profile.
        return gpu_num, 1, duration


class ReadyTracker:
    def __init__(self, requests):
        self.requests = requests

    def get_merged_requests(self):
        # Each original request has one batch item. No cross-request batching.
        return self.requests


def policy_request(req: SimRequest, profile: DDiTProfile) -> UnScheduledRequest:
    h, w = RESOLUTION_SHAPES[req.resolution]
    return UnScheduledRequest(
        req_id=req.request_id,
        sub_req_ids=[req.request_id],
        input_config=InputConfig(h, w, req.total_steps - req.cur_step),
        latent_length=1,
        arrival_time=req.arrival_time,
        origin_steps=[req.total_steps],
        latency_threshold=10 * profile.unit_slo(req.resolution, gpu_count=8),
    )


@dataclass(frozen=True)
class Dispatch:
    request_id: str
    ranks: tuple[int, ...]
    steps: int


class TetriServePlanner(UpstreamPlanner):
    """Instrument the unchanged source planner without affecting its choices."""

    def __init__(self, profile: DDiTProfile):
        super().__init__(ProfileEstimator(profile))
        self.profile = profile
        self.trace = {}

    def _compute_optimal_shapes(self, requests):
        result = super()._compute_optimal_shapes(requests)
        self.trace["initial_shapes"] = deepcopy(result)
        self.trace["candidates"] = [
            {
                "request_id": req.req_id,
                "remaining_steps": req.input_config.num_inference_steps,
                "deadline": req.arrival_time + req.latency_threshold,
                "remaining_deadline_s": req.arrival_time
                + req.latency_threshold
                - SIM_TIME.get(),
            }
            for req in requests
        ]
        return result

    def _calculate_round_duration(self, shape_state, requests):
        duration = super()._calculate_round_duration(shape_state, requests)
        self.trace["round_shapes"] = deepcopy(shape_state)
        self.trace["round_budget_s"] = duration
        return duration

    def _dynamic_programming_combo_search(self, *args, **kwargs):
        result = super()._dynamic_programming_combo_search(*args, **kwargs)
        combos = result[-1]
        self.trace["dp_combos"] = deepcopy(combos)
        ids = [combo[0] for combo in combos]
        if len(set(ids)) != len(ids):
            raise SchedulingError("Upstream DP reconstructed duplicate request indices")
        self.trace["dp_selected_count"] = result[2]
        self.trace["dp_rank_used"] = result[5]
        return result

    def _scale_up_ranks_to_fill_bubble(self, *args, **kwargs):
        result = super()._scale_up_ranks_to_fill_bubble(*args, **kwargs)
        self.trace["bubble_combos"] = deepcopy(result[1])
        return result

    def _adjust_steps_for_synchronization(self, *args, **kwargs):
        result = super()._adjust_steps_for_synchronization(*args, **kwargs)
        self.trace["synchronized_combos"] = deepcopy(result[0])
        return result

    def plan(self, now: float, free_ranks, ready_requests) -> list[Dispatch]:
        self.ranks = sorted(free_ranks)
        self.trace = {"time": now, "free_ranks": list(self.ranks)}
        if not self.ranks or not ready_requests:
            return []
        self.request_tracker = ReadyTracker(
            [policy_request(req, self.profile) for req in ready_requests]
        )
        token = SIM_TIME.set(now)
        try:
            blocks = self.dyn_slo_schedule_global()
            dispatches = []
            seen_requests, seen_ranks = set(), set()
            remaining = {
                req.request_id: req.total_steps - req.cur_step for req in ready_requests
            }
            for block in blocks:
                if len(block.requests) != 1:
                    raise SchedulingError("Unexpected cross-request batch")
                request = block.requests[0]
                req_id = request.req_ids[0]
                ranks = tuple(request.parallel_ranks)
                steps = request.end_step - request.start_step
                if (
                    req_id not in remaining
                    or req_id in seen_requests
                    or len(ranks) not in (1, 2, 4, 8)
                    or len(set(ranks)) != len(ranks)
                    or set(ranks) - set(self.ranks)
                    or seen_ranks.intersection(ranks)
                    or request.start_step != 0
                    or not 0 < steps <= remaining[req_id]
                    or request.input_config.num_inference_steps != steps
                    or list(block.begin_condition_ranks) != list(ranks)
                ):
                    raise SchedulingError(f"Invalid upstream block: {request!r}")
                seen_requests.add(req_id)
                seen_ranks.update(ranks)
                dispatches.append(Dispatch(req_id, ranks, steps))
            self.trace["dispatches"] = [
                {"request_id": d.request_id, "ranks": list(d.ranks), "steps": d.steps}
                for d in dispatches
            ]
            if not dispatches:
                raise SchedulingError(
                    "Upstream returned no blocks with ready requests and free ranks"
                )
            return dispatches
        finally:
            SIM_TIME.reset(token)
