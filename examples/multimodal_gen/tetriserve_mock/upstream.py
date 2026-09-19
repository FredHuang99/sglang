"""CPU-only extraction of TetriServe's published DP scheduler.

Copyright (c) 2025 Runyu Lu. MIT license: see LICENSE in this directory.
Source: DiT-Serving/TetriServe, commit 414ec2956c09466ccd7842fda9851511462bd42a.
The methods below are verbatim source excerpts (see SOURCE.md).
Only imports, construction, the profile adapter and clock/GPU shims are local.
Do not fix source policy behavior silently: fail validation in the outer adapter.
"""

from __future__ import annotations

import logging
import math
import time
from contextvars import ContextVar
from copy import deepcopy
from typing import Dict, List, Tuple

import networkx as nx

from .requests import (
    ScheduledRequests,
    ScheduledRequestsBlock,
    ScheduledRequestsBlockCache,
    UnScheduledRequest,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())
SLO_TOLERANCE = 0.07
SIM_TIME = ContextVar("tetriserve_sim_time", default=0.0)


def get_current_time():
    return SIM_TIME.get()


def get_gpu_name():
    return "A100"


class UpstreamPlanner:
    def __init__(self, estimator):
        self.e2e_cost_estimator = estimator
        self.ranks = []
        self.running_requests = set()
        self.scheduled_requests = {}
        self.request_tracker = None
        self.schedule_cache = ScheduledRequestsBlockCache()
        self.schedule_logic = "dyn_slo_schedule_global_dp"

    def get_split_batch(self, batch_size, seq_len, gpu_num):
        if batch_size != 1:
            raise ValueError("The common-backend experiment only supports batch size 1")
        return 1, gpu_num

    def get_optimal_shape(self, current_world_size: int, unscheduled_req: UnScheduledRequest, num_inference_steps: int = None) -> Tuple[float, List[Tuple[int, int]], float]:
        """
        Find optimal GPU allocation shape for a request.

        Find the optimal allocation of inference steps across
        different GPU configurations (1, 2, 4, 8 GPUs) to minimize total GPU-hours while
        meeting latency constraints.

        Args:
            current_world_size (int): Number of available GPUs
            unscheduled_req (UnScheduledRequest): Request to schedule
            num_inference_steps (int, optional): Number of inference steps.
                                               If None, uses request's num_inference_steps

        Returns:
            Tuple[float, List[Tuple[int, int]], float]:
                - Total GPU hours required
                - List of (gpu_count, steps) tuples for optimal allocation
                - Total execution time
        """
        if num_inference_steps is None:
            num_inference_steps = unscheduled_req.input_config.num_inference_steps

        batch_size = unscheduled_req.input_config.batch_size
        image_size = unscheduled_req.input_config.height * unscheduled_req.input_config.width
        latency_threshold = unscheduled_req.latency_threshold + unscheduled_req.arrival_time - get_current_time()

        # Get execution times for each GPU configuration (reused by both C++ and Python)
        time_1gpu = self._get_time_per_step(batch_size, image_size, 1)
        time_2gpu = self._get_time_per_step(batch_size, image_size, 2)
        time_4gpu = self._get_time_per_step(batch_size, image_size, 4)
        time_8gpu = self._get_time_per_step(batch_size, image_size, 8)

        return self.get_optimal_shape_python(
            unscheduled_req.req_id,
            current_world_size,
            num_inference_steps,
            latency_threshold,
            time_1gpu,
            time_2gpu,
            time_4gpu,
            time_8gpu,
        )

    def get_optimal_shape_python(
        self,
        req_id: int,
        current_world_size: int,
        num_inference_steps: int,
        latency_threshold: float,
        time_1gpu: float,
        time_2gpu: float,
        time_4gpu: float,
        time_8gpu: float,
    ) -> Tuple[float, List[Tuple[int, int]], float]:
        """
        Python implementation of optimal shape finding algorithm.

        Uses dynamic programming to find the optimal allocation of inference steps across
        different GPU configurations to minimize total GPU-hours while meeting latency constraints.

        Now includes a minimum step constraint to ensure each GPU configuration gets enough
        work to justify the communication and synchronization overhead.

        Args:
            current_world_size (int): Number of available GPUs
            num_inference_steps (int): Total number of inference steps to schedule
            latency_threshold (float): Maximum allowed latency in seconds
            time_1gpu (float): Time per step for single GPU configuration
            time_2gpu (float): Time per step for 2-GPU configuration
            time_4gpu (float): Time per step for 4-GPU configuration
            time_8gpu (float): Time per step for 8-GPU configuration

        Returns:
            Tuple[float, List[Tuple[int, int]], float]:
                - Total GPU hours required
                - List of (gpu_count, steps) tuples for optimal allocation
                - Total execution time
        """
        # Minimum steps required for each GPU configuration to justify overhead
        if get_gpu_name() == "H100_HBM3":
            MIN_STEPS_PER_CONFIG = 4
        else:
            MIN_STEPS_PER_CONFIG = 1

        best_gpu_hour = float("inf")
        best_shape = [0, 0, 0, 0]
        best_total_time = float("inf")

        failed_gpu_hour = float("inf")
        failed_shape = [0, 0, 0, 0]
        failed_total_time = float("inf")

        # Execution times per step for each GPU configuration
        times_per_step = [time_1gpu, time_2gpu, time_4gpu, time_8gpu]
        gpu_counts = [1, 2, 4, 8]

        for r1 in range(0, num_inference_steps + 1):
            for r2 in range(0, num_inference_steps - r1 + 1):
                for r4 in range(0, num_inference_steps - r1 - r2 + 1):
                    r8 = num_inference_steps - r1 - r2 - r4
                    rank_shape = [r1, r2, r4, r8]

                    # Check basic constraints
                    if r8 < 0:
                        continue
                    if r2 + r4 + r8 > 0 and current_world_size < 2:
                        continue
                    if r4 + r8 > 0 and current_world_size < 4:
                        continue
                    if r8 > 0 and current_world_size < 8:
                        continue

                    # Apply minimum step constraint: if a configuration is used, it needs minimum steps
                    if r1 > 0 and r1 < MIN_STEPS_PER_CONFIG:
                        continue
                    if r2 > 0 and r2 < MIN_STEPS_PER_CONFIG:
                        continue
                    if r4 > 0 and r4 < MIN_STEPS_PER_CONFIG:
                        continue
                    if r8 > 0 and r8 < MIN_STEPS_PER_CONFIG:
                        continue

                    # Check if configurations are available (use -1 to indicate unavailable)
                    skip = False
                    for i, (steps, time_per_step) in enumerate(zip(rank_shape, times_per_step)):
                        if steps > 0 and time_per_step < 0:
                            skip = True
                            break
                    if skip:
                        continue

                    # Calculate times using precomputed values
                    r1_time = 0 if r1 == 0 else time_1gpu * r1
                    r2_time = 0 if r2 == 0 else time_2gpu * r2
                    r4_time = 0 if r4 == 0 else time_4gpu * r4
                    r8_time = 0 if r8 == 0 else time_8gpu * r8

                    total_time = r1_time + r2_time + r4_time + r8_time
                    total_gpu_hour = r1_time + r2_time * 2 + r4_time * 4 + r8_time * 8

                    # if total_time / num_inference_steps * (num_inference_steps + 1) > latency_threshold:
                    if total_time > latency_threshold:
                        # Cannot meet latency requirement
                        if total_time < failed_total_time:
                            failed_gpu_hour = total_gpu_hour
                            failed_shape = rank_shape
                            failed_total_time = total_time
                        continue

                    if total_gpu_hour < best_gpu_hour:
                        best_gpu_hour = total_gpu_hour
                        best_shape = rank_shape
                        best_total_time = total_time

        # If no valid solution found with minimum step constraint, try without it
        if best_gpu_hour == float("inf"):
            logger.info(
                f"No solution found with minimum {MIN_STEPS_PER_CONFIG} steps for req id {req_id}, trying without constraint..."
            )

            for r1 in range(0, num_inference_steps + 1):
                for r2 in range(0, num_inference_steps - r1 + 1):
                    for r4 in range(0, num_inference_steps - r1 - r2 + 1):
                        r8 = num_inference_steps - r1 - r2 - r4
                        rank_shape = [r1, r2, r4, r8]

                        # Check basic constraints only (no minimum step constraint)
                        if r8 < 0:
                            continue
                        if r2 + r4 + r8 > 0 and current_world_size < 2:
                            continue
                        if r4 + r8 > 0 and current_world_size < 4:
                            continue
                        if r8 > 0 and current_world_size < 8:
                            continue

                        # Check if configurations are available
                        skip = False
                        for i, (steps, time_per_step) in enumerate(zip(rank_shape, times_per_step)):
                            if steps > 0 and time_per_step < 0:
                                skip = True
                                break
                        if skip:
                            continue

                        # Calculate times
                        r1_time = 0 if r1 == 0 else time_1gpu * r1
                        r2_time = 0 if r2 == 0 else time_2gpu * r2
                        r4_time = 0 if r4 == 0 else time_4gpu * r4
                        r8_time = 0 if r8 == 0 else time_8gpu * r8

                        total_time = r1_time + r2_time + r4_time + r8_time
                        total_gpu_hour = r1_time + r2_time * 2 + r4_time * 4 + r8_time * 8

                        # if total_time / num_inference_steps * (num_inference_steps + 1) > latency_threshold:
                        if total_time > latency_threshold:
                            if total_time < failed_total_time:
                                failed_gpu_hour = total_gpu_hour
                                failed_shape = rank_shape
                                failed_total_time = total_time
                            continue

                        if total_gpu_hour < best_gpu_hour:
                            best_gpu_hour = total_gpu_hour
                            best_shape = rank_shape
                            best_total_time = total_time

        # All configs failed to meet the goal, use the best failed solution
        if best_gpu_hour == float("inf"):
            best_gpu_hour = failed_gpu_hour
            best_shape = failed_shape
            best_total_time = failed_total_time

        # Convert to expected format
        optimal_shape_list = []
        for i, steps in enumerate(best_shape):
            if steps > 0:
                optimal_shape_list.append((gpu_counts[i], steps))

        total_gpu_hours = best_gpu_hour / 3600.0
        return total_gpu_hours, optimal_shape_list, best_total_time

    def _get_time_per_step(self, batch_size: int, image_size: int, gpu_num: int) -> float:
        """
        Get execution time per step for a given GPU configuration.

        Args:
            batch_size (int): Batch size for the request
            image_size (int): Image size (height * width)
            gpu_num (int): Number of GPUs to use

        Returns:
            float: Time per step in seconds, or -1.0 if configuration is unavailable
        """
        try:
            u, r, time = self.e2e_cost_estimator.estimate_cost(
                bs=batch_size,
                image_size=image_size,
                running_steps=1,
                gpu_num=gpu_num,
                fixed_gpu_num=gpu_num,
                is_text_encoding_time_included=False,
            )
            return time
        except (KeyError, Exception):
            return -1.0  # Indicate unavailable configuration

    def get_split_batch_time(self, bs: int, seq_len: int, running_steps: int, gpu_num: int) -> Tuple[int, int, float]:
        """
        Get execution time for split batch configuration.

        Results are cached to avoid recomputing for the same input arguments.

        Args:
            bs (int): Batch size
            seq_len (int): Sequence length
            running_steps (int): Number of inference steps
            gpu_num (int): Number of GPUs

        Returns:
            Tuple: (ulysses_degree, ring_degree, estimated_time)
        """
        bs_per_gpu, gpu_num_per_prompt = self.get_split_batch(bs, seq_len, gpu_num)

        result = self.e2e_cost_estimator.estimate_cost(
            bs=bs_per_gpu,
            image_size=seq_len,
            running_steps=running_steps,
            is_text_encoding_time_included=False,
            gpu_num=gpu_num_per_prompt,
            fixed_gpu_num=gpu_num_per_prompt,
        )

        return result

    def update_scheduled_request(self, unscheduled_req: UnScheduledRequest):
        """
        Update internal tracking of scheduled requests.

        Args:
            unscheduled_req (UnScheduledRequest): Request to track
        """
        if unscheduled_req.req_id not in self.scheduled_requests:
            self.scheduled_requests[unscheduled_req.req_id] = deepcopy(unscheduled_req)

    def _filter_and_prepare_requests(self) -> List[UnScheduledRequest]:
        """
        Filter out requests that are already running and limit to available GPU count.

        Returns:
            List[UnScheduledRequest]: Filtered list of unscheduled requests
        """
        unscheduled_reqs = self.request_tracker.get_merged_requests()

        # Remove requests that are already running
        to_remove_index = []
        for req_index, unscheduled_req in enumerate(unscheduled_reqs):
            if set(unscheduled_req.sub_req_ids) & set(self.running_requests):
                to_remove_index.append(req_index)

        unscheduled_reqs = [
            unscheduled_req
            for req_index, unscheduled_req in enumerate(unscheduled_reqs)
            if req_index not in to_remove_index
        ]

        # Limit to number of available GPUs
        current_world_size = len(self.ranks)
        unscheduled_reqs = unscheduled_reqs[:current_world_size]

        return unscheduled_reqs

    def _group_requests_by_sequence_length(
        self, unscheduled_reqs: List[UnScheduledRequest]
    ) -> Dict[int, List[UnScheduledRequest]]:
        """
        Group requests by their sequence length (height * width) and sort by latency threshold.

        Args:
            unscheduled_reqs: List of unscheduled requests to group

        Returns:
            Dict mapping sequence length to sorted list of requests (by latency threshold)
        """
        reqs_dict: Dict[int, List[UnScheduledRequest]] = {}

        for req in unscheduled_reqs:
            seq_len = req.input_config.height * req.input_config.width
            if seq_len not in reqs_dict:
                reqs_dict[seq_len] = []
            reqs_dict[seq_len].append(req)

        # Sort each group by latency threshold (lower threshold = higher priority)
        for seq_len in reqs_dict:
            reqs_dict[seq_len].sort(key=lambda req: req.latency_threshold)

        return reqs_dict

    def _compute_optimal_shapes(self, unscheduled_reqs: List[UnScheduledRequest]) -> List[List[int]]:
        """
        Compute optimal GPU allocation shapes for each request.

        The optimal shape is a list of 4 integers representing steps allocated to
        1, 2, 4, and 8 GPU configurations respectively.

        Args:
            unscheduled_reqs: List of unscheduled requests

        Returns:
            List of optimal shapes, where each shape is [steps_1gpu, steps_2gpu, steps_4gpu, steps_8gpu]
        """
        optimal_shape = []
        current_world_size = len(self.ranks)

        for req in unscheduled_reqs:
            best_gpu_time, best_shape, best_total_time = self.get_optimal_shape(
                current_world_size=current_world_size,
                unscheduled_req=req,
            )

            # Convert best_shape from [(gpu_count, steps), ...] to [steps_1gpu, steps_2gpu, steps_4gpu, steps_8gpu]
            converted_best_shape = [0, 0, 0, 0]
            for gpu_count, steps in best_shape:
                gpu_log2 = int(math.log2(gpu_count))
                converted_best_shape[gpu_log2] = steps

            optimal_shape.append(converted_best_shape)

        return optimal_shape

    def _calculate_round_duration(
        self, shape_state: List[List[int]], unscheduled_reqs: List[UnScheduledRequest]
    ) -> float:
        """
        Calculate the round duration based on step granularity of all remaining requests.

        The round duration is the maximum time needed to complete one step granularity
        for any request with remaining work.

        Args:
            shape_state: Current shape state for each request
            unscheduled_reqs: List of unscheduled requests

        Returns:
            Round duration in seconds
        """
        max_round_duration = 0.0

        # Find maximum GPU need in shape_state for all remaining requests
        for req_idx in range(len(unscheduled_reqs)):
            if sum(shape_state[req_idx]) > 0:  # Only consider requests with remaining steps
                req = unscheduled_reqs[req_idx]
                seq_len = req.input_config.height * req.input_config.width
                req_bsz = req.input_config.batch_size

                # Calculate step granularity for this request based on GPU type and resolution
                if get_gpu_name() == "H100_HBM3":
                    if seq_len >= 1024 * 1024:
                        step_granularity = 4
                    else:
                        step_granularity = 10
                else:
                    if seq_len >= 1024 * 1024:
                        step_granularity = 2
                    else:
                        step_granularity = 20

                # Find the maximum GPU need for this request in shape_state
                for gpu_log2 in range(len(shape_state[req_idx])):
                    if shape_state[req_idx][gpu_log2] > 0:
                        gpu_num = 2**gpu_log2

                        # Calculate time for this request with step_granularity
                        req_time = self.get_split_batch_time(
                            bs=req_bsz, seq_len=seq_len, running_steps=step_granularity, gpu_num=gpu_num
                        )[2]
                        max_round_duration = max(max_round_duration, req_time)

        return max_round_duration

    def _scale_up_ranks_to_fill_bubble(
        self,
        best_combo_list: List[Tuple],
        shape_state: List[List[int]],
        unscheduled_reqs: List[UnScheduledRequest],
        best_rank_used: int,
        current_world_size: int,
    ) -> Tuple[int, List[Tuple]]:
        """
        Scale up GPU allocations to better utilize available GPUs when there's unused capacity.

        This attempts to improve performance by using more GPUs when it doesn't increase
        execution time, effectively "filling the bubble" of unused GPU capacity.

        Args:
            best_combo_list: Current best combination of requests to schedule
            shape_state: Current shape state for each request
            unscheduled_reqs: List of unscheduled requests
            best_rank_used: Currently used number of ranks
            current_world_size: Total available GPU count

        Returns:
            Tuple of (updated best_rank_used, updated best_combo_list)
        """
        # Check if scale-up is enabled for this GPU type and schedule logic
        should_scale_up = get_gpu_name() != "H100_HBM3" or (
            get_gpu_name() == "H100_HBM3"
            and (
                self.schedule_logic == "dyn_slo_schedule_global_scale_up"
                or self.schedule_logic == "dyn_slo_schedule_global_dp_scale_up"
            )
        )

        if not should_scale_up or best_rank_used >= current_world_size:
            return best_rank_used, best_combo_list

        updated_best_rank_used = best_rank_used

        # Try to scale up each combo if it improves performance
        for combo_idx in range(len(best_combo_list)):
            combo = best_combo_list[combo_idx]
            req_idx, rank_group, req_step, req_time = combo

            seq_len = unscheduled_reqs[req_idx].input_config.height * unscheduled_reqs[req_idx].input_config.width
            req_bsz = unscheduled_reqs[req_idx].input_config.batch_size

            rank_needed = len(rank_group)
            original_rank_needed = rank_needed

            # Try doubling the rank count if it doesn't exceed capacity and improves performance
            while updated_best_rank_used + rank_needed * 2 - len(rank_group) <= current_world_size:
                time_current = self._get_time_per_step(req_bsz, seq_len, rank_needed)
                time_doubled = self._get_time_per_step(req_bsz, seq_len, rank_needed * 2)

                # Stop if doubling doesn't improve performance
                if time_current <= time_doubled:
                    break
                # Don't scale up to 8 GPUs
                elif rank_needed * 2 == 8:
                    break
                else:
                    rank_needed *= 2

            # Update the combo if we scaled up
            if rank_needed != original_rank_needed:
                updated_best_rank_used += rank_needed - len(rank_group)

                # Update shape_state to reflect the new GPU allocation
                shape_state[req_idx][int(math.log2(len(rank_group)))] -= req_step
                rank_group = [0] * rank_needed
                shape_state[req_idx][int(math.log2(len(rank_group)))] += req_step

                # Recalculate execution time with new GPU count
                req_time = self.get_split_batch_time(
                    bs=req_bsz, seq_len=seq_len, running_steps=req_step, gpu_num=rank_needed
                )[2]

                best_combo_list[combo_idx] = (req_idx, tuple(rank_group), req_step, req_time)

        return updated_best_rank_used, best_combo_list

    def _assign_ranks_to_combos(
        self,
        best_combo_list: List[Tuple],
        rank_assign: List[int],
        current_world_size: int,
    ) -> List[List[int]]:
        """
        Assign GPU ranks to each combo, prioritizing ranks already assigned to the same request.

        This ensures continuity by reusing ranks that were previously assigned to the same request.

        Args:
            best_combo_list: List of combos to assign ranks to
            rank_assign: Current rank assignment mapping (rank_idx -> req_idx)
            current_world_size: Total available GPU count

        Returns:
            List of rank groups, one per combo
        """
        rank_group_new = [[] for _ in range(len(best_combo_list))]
        rank_reserved = [False] * current_world_size

        # Phase 1: Reserve ranks that are already assigned to the same request
        if "wo_placement" not in self.schedule_logic:
            for combo_idx in range(len(best_combo_list)):
                combo = best_combo_list[combo_idx]
                req_idx, rank_group, req_step, req_time = combo
                rank_needed = len(rank_group)

                for i in range(current_world_size):
                    if rank_assign[i] == req_idx:
                        rank_needed -= 1
                        rank_group_new[combo_idx].append(i)
                        rank_reserved[i] = True

                    if rank_needed == 0:
                        break

        # Phase 2: Assign remaining ranks from available pool
        for combo_idx in range(len(best_combo_list)):
            combo = best_combo_list[combo_idx]
            req_idx, rank_group, req_step, req_time = combo
            rank_needed = len(rank_group) - len(rank_group_new[combo_idx])

            if rank_needed == 0:
                continue

            for i in range(current_world_size):
                if not rank_reserved[i]:
                    rank_needed -= 1
                    rank_group_new[combo_idx].append(i)
                    rank_reserved[i] = True
                    rank_assign[i] = req_idx

                if rank_needed == 0:
                    break

        return rank_group_new

    def _adjust_steps_for_synchronization(
        self,
        best_combo_list: List[Tuple],
        rank_group_new: List[List[int]],
        rank_time: List[float],
        req_time_list: List[float],
        shape_state: List[List[int]],
        unscheduled_reqs: List[UnScheduledRequest],
        result_missed_list: List[int],
    ) -> Tuple[List[Tuple], float]:
        """
        Adjust the number of steps for each combo to ensure synchronization across ranks.

        This ensures all combos in a round finish at approximately the same time by
        reducing steps for combos that would finish later.

        Args:
            best_combo_list: List of combos to adjust
            rank_group_new: Assigned rank groups for each combo
            rank_time: Current time for each rank
            req_time_list: Current time for each request
            shape_state: Current shape state for each request
            unscheduled_reqs: List of unscheduled requests
            result_missed_list: List of already missed request indices

        Returns:
            Tuple of (revised_combo_list, new_best_time)
        """
        revised_combo_list = []
        new_best_time = float("inf")
        min_time_required = float("inf")

        # Calculate the minimum time required for all combos to finish
        for combo_idx in range(len(best_combo_list)):
            combo = best_combo_list[combo_idx]
            req_idx, rank_group, req_step, req_time = combo
            combo_previous_time = 0

            # Find the maximum previous time among assigned ranks
            for i in rank_group_new[combo_idx]:
                combo_previous_time = max(combo_previous_time, rank_time[i])

            min_time_required = min(min_time_required, combo_previous_time + req_time)

        # Adjust steps for each combo to fit within min_time_required
        for combo_idx in range(len(best_combo_list)):
            combo = best_combo_list[combo_idx]
            req_idx, rank_group, req_step, req_time = combo

            seq_len = unscheduled_reqs[req_idx].input_config.height * unscheduled_reqs[req_idx].input_config.width
            req_bsz = unscheduled_reqs[req_idx].input_config.batch_size
            max_step = 1

            # Calculate previous time for this combo's ranks
            combo_previous_time = 0
            for i in rank_group_new[combo_idx]:
                combo_previous_time = max(combo_previous_time, rank_time[i])

            # If previous time already exceeds minimum, can't schedule any steps
            if combo_previous_time >= min_time_required:
                max_step = 0
            else:
                # Find maximum steps that can be completed within time budget
                for step in range(1, req_step + 1):
                    step_time = self.get_split_batch_time(
                        bs=req_bsz, seq_len=seq_len, running_steps=step, gpu_num=len(rank_group)
                    )[2]
                    if combo_previous_time + step_time <= min_time_required:
                        max_step = step
                    else:
                        break

            # Calculate new execution time for adjusted steps
            new_req_time = self.get_split_batch_time(
                bs=req_bsz, seq_len=seq_len, running_steps=max_step, gpu_num=len(rank_group)
            )[2]

            # Update rank times and request times
            for i in rank_group_new[combo_idx]:
                rank_time[i] = combo_previous_time + new_req_time
                req_time_list[req_idx] = max(req_time_list[req_idx], rank_time[i])

            # Add to revised combo list if we can schedule at least one step
            if max_step > 0:
                revised_combo_list.append(
                    (
                        best_combo_list[combo_idx][0],
                        tuple(rank_group_new[combo_idx]),
                        max_step,
                        new_req_time,
                    )
                )
                new_best_time = min(new_best_time, new_req_time)

            # Update shape_state to reflect completed steps
            shape_state[req_idx][int(math.log2(len(rank_group)))] -= max_step

            # Check if request is complete and mark as missed if it exceeded latency threshold
            if sum(shape_state[req_idx]) == 0:
                if combo_previous_time + new_req_time > unscheduled_reqs[req_idx].latency_threshold:
                    result_missed_list.append(req_idx)

        return revised_combo_list, new_best_time

    def _get_step_granularity(self, seq_len: int) -> int:
        """
        Get the step granularity for a given sequence length based on GPU type.

        Step granularity determines how many steps are grouped together in a single
        scheduled block. This helps balance overhead vs. flexibility.

        Args:
            seq_len: Sequence length (height * width)

        Returns:
            Step granularity (number of steps per block)
        """
        if get_gpu_name() == "H100_HBM3":
            if seq_len > 2048 * 2048:
                return 2
            elif seq_len >= 1024 * 1024:
                return 4
            else:
                return 10
        else:
            if seq_len > 2048 * 2048:
                return 2
            elif seq_len >= 1024 * 1024:
                return 4
            else:
                return 10

    def _build_schedule_DAG(self, combo: List[Tuple], unscheduled_reqs: List[UnScheduledRequest]) -> nx.DiGraph:
        """
        Build a directed acyclic graph (DAG) representing the schedule dependencies.

        Each node in the DAG represents a scheduled request block. Edges represent
        dependencies where two blocks share GPU ranks and must be executed sequentially.

        Args:
            combo: List of (req_idx, rank_group, req_step, req_time) tuples
            unscheduled_reqs: List of unscheduled requests

        Returns:
            NetworkX DiGraph representing the schedule DAG
        """
        G = nx.DiGraph()
        acc_dict = {}  # Track accumulated steps per request
        node_idx = 0

        # Create nodes for each combo entry
        for req_idx, rank_group, req_step, req_time in combo:
            req_id = unscheduled_reqs[req_idx].req_id
            rank_group = [self.ranks[i] for i in rank_group]

            # Update scheduled requests tracking
            if req_id not in self.scheduled_requests:
                for req in unscheduled_reqs:
                    if req.req_id == req_id:
                        self.update_scheduled_request(req)
                        break

            # Get attention configuration (ulysses and ring degrees)
            u, r, _ = self.get_split_batch_time(
                bs=unscheduled_reqs[req_idx].input_config.batch_size,
                seq_len=unscheduled_reqs[req_idx].input_config.height * unscheduled_reqs[req_idx].input_config.width,
                running_steps=1,
                gpu_num=len(rank_group),
            )

            if req_idx not in acc_dict:
                acc_dict[req_idx] = 0

            seq_len = unscheduled_reqs[req_idx].input_config.height * unscheduled_reqs[req_idx].input_config.width
            step_granularity = self._get_step_granularity(seq_len)
            # Split request steps into blocks based on step granularity
            for j in range(0, req_step, step_granularity):
                steps_in_block = min(step_granularity, req_step - j)
                acc_dict[req_idx] += steps_in_block

                # Create input config for this block
                new_input_config = deepcopy(unscheduled_reqs[req_idx].input_config)
                new_input_config.num_inference_steps = steps_in_block

                # Validate that rank group is divisible by attention configuration
                assert len(rank_group) % (u * r) == 0, "split batch should be divisible by u * r"

                # Calculate batch splitting
                split_batch_cnt = len(rank_group) // (u * r)
                rank_degree = len(rank_group) // split_batch_cnt
                sub_req_degree = len(unscheduled_reqs[req_idx].sub_req_ids) // split_batch_cnt

                new_input_config.batch_size = new_input_config.batch_size // split_batch_cnt

                # Create scheduled requests for each batch split
                requests_list = []
                for i in range(0, split_batch_cnt):
                    scheduled_reqs = ScheduledRequests(
                        req_ids=[unscheduled_reqs[req_idx].req_id],
                        sub_req_ids=unscheduled_reqs[req_idx].sub_req_ids[
                            sub_req_degree * i : sub_req_degree * (i + 1)
                        ],
                        parallel_ranks=rank_group[rank_degree * i : rank_degree * (i + 1)],
                        attn_ulysses_degree=u,
                        attn_ring_degree=r,
                        sp_degree=u * r,
                        latent_length=unscheduled_reqs[req_idx].latent_length,
                        input_config=new_input_config,
                        origin_steps=unscheduled_reqs[req_idx].origin_steps,
                        start_step=acc_dict[req_idx] - steps_in_block,
                        end_step=acc_dict[req_idx],
                        is_last_steps=[acc_dict[req_idx] == unscheduled_reqs[req_idx].input_config.num_inference_steps]
                        * new_input_config.batch_size,
                        arrival_time=unscheduled_reqs[req_idx].arrival_time,
                        latency_threshold=unscheduled_reqs[req_idx].latency_threshold,
                        estimated_time=req_time * steps_in_block / req_step,
                    )
                    requests_list.append(scheduled_reqs)

                # Create request block and add to DAG
                req_block = ScheduledRequestsBlock(
                    requests=requests_list,
                    begin_condition_ranks=list(rank_group),
                    end_condition_req_ids=[unscheduled_reqs[req_idx].req_id],
                )
                G.add_node(node_idx, req_block=req_block)
                node_idx += 1

        # Add edges between nodes that share GPU ranks (creating dependencies)
        for node_idx_i in G.nodes:
            for node_idx_j in G.nodes:
                if node_idx_i >= node_idx_j:
                    continue
                req_block_i = G.nodes[node_idx_i]["req_block"]
                req_block_j = G.nodes[node_idx_j]["req_block"]
                if set(req_block_i.begin_condition_ranks) & set(req_block_j.begin_condition_ranks):
                    G.add_edge(node_idx_i, node_idx_j)

        return G

    def dyn_slo_schedule_global(self) -> List[ScheduledRequestsBlock]:
        """
        Dynamic SLO-aware global scheduling (Work in Progress).

        This method implements a global optimization approach for scheduling requests
        across multiple GPUs while considering SLO constraints. It uses:

        1. Request grouping by sequence length
        2. SLO-based priority ordering
        3. Optimal shape calculation for each request
        4. Greedy bin packing with exhaustive search or dynamic programming
        5. DAG-based scheduling for complex dependencies

        The algorithm attempts to minimize missed requests while maximizing GPU utilization
        and meeting latency thresholds.

        Returns:
            List[ScheduledRequestsBlock]: List of scheduled request blocks from the DAG

        Note:
            This is a complex experimental scheduling algorithm that may have performance
            implications for large request loads.
        """
        # Early return if no GPUs available
        if len(self.ranks) == 0:
            return []

        # Step 1: Filter and prepare requests
        # Remove requests that are already running and limit to available GPU count
        unscheduled_reqs = self._filter_and_prepare_requests()
        current_world_size = len(self.ranks)

        # Step 2: Group requests by sequence length and sort by latency threshold
        # This helps prioritize requests with tighter deadlines
        reqs_dict = self._group_requests_by_sequence_length(unscheduled_reqs)

        # Step 3: Compute optimal GPU allocation shapes for each request
        # The optimal shape determines how many steps should run on 1, 2, 4, or 8 GPUs
        optimal_shape = self._compute_optimal_shapes(unscheduled_reqs)
        optimal_shape = tuple(optimal_shape)

        # Step 4: Greedy bin packing algorithm
        # This iteratively schedules requests in rounds, updating optimal shapes as work progresses
        def greedy_bin_packing_exhaustive(shape_state):
            """
            Greedy bin packing algorithm that schedules requests in iterative rounds.

            Each round:
            1. Recomputes optimal shapes for remaining work
            2. Finds best combination of requests to schedule (using DP or exhaustive search)
            3. Scales up GPU allocations if beneficial
            4. Assigns ranks to combos
            5. Adjusts steps for synchronization
            6. Updates state and continues until all work is done

            Args:
                shape_state: Initial optimal shapes for all requests

            Returns:
                Tuple of (missed_request_count, total_time, final_combo_list)
            """
            # Initialize state
            shape_state = [list(x) for x in shape_state]
            result_missed_list = []
            result_time = 0
            result_combo = []
            rank_time = [0] * current_world_size
            req_time_list = [0] * len(unscheduled_reqs)
            rank_assign = [-1] * current_world_size

            # Main scheduling loop: continue until all requests are fully scheduled
            while not all(sum(x) == 0 for x in shape_state):
                # Recompute optimal shapes for remaining work
                # As steps are completed, the optimal allocation may change
                new_optimal_shape = []
                gpu_time_state = []

                for req_idx in range(len(unscheduled_reqs)):
                    if sum(shape_state[req_idx]) == 0:
                        # Request is complete, keep empty shape
                        new_optimal_shape.append(shape_state[req_idx])
                        gpu_time_state.append(0)
                        continue

                    req = unscheduled_reqs[req_idx]
                    remaining_steps = sum(shape_state[req_idx])

                    # Recompute optimal shape for remaining steps
                    best_gpu_time, best_shape, _ = self.get_optimal_shape(
                        current_world_size=len(self.ranks),
                        unscheduled_req=req,
                        num_inference_steps=remaining_steps,
                    )

                    # Convert to [steps_1gpu, steps_2gpu, steps_4gpu, steps_8gpu] format
                    converted_best_shape = [0, 0, 0, 0]
                    for gpu_count, steps in best_shape:
                        gpu_log2 = int(math.log2(gpu_count))
                        converted_best_shape[gpu_log2] = steps

                    gpu_time_state.append(best_gpu_time)
                    new_optimal_shape.append(converted_best_shape)

                shape_state = new_optimal_shape

                # Calculate round duration based on step granularity
                round_duration = self._calculate_round_duration(shape_state, unscheduled_reqs)

                # Find best combination of requests to schedule in this round
                # Use dynamic programming if schedule_logic contains "_dp", otherwise exhaustive search
                use_dp = "_dp" in self.schedule_logic
                combo_search_start_time = time.time()
                (
                    best_missed,
                    best_missed_list,
                    best_filled,
                    best_gpu_time,
                    best_time,
                    best_rank_used,
                    best_combo_list,
                ) = self._combo_search_with_algorithm_selection(
                    shape_state,
                    unscheduled_reqs,
                    rank_time,
                    req_time_list,
                    result_missed_list,
                    gpu_time_state,
                    use_dp=use_dp,
                    round_duration=round_duration,
                )
                combo_search_end_time = time.time()
                combo_search_execution_time = combo_search_end_time - combo_search_start_time
                logger.info(
                    f"_combo_search_with_algorithm_selection execution time: {combo_search_execution_time:.4f} seconds"
                )

                # Sort combos by rank group size (largest first) for better allocation
                best_combo_list = sorted(best_combo_list, key=lambda x: len(x[1]), reverse=True)
                logger.info(f"best_combo_list: {best_combo_list}")

                # Scale up ranks to better utilize available GPUs
                best_rank_used, best_combo_list = self._scale_up_ranks_to_fill_bubble(
                    best_combo_list,
                    shape_state,
                    unscheduled_reqs,
                    best_rank_used,
                    current_world_size,
                )

                # Assign GPU ranks to each combo
                rank_group_new = self._assign_ranks_to_combos(best_combo_list, rank_assign, current_world_size)

                # Adjust steps for synchronization and update state
                revised_combo_list, new_best_time = self._adjust_steps_for_synchronization(
                    best_combo_list,
                    rank_group_new,
                    rank_time,
                    req_time_list,
                    shape_state,
                    unscheduled_reqs,
                    result_missed_list,
                )

                # Accumulate results
                result_combo += revised_combo_list
                result_missed_list = list(set(result_missed_list + best_missed_list))
                result_time += new_best_time

                break

            return len(result_missed_list), result_time, result_combo

        # Execute the greedy bin packing algorithm
        best_missed_reqs, best_time, best_combo = greedy_bin_packing_exhaustive(optimal_shape)

        # Step 5: Build schedule DAG
        # Convert the combo list into a directed acyclic graph where nodes represent
        # scheduled blocks and edges represent dependencies (shared GPU ranks)
        schedule_DAG = self._build_schedule_DAG(best_combo, unscheduled_reqs)
        self.schedule_cache.update_schedule_DAG(schedule_DAG)

        # Step 6: Extract ready-to-execute blocks from the DAG
        # These are blocks that have no dependencies (all required ranks are available)
        ret_scheduled_reqs_blocks = []
        free_reqs_blocks = self.schedule_cache.get_new_free_nodes()
        for reqs_block, node_idx in free_reqs_blocks:
            if reqs_block.meet_begin_condition(self.ranks):
                ret_scheduled_reqs_blocks.append(reqs_block)
                self.schedule_cache.remove_node(node_idx)

        return ret_scheduled_reqs_blocks

    def _dynamic_programming_combo_search(
        self,
        shape_state,
        unscheduled_reqs,
        rank_time,
        req_time_list,
        result_missed_list,
        gpu_time_state,
        round_duration=10,
    ):
        """
        Dynamic programming approach following the DP Round Scheduler algorithm from the paper.

        Args:
            shape_state: Current shape state for each request (equivalent to s_i^m)
            unscheduled_reqs: List of unscheduled requests R
            rank_time: Current rank times
            req_time_list: Request time list
            result_missed_list: List of already missed requests
            gpu_time_state: GPU time state for each request
            round_duration: Round length τ (in seconds)

        Returns:
            Tuple of (best_missed, best_missed_list, best_filled, best_gpu_time, best_time, best_rank_used, best_combo_list)
        """
        current_time = get_current_time()
        round_start_time = current_time
        round_end_time = round_start_time + round_duration
        total_gpu_capacity = len(self.ranks)  # total available GPU capacity

        # Calculate steps completable in this round for each request and GPU configuration
        req_scheduling_options = {}  # Maps request index to list of scheduling options
        for req_idx, unscheduled_req in enumerate(unscheduled_reqs):
            if sum(shape_state[req_idx]) == 0:
                continue
            seq_len = unscheduled_req.input_config.height * unscheduled_req.input_config.width
            req_batch_size = unscheduled_req.input_config.batch_size

            # Generate scheduling options for this request
            scheduling_options = []

            # Option 1: Skip this request (don't schedule)
            # Calculate remaining work lower bound for skipped request
            remaining_work_lower_bound_skip = 0
            for config_idx in range(4):
                if shape_state[req_idx][config_idx] > 0:
                    remaining_work_lower_bound_skip += self.get_split_batch_time(
                        bs=req_batch_size,
                        seq_len=seq_len,
                        running_steps=shape_state[req_idx][config_idx],
                        gpu_num=2**config_idx,
                    )[2]

            # Calculate survival value for skipped request
            request_deadline = unscheduled_req.latency_threshold + unscheduled_req.arrival_time
            survival_value_skip = (
                1
                if (
                    round_end_time + remaining_work_lower_bound_skip <= request_deadline
                    or abs((round_end_time + remaining_work_lower_bound_skip) - request_deadline)
                    / unscheduled_req.latency_threshold
                    <= SLO_TOLERANCE
                )
                else 0
            )

            scheduling_options.append(
                {
                    "option_type": "skip",
                    "gpu_config_idx": None,
                    "steps_to_complete": 0,
                    "gpu_capacity_needed": 0,
                    "survival_value": survival_value_skip,
                    "remaining_work_lower_bound": remaining_work_lower_bound_skip,
                }
            )

            # Option 2: Schedule with different GPU configurations
            for gpu_config_idx in range(4):  # GPU configurations: 1, 2, 4, 8 GPUs
                if shape_state[req_idx][gpu_config_idx] == 0:
                    continue

                remaining_steps_for_config = shape_state[req_idx][gpu_config_idx]  # remaining steps for this GPU config
                gpu_capacity_needed = 2**gpu_config_idx  # number of GPUs needed for this config

                if gpu_capacity_needed > total_gpu_capacity:  # Skip if exceeds available capacity
                    break

                # Calculate steps that can be completed in this round using for loop
                steps_completable_in_round = 0
                cumulative_time = 0.0

                for step in range(1, remaining_steps_for_config + 1):
                    # Get total time for running 'step' steps
                    total_time_for_steps = self.get_split_batch_time(
                        bs=req_batch_size, seq_len=seq_len, running_steps=step, gpu_num=gpu_capacity_needed
                    )[2]

                    if total_time_for_steps <= round_duration:
                        steps_completable_in_round = step
                        cumulative_time = total_time_for_steps
                    else:
                        break
                if steps_completable_in_round <= 0:  # Skip if no steps can be completed
                    continue

                # Calculate remaining steps after this round
                remaining_steps_after_round = {}
                for config_idx in range(4):
                    remaining_steps_after_round[config_idx] = shape_state[req_idx][config_idx]
                remaining_steps_after_round[gpu_config_idx] -= steps_completable_in_round

                # Calculate lower bound for remaining work using get_split_batch_time
                remaining_work_lower_bound = 0
                for config_idx in range(4):
                    if remaining_steps_after_round[config_idx] > 0:
                        remaining_work_lower_bound += self.get_split_batch_time(
                            bs=req_batch_size,
                            seq_len=seq_len,
                            running_steps=remaining_steps_after_round[config_idx],
                            gpu_num=2**config_idx,
                        )[2]

                # Calculate survival value for skipped request
                request_deadline = unscheduled_req.latency_threshold + unscheduled_req.arrival_time
                round_spend_time = self.get_split_batch_time(
                    bs=req_batch_size,
                    seq_len=seq_len,
                    running_steps=steps_completable_in_round,
                    gpu_num=gpu_capacity_needed,
                )[2]

                req_estimate_end_time = round_start_time + round_spend_time + remaining_work_lower_bound
                survival_value = (
                    1
                    if (
                        req_estimate_end_time <= request_deadline
                        or abs(req_estimate_end_time - request_deadline) / unscheduled_req.latency_threshold <= SLO_TOLERANCE
                    )
                    else 0
                )

                # survival_value = 1

                scheduling_options.append(
                    {
                        "option_type": "schedule",
                        "gpu_config_idx": gpu_config_idx,
                        "steps_to_complete": steps_completable_in_round,
                        "gpu_capacity_needed": gpu_capacity_needed,
                        "survival_value": survival_value,
                        "remaining_work_lower_bound": remaining_work_lower_bound,
                        "remaining_steps_after_round": remaining_steps_after_round,
                    }
                )

            req_scheduling_options[req_idx] = scheduling_options


        # Step 2: Dynamic Programming with Multi-Objective Optimization
        # DP state: (survival_value, scheduled_count, gpu_used)
        # Initialize dp_table[0..total_gpu_capacity] ← (-∞, 0, 0), dp_table[0] ← (0, 0, 0)
        dp_table = [(-float("inf"), 0, 0)] * (total_gpu_capacity + 1)
        dp_table[0] = (0, 0, 0)

        # Back-pointer for plan reconstruction
        plan_back_pointers = [([None] * (total_gpu_capacity + 1)) for _ in range(len(req_scheduling_options))]

        # For each request in the scheduling options
        req_cnt = 0
        for req_idx in req_scheduling_options:
            next_dp_table = dp_table.copy()
            if req_cnt > 0:

                plan_back_pointers[req_cnt] = deepcopy(plan_back_pointers[req_cnt - 1])

            # For each GPU capacity from 0 to total_gpu_capacity
            for current_capacity in range(total_gpu_capacity + 1):
                # For each scheduling option for this request
                for scheduling_option in req_scheduling_options[req_idx]:
                    gpu_capacity_needed = scheduling_option["gpu_capacity_needed"]

                    # if current_capacity == 4:

                    if gpu_capacity_needed <= current_capacity:  # If capacity needed ≤ current capacity
                        # Get previous state
                        prev_survival, prev_scheduled, prev_gpu_used = dp_table[current_capacity - gpu_capacity_needed]

                        if prev_survival == -float("inf"):
                            continue

                        # Calculate new state
                        new_survival = prev_survival + scheduling_option["survival_value"]
                        new_scheduled = prev_scheduled + (1 if scheduling_option["option_type"] == "schedule" else 0)
                        new_gpu_used = prev_gpu_used + gpu_capacity_needed

                        # Compare with current best state
                        current_survival, current_scheduled, current_gpu_used = next_dp_table[current_capacity]

                        # Multi-objective comparison: survival_value > scheduled_count > gpu_used
                        if (
                            new_survival > current_survival
                            or (new_survival == current_survival and new_scheduled > current_scheduled)
                            or (
                                new_survival == current_survival
                                and new_scheduled == current_scheduled
                                and new_gpu_used > current_gpu_used
                            )
                        ):
                            next_dp_table[current_capacity] = (new_survival, new_scheduled, new_gpu_used)

                            if scheduling_option["option_type"] == "schedule":
                                plan_back_pointers[req_cnt][current_capacity] = (req_idx, scheduling_option)
                            else:
                                # keep the same schedule as the current one skip
                                if req_cnt > 0:
                                    plan_back_pointers[req_cnt][current_capacity] = deepcopy(
                                        plan_back_pointers[req_cnt - 1][current_capacity]
                                    )

            dp_table = next_dp_table
            req_cnt += 1

        # Step 3: Find optimal GPU capacity allocation using multi-objective comparison
        optimal_capacity = 0
        best_state = dp_table[0]
        for capacity in range(1, total_gpu_capacity + 1):
            current_state = dp_table[capacity]
            # Multi-objective comparison: survival_value > scheduled_count > gpu_used
            if (
                current_state[0] > best_state[0]
                or (current_state[0] == best_state[0] and current_state[1] > best_state[1])
                or (
                    current_state[0] == best_state[0]
                    and current_state[1] == best_state[1]
                    and current_state[2] > best_state[2]
                )
            ):
                optimal_capacity = capacity
                best_state = current_state

        # Step 4: Reconstruct optimal plan from back-pointers
        best_combo_list = []
        best_missed = 0
        best_missed_list = []
        best_filled = 0
        best_gpu_time = 0
        best_time = float("inf")
        best_rank_used = 0

        # Track GPU capacity usage during plan reconstruction
        used_gpu_capacity = 0
        current_capacity = optimal_capacity
        current_req_cnt = len(req_scheduling_options) - 1
        # Reconstruct the optimal plan by following back-pointers
        while current_capacity > 0 and plan_back_pointers[current_req_cnt][current_capacity] is not None:
            req_idx, scheduling_option = plan_back_pointers[current_req_cnt][current_capacity]

            if scheduling_option["option_type"] == "schedule":
                gpu_config_idx = scheduling_option["gpu_config_idx"]
                steps_to_complete = scheduling_option["steps_to_complete"]
                gpu_capacity_needed = scheduling_option["gpu_capacity_needed"]

                # Create scheduling combo entry
                gpu_rank_group = list(range(used_gpu_capacity, used_gpu_capacity + gpu_capacity_needed))
                unscheduled_req = unscheduled_reqs[req_idx]
                seq_len = unscheduled_req.input_config.height * unscheduled_req.input_config.width
                req_batch_size = unscheduled_req.input_config.batch_size

                request_execution_time = self.get_split_batch_time(
                    bs=req_batch_size, seq_len=seq_len, running_steps=steps_to_complete, gpu_num=gpu_capacity_needed
                )[2]

                best_combo_list.append((req_idx, gpu_rank_group, steps_to_complete, request_execution_time))
                best_filled += 1
                best_gpu_time += gpu_time_state[req_idx]
                best_time = min(best_time, request_execution_time)
                best_rank_used += gpu_capacity_needed
                used_gpu_capacity += gpu_capacity_needed

            # Move to previous capacity state
            current_capacity -= scheduling_option["gpu_capacity_needed"]
            current_req_cnt -= 1

        # Calculate missed requests (requests not scheduled that will miss their deadlines)
        scheduled_request_indices = {combo[0] for combo in best_combo_list}
        for req_idx, unscheduled_req in enumerate(unscheduled_reqs):
            if req_idx not in scheduled_request_indices and sum(shape_state[req_idx]) > 0:
                # Check if this request will be missed
                seq_len = unscheduled_req.input_config.height * unscheduled_req.input_config.width
                req_batch_size = unscheduled_req.input_config.batch_size

                ideal_execution_time = 0
                for gpu_config_idx in range(4):
                    if shape_state[req_idx][gpu_config_idx] > 0:
                        ideal_execution_time += self.get_split_batch_time(
                            bs=req_batch_size,
                            seq_len=seq_len,
                            running_steps=shape_state[req_idx][gpu_config_idx],
                            gpu_num=2**gpu_config_idx,
                        )[2]

                will_be_missed = (
                    max(min(rank_time), req_time_list[req_idx]) + ideal_execution_time
                    > unscheduled_req.latency_threshold + unscheduled_req.arrival_time - current_time
                ) or (req_idx in result_missed_list)

                if will_be_missed:
                    best_missed += 1
                    best_missed_list.append(req_idx)


        return best_missed, best_missed_list, best_filled, best_gpu_time, best_time, best_rank_used, best_combo_list

    def _combo_search_with_algorithm_selection(
        self,
        shape_state,
        unscheduled_reqs,
        rank_time,
        req_time_list,
        result_missed_list,
        gpu_time_state,
        use_dp=True,
        round_duration=5.0,
    ):
        """
        Wrapper method to choose between exhaustive search and dynamic programming approaches.

        Args:
            shape_state: Current shape state for each request
            unscheduled_reqs: List of unscheduled requests
            rank_time: Current rank times
            req_time_list: Request time list
            result_missed_list: List of already missed requests
            gpu_time_state: GPU time state for each request
            use_dp: Whether to use dynamic programming (True) or exhaustive search (False)
            round_duration: Maximum time duration for the optimization round (seconds)

        Returns:
            Tuple of (best_missed, best_missed_list, best_filled, best_gpu_time, best_time, best_rank_used, best_combo_list)
        """
        if use_dp:
            return self._dynamic_programming_combo_search(
                shape_state,
                unscheduled_reqs,
                rank_time,
                req_time_list,
                result_missed_list,
                gpu_time_state,
                round_duration,
            )
        else:
            return self._exhaustive_combo_search(
                shape_state, unscheduled_reqs, rank_time, req_time_list, result_missed_list, gpu_time_state
            )
