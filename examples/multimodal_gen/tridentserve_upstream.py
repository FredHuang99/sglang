# SPDX-License-Identifier: Apache-2.0
# Adapted from PKU-DAIR/Hetu-DiT, multi_machine_efficient_ilp.py.
# Upstream commit f3b8327a874f18f95b03c000a373bd1b7591faf6.
"""CPU extraction of TridentServe's released multi-machine ILP.

The released objective, variable iteration, allocation ordering, and late
reward are retained. Explicit adaptations are node binding, an optional
diagnostic width filter, validation, and solver/decision instrumentation.
No additional objective tie-break or greedy fallback is introduced.
"""

from __future__ import annotations

import math
from pathlib import Path
import time

UPSTREAM_COMMIT = "f3b8327a874f18f95b03c000a373bd1b7591faf6"
UPSTREAM_PATH = "hetu_dit/core/request_manager/multi_machine_efficient_ilp.py"
UPSTREAM_URL = f"https://github.com/PKU-DAIR/Hetu-DiT/blob/{UPSTREAM_COMMIT}/{UPSTREAM_PATH}"
UPSTREAM_SHA256 = "e0f499f4d5e063113ab8969d08be347e307614098d0f875e479221cfd626c0aa"
EFF_TH = 0.8
K_SET = (1, 2, 4, 8)
BIG_ON = 1000
LATE_BASE = 100
BETA = 1.0
PER_NODE_GPU = 8
K_BONUS = 1


def _passes_efficiency_filter(t1, tk, degree, input_cfg):
    if (t1 / tk) / degree < EFF_TH:
        return False
    if not input_cfg:
        return True
    height = getattr(input_cfg, "height", None)
    width = getattr(input_cfg, "width", None)
    frames = getattr(input_cfg, "num_frames", None)
    resolution_volume = None
    if height is not None and width is not None and frames is not None:
        resolution_volume = height * width * frames
    if height == 4096 and width == 4096 and degree < 2:
        return False
    if height == 3072 and width == 3072 and degree < 2:
        return False
    if height == 2048 and width == 2048 and degree < 2:
        return False
    if resolution_volume is not None:
        if 720 * 1280 * 17 < resolution_volume <= 720 * 1280 * 33 and degree < 2:
            return False
        if 720 * 1280 * 33 < resolution_volume <= 720 * 1280 * 65 and degree < 4:
            return False
        if resolution_volume > 720 * 1280 * 65 and degree < 8:
            return False
    return True


def passes_filter(task, degree, unified=False):
    t1, runtime = task["t"][1], task["t"][degree]
    cfg = task.get("input_config")
    if not unified:
        return _passes_efficiency_filter(t1, runtime, degree, cfg)
    # Only replace the efficiency gate. A synthetic efficiency of one lets
    # the unchanged shape/memory checks below that gate run as before.
    return degree in task["allowed_widths"] and _passes_efficiency_filter(
        degree * runtime, runtime, degree, cfg
    )


def _compute_reward(task, t1, deadline, degree, runtime, now, machine_capacity, unified=False):
    finish_time = now + runtime
    if finish_time <= deadline:
        return BIG_ON
    feasible = [
        k for k in K_SET
        if ((k in task["allowed_widths"]) if unified else ((t1 / task["t"][k]) / k >= EFF_TH))
        and k <= machine_capacity
    ]
    if not feasible:
        return 0
    best_runtime = min(task["t"][k] for k in feasible)
    lateness_ratio = (finish_time - deadline) / best_runtime
    late_reward = int(LATE_BASE * (1 + lateness_ratio))
    return min(BIG_ON, late_reward + K_BONUS * (degree - 1))


def solver_info():
    try:
        import pulp
    except ImportError as error:
        raise RuntimeError("PuLP is required; no approximate fallback is permitted") from error
    solver = pulp.PULP_CBC_CMD(msg=False)
    if not solver.available() or not Path(solver.path).is_file():
        raise RuntimeError("PuLP's CBC executable is unavailable")
    return {"pulp_version": pulp.__version__, "cbc_path": str(Path(solver.path).resolve())}


def select_tasks_multi(now, m_free, tasks, *, unified=False, evidence=None, solver_timeout=60):
    import pulp

    if any(type(n) is not int or not 0 <= n <= PER_NODE_GPU for n in m_free):
        raise ValueError(f"Invalid free GPU counts: {m_free}")
    if not math.isfinite(now) or not 0 < solver_timeout <= 600:
        raise ValueError("Invalid clock or solver timeout")
    if len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate ILP tasks")
    machine_count = len(m_free)
    model = pulp.LpProblem("multi_node", pulp.LpMaximize)
    decision_vars, coefficients = {}, {}
    log = evidence if evidence is not None else {}
    log.update(time=now, free_counts=list(m_free), unified_candidates=unified,
               candidates=[], selected=[], status="building")

    for task_index, task in enumerate(tasks):
        if task["node_id"] not in range(machine_count) or not math.isfinite(task["ddl"]):
            raise ValueError("Invalid task node or deadline")
        if any(k not in task["t"] or not math.isfinite(task["t"][k]) or task["t"][k] <= 0 for k in K_SET):
            raise ValueError("Missing or nonpositive profiled cost")
        t1, deadline = task["t"][1], task["ddl"]
        candidate = {"request_id": task["task_id"], "node_id": task["node_id"],
                     "resolution": task["resolution"], "deadline_s": deadline,
                     "deadline_slack_s": deadline - now, "widths": []}
        log["candidates"].append(candidate)
        for degree in K_SET:
            runtime = task["t"][degree]
            accepted = passes_filter(task, degree, unified)
            row = {"k": degree, "runtime_s": runtime, "efficiency": t1 / (degree * runtime),
                   "accepted_filter": accepted, "fits_node": degree <= m_free[task["node_id"]],
                   "reason": "eligible" if accepted else ("unified_cap_or_shape" if unified else "efficiency_or_shape"),
                   "reward": None, "predicted_on_time": now + runtime <= deadline}
            candidate["widths"].append(row)
            if not accepted:
                continue
            for machine_index in range(machine_count):
                # Common-backend adaptation: TE has already bound the node.
                if machine_index != task["node_id"] or degree > m_free[machine_index]:
                    continue
                reward = _compute_reward(task, t1, deadline, degree, runtime, now,
                                         m_free[machine_index], unified)
                row["reward"] = reward
                if reward <= 0:
                    continue
                variable = pulp.LpVariable(f"x_{task_index}_{degree}_{machine_index}", 0, 1, cat="Binary")
                decision_vars[task_index, degree, machine_index] = variable
                coefficients[variable] = reward * BETA

    slack_variables = [pulp.LpVariable(f"dummy_{m}", 0, None, cat="Integer") for m in range(machine_count)]
    for task_index in range(len(tasks)):
        model += pulp.lpSum(decision_vars.get((task_index, degree, m), 0)
                            for degree in K_SET for m in range(machine_count)) <= 1
    for m in range(machine_count):
        model += (pulp.lpSum(degree * decision_vars.get((i, degree, m), 0)
                             for i in range(len(tasks)) for degree in K_SET) + slack_variables[m] == m_free[m])
    model += pulp.lpSum(coefficients[var] * var for var in coefficients) - pulp.lpSum(slack_variables)
    start = time.perf_counter()
    try:
        model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=solver_timeout))
        log["status"] = pulp.LpStatus[model.status]
        if model.status != pulp.LpStatusOptimal or model.sol_status != pulp.LpSolutionOptimal:
            raise RuntimeError(f"CBC did not prove optimality: {log['status']}/{model.sol_status}")
        values = [v.value() for v in (*decision_vars.values(), *slack_variables)]
        if any(v is None or not math.isfinite(v) or abs(v - round(v)) > 1e-6 for v in values):
            raise RuntimeError("Nonintegral or missing CBC allocation")
        results = [(tasks[i]["task_id"], k, m) for (i, k, m), var in decision_vars.items() if var.value() > 0.5]
        results.sort(key=lambda item: (item[2], item[0]))
        if len({rid for rid, _, _ in results}) != len(results):
            raise RuntimeError("CBC assigned a request twice")
        for m in range(machine_count):
            used = sum(k for _, k, machine in results if machine == m)
            if used > m_free[m] or abs(used + slack_variables[m].value() - m_free[m]) > 1e-6:
                raise RuntimeError("CBC capacity constraint violated")
        log.update(selected=[{"request_id": rid, "k": k, "node_id": m} for rid, k, m in results],
                   objective=pulp.value(model.objective), slack=[v.value() for v in slack_variables])
        return results
    finally:
        log["solver_wall_s"] = time.perf_counter() - start
