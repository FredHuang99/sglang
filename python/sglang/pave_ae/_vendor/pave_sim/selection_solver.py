"""Certified minimax source selection without enumerating large combinations.

The score is sum(migrated units) / remaining capacity for each stage,
minimized in the maximum over stages. Fixing the score makes every constraint
linear in binary recipe/source assignment variables. Small formal runs retain
the original enumeration choice and audit its minimum against this solver.
"""
from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .selection import score_sources
from .state import STAGES


def certified_forward(pools, live, lanes, estimator, now, active_bin, observe, emit,
                      *, policy, rng):
    started = time.perf_counter()
    variables = [(p, recipe) for recipe, candidates in pools for p in candidates]
    variables.sort(key=lambda pair: (pair[0].raw['id'], pair[1].id))
    if not variables:
        raise RuntimeError('No source variables')
    n = len(variables)
    stages = tuple(STAGES)
    total = np.zeros(len(stages))
    capacities, units = {}, {}
    for physical in live:
        c, u = np.zeros(len(stages)), np.zeros(len(stages))
        for uid in physical.lanes:
            lane = lanes[uid]
            j = stages.index(lane.stage)
            if lane.ready:
                c[j] = estimator.monitor.rate(lane, now, active_bin)['rate']
                total[j] += c[j]
            u[j] = math.fsum(estimator.units(lane, observe(r, now), now, active_bin)
                             for r in lane.waiting())
            if lane.current and lane.stage in ('PE', 'DiT'):
                boundary = lane.current.boundary(now)
                u[j] += estimator.units(lane, observe(lane.current.request_id, boundary), now, active_bin)
        capacities[physical.uid], units[physical.uid] = c, u
    a = np.array([units[p.uid] for p, _ in variables]).T
    b = np.array([capacities[p.uid] for p, _ in variables]).T
    if np.any(total <= 0):
        raise RuntimeError('No ready capacity for a pipeline stage')
    rows, lower, upper = [], [], []
    for recipe, _ in pools:
        rows.append([float(r.id == recipe.id) for _, r in variables])
        lower.append(recipe.quantity); upper.append(recipe.quantity)
    for uid in sorted({p.uid for p, _ in variables}):
        rows.append([float(p.uid == uid) for p, _ in variables])
        lower.append(0); upper.append(1)
    # Capacity rates are positive for ready lanes. This numerical floor is far
    # below one worker's observed rate and prevents removing the last stage.
    for j in range(len(stages)):
        scale = 1000.0 / total[j]
        rows.append(b[j] * scale)
        lower.append(-np.inf); upper.append((total[j] - total[j] * 1e-10) * scale)
    base_rows = np.asarray(rows, dtype=float)
    base_lo, base_hi = np.asarray(lower), np.asarray(upper)
    history = []

    def solve(threshold=None, fixed=None):
        elapsed = time.perf_counter() - started
        if elapsed >= 120:
            raise RuntimeError('Source solver exceeded its 120-second decision budget')
        matrix = base_rows; lo = base_lo; hi = base_hi
        if threshold is not None:
            extra = a + threshold * b
            limits = threshold * total
            scales = 1000.0 / np.maximum(1.0, np.maximum(np.max(np.abs(extra), axis=1), np.abs(limits)))
            matrix = np.vstack([matrix, extra * scales[:, None]])
            lo = np.r_[lo, np.full(len(stages), -np.inf)]
            hi = np.r_[hi, limits * scales]
        lb, ub = np.zeros(n), np.ones(n)
        for index, value in (fixed or {}).items():
            lb[index] = ub[index] = value
        answer = milp(np.zeros(n), integrality=np.ones(n), bounds=Bounds(lb, ub),
                      constraints=LinearConstraint(matrix, lo, hi),
                      options={'time_limit': max(0.001, 120 - elapsed), 'mip_rel_gap': 0.0})
        history.append({'threshold_s': threshold, 'status': int(answer.status),
                        'message': answer.message})
        if answer.status == 2:
            return None
        if answer.status != 0 or answer.x is None:
            raise RuntimeError(f'Uncertified source decision: {answer.message}')
        selected = [variables[i] for i, value in enumerate(answer.x) if value > .5]
        if len({p.uid for p, _ in selected}) != len(selected):
            raise RuntimeError('Solver selected one source twice')
        for recipe, _ in pools:
            if sum(r.id == recipe.id for _, r in selected) != recipe.quantity:
                raise RuntimeError('Solver violated recipe quantity')
        score = score_sources([p for p, _ in selected], live, lanes, estimator, now, active_bin, observe)
        if not score['feasible']:
            raise RuntimeError('Solver selected a physically infeasible source set')
        return selected, score

    initial = solve()
    if initial is None:
        raise RuntimeError('No feasible source set')
    best, best_score = initial
    lower_bound, upper_bound = 0.0, best_score['score_s']
    tolerance = max(1e-7, abs(upper_bound) * 1e-8)
    for _ in range(80):
        if upper_bound - lower_bound <= tolerance:
            break
        mid = (lower_bound + upper_bound) / 2
        answer = solve(mid)
        if answer is None:
            lower_bound = mid
        else:
            group, score = answer
            if score['score_s'] > mid + tolerance * .1:
                raise RuntimeError('MILP feasibility tolerance exceeds source-score tolerance')
            if score['score_s'] < upper_bound:
                best, best_score, upper_bound = group, score, score['score_s']
            elif upper_bound - mid > tolerance:
                raise RuntimeError('Source-score bisection made no certified progress')
    if upper_bound - lower_bound > tolerance:
        raise RuntimeError('Source solver did not close its score bound')

    estimated_count = math.prod(math.comb(len(candidates), recipe.quantity) for recipe, candidates in pools)
    certificate = {'method': 'binary_feasibility_score_bisection', 'candidate_count_upper_bound': estimated_count,
                   'lower_bound_s': lower_bound, 'upper_bound_s': upper_bound,
                   'absolute_tolerance_s': tolerance, 'solver_calls': len(history)}
    if estimated_count <= 4096:
        from .selection import choose_forward
        audit = {}

        def capture(event, **data):
            if event == 'source_selection':
                audit.update(data)
            emit(event, **data)

        chosen, chosen_score = choose_forward(
            SimpleNamespace(recipes=tuple(recipe for recipe, _ in pools)), live, lanes,
            estimator, now, active_bin, observe, capture, policy=policy, rng=rng,
            backend='enumerate')
        exact = audit['minimum_score_s']
        if exact < lower_bound - tolerance or exact > upper_bound + tolerance:
            raise RuntimeError(f'Source solver disagrees with enumeration: {exact}, {certificate}')
        certificate.update(enumeration_checked=True, enumerated_minimum_s=exact,
                           elapsed_wall_s=time.perf_counter() - started)
        emit('source_solver_certificate', time_s=now, **certificate)
        return chosen, chosen_score
    if policy != 'min_disruption':
        raise ValueError('Large random-source runs are outside this campaign')
    # Lexicographic source IDs: among certified-optimal sets, prefer inclusion
    # of the earliest ID. Existing assignments are a feasible warm certificate.
    fixed = {}
    chosen_indices = {i for i, pair in enumerate(variables) if any(pair[0].uid == p.uid and pair[1].id == r.id for p, r in best)}
    threshold = upper_bound
    for i in range(n):
        if i in chosen_indices:
            fixed[i] = 1
            continue
        answer = solve(threshold, {**fixed, i: 1})
        if answer is None:
            fixed[i] = 0
        else:
            group, score = answer
            if score['score_s'] > threshold + tolerance * .1:
                raise RuntimeError('Lexicographic tie exceeds certified score')
            best, best_score = group, score
            chosen_indices = {j for j, pair in enumerate(variables) if any(pair[0].uid == p.uid and pair[1].id == r.id for p, r in best)}
            fixed[i] = 1
    if best_score['score_s'] - lower_bound > tolerance * 1.1:
        raise RuntimeError('Final score outside certificate')
    certificate.update(enumeration_checked=False, selected_score_s=best_score['score_s'],
                       solver_calls=len(history), elapsed_wall_s=time.perf_counter() - started)
    emit('source_solver_certificate', time_s=now, **certificate)
    emit('source_selection', time_s=now, policy=policy, candidate_count=None,
         feasible_count=None, source_ids=[p.uid for p, _ in best],
         selected_score_s=best_score['score_s'], minimum_score_s=None,
         certified_lower_bound_s=lower_bound, certified_upper_bound_s=upper_bound,
         selected_lanes=[{'lane_uid': uid, 'stage': lanes[uid].stage,
                          'running_request': lanes[uid].current.request_id if lanes[uid].current else None,
                          'waiting_requests': list(lanes[uid].waiting())}
                         for p, _ in best for uid in p.lanes])
    return [(p.raw, recipe.replacements(p.raw), p.uid) for p, recipe in best], best_score
