"""Read-only trace analysis for finite-workload TetriServe/DDiT comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from ddit_mock_simulator import DDiTProfile
from tetriserve_mock.replay import BASELINE_POLICIES, DEFAULT_RATES, rate_dir

EPS = 1e-8
PHASES = ("wait_te", "te", "wait_dit", "pause", "dit", "wait_vae", "vae")
WAIT = ("wait_te", "wait_dit", "pause", "wait_vae")


@dataclass(frozen=True)
class Interval:
    start: float
    end: float
    kind: str
    weight: float = 1
    node: int | None = None


def overlap(a, b, lo, hi):
    return max(0.0, min(b, hi) - max(a, lo))


def integral(intervals, kind, lo, hi):
    return sum(
        overlap(i.start, i.end, lo, hi) * i.weight for i in intervals if i.kind == kind
    )


def quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    x = (len(values) - 1) * p
    lo, hi = math.floor(x), math.ceil(x)
    return values[lo] * (hi - x) + values[hi] * (x - lo) if hi != lo else values[lo]


def mean(values):
    return sum(values) / len(values) if values else None


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def merged_services(records):
    """Do not double-count TetriServe's block and equivalent per-step records."""
    starts = sorted(
        (r for r in records if r["event"] == "dit_step_start"), key=lambda r: r["step"]
    )
    if [r["step"] for r in starts] != list(range(len(starts))):
        raise ValueError("Missing or repeated DiT steps")
    spans = []
    for record in starts:
        a = float(record["time"])
        b = a + float(record["duration_s"])
        if spans and a < spans[-1][1] - EPS:
            raise ValueError("Overlapping execution intervals within a request")
        if spans and abs(a - spans[-1][1]) <= EPS:
            spans[-1] = (spans[-1][0], b)
        else:
            spans.append((a, b))
    return starts, spans


def sweep(intervals, end):
    changes = defaultdict(Counter)
    changes[0.0]
    changes[round(end, 9)]
    for i in intervals:
        if i.end - i.start <= EPS:
            continue
        for t, sign in ((i.start, 1), (i.end, -1)):
            changes[round(t, 9)][i.kind] += sign * i.weight
            if i.node is not None:
                changes[round(t, 9)][f"node{i.node}_{i.kind}"] += sign * i.weight
    times = sorted(changes)
    state, rows = Counter(), []
    for index, t in enumerate(times[:-1]):
        state.update(changes[t])
        row = {"time": t, "end": times[index + 1], **state}
        row["queue"] = sum(state[k] for k in WAIT)
        row["free_gpus"] = 16 - state["ownership"]
        if row["free_gpus"] < -EPS or min(state.values(), default=0) < -EPS:
            raise ValueError("Invalid negative count or GPU oversubscription")
        rows.append(row)
    return rows


def window_metrics(series, lo, hi):
    duration = hi - lo
    keys = sorted({k for r in series for k in r if k not in ("time", "end")})
    result = {"window_s": duration}
    for key in keys:
        visible = [
            (overlap(r["time"], r["end"], lo, hi), r.get(key, 0)) for r in series
        ]
        visible = [(dt, value) for dt, value in visible if dt > EPS]
        result[f"avg_{key}"] = (
            sum(dt * v for dt, v in visible) / duration if duration > EPS else None
        )
        result[f"max_{key}"] = max((v for _, v in visible), default=None)
        result[f"nonempty_fraction_{key}"] = (
            sum(dt for dt, v in visible if v > EPS) / duration
            if duration > EPS
            else None
        )
    return result


def request_metrics(row, records, switches, profile, last):
    get = lambda key: float(row[key])
    node = int(row["node_id"])
    arrival, finish = get("add_time"), get("vae_end")
    intervals = [Interval(arrival, finish, "backlog")]
    for a, b, kind in (
        (arrival, get("text_start"), "wait_te"),
        (get("text_start"), get("text_end"), "te"),
        (get("text_end"), get("dit_start"), "wait_dit"),
        (get("dit_end"), get("vae_start"), "wait_vae"),
        (get("vae_start"), finish, "vae"),
    ):
        if b < a - EPS:
            raise ValueError("Invalid lifecycle ordering")
        intervals.append(Interval(a, b, kind, node=None if kind == "wait_te" else node))
    starts, spans = merged_services(records)
    if len(starts) != int(row["steps"]) or len(starts) != 50:
        raise ValueError("Expected exactly 50 executed steps")
    opt = profile.opt_gpus_num[row["resolution"]]
    prev = get("dit_start")
    for a, b in spans:
        intervals.extend(
            (Interval(prev, a, "pause", node=node), Interval(a, b, "dit", node=node))
        )
        prev = b
    if abs(prev - get("dit_end")) > EPS:
        raise ValueError("DiT end does not match actual service intervals")
    for r in starts:
        a, b, k = float(r["time"]), float(r["time"]) + float(r["duration_s"]), r["k"]
        if set(r["ranks"]) - set(range(node * 8, (node + 1) * 8)):
            raise ValueError("Cross-node execution")
        intervals.append(Interval(a, b, "billed_dit", k, node))
        if k < opt:
            intervals.append(Interval(a, b, "underopt_execution", node=node))
    intervals.append(
        Interval(get("vae_start"), finish, "billed_vae", int(row["vae_k"]), node)
    )
    owned_rank_intervals = []
    previous_t, previous_ranks, previous_stage = get("dit_start"), [], "dit"
    switches = sorted(switches, key=lambda r: r["time"])
    for r in switches + [{"time": finish, "new_ranks": [], "stage": "done"}]:
        t = float(r["time"])
        if previous_ranks:
            intervals.append(
                Interval(previous_t, t, "ownership", len(previous_ranks), node)
            )
            intervals.append(
                Interval(
                    previous_t,
                    t,
                    f"ownership_{previous_stage}",
                    len(previous_ranks),
                    node,
                )
            )
            owned_rank_intervals.extend(
                (rank, previous_t, t, row["request_id"]) for rank in previous_ranks
            )
            if previous_stage == "dit" and len(previous_ranks) < opt:
                intervals.append(
                    Interval(previous_t, t, "underopt_ownership", node=node)
                )
        previous_t, previous_ranks, previous_stage = t, r["new_ranks"], r["stage"]
    total = {k: integral(intervals, k, arrival, finish) for k in PHASES}
    if not math.isclose(sum(total.values()), finish - arrival, abs_tol=EPS):
        raise ValueError("Wait + service does not reconcile with E2E latency")
    unit = profile.unit_slo(row["resolution"], gpu_count=8)
    out = {
        "request_id": row["request_id"],
        "resolution": row["resolution"],
        "node_id": node,
        "arrival": arrival,
        "finish": finish,
        "latency": finish - arrival,
        "unit_slo": unit,
        "slowdown_8gpu": (finish - arrival) / unit,
        "slo5": int(finish - arrival <= 5 * unit),
        "slo10": int(finish - arrival <= 10 * unit),
        "final_dit_k": int(row["final_dit_k"]),
        "vae_k": int(row["vae_k"]),
        **total,
    }
    out["wait"] = sum(total[k] for k in WAIT)
    for kind in (
        "billed_dit",
        "billed_vae",
        "ownership",
        "ownership_dit",
        "ownership_vae",
        "underopt_execution",
        "underopt_ownership",
    ):
        out[kind] = integral(intervals, kind, arrival, finish)
    out["gpu_seconds"] = out["billed_dit"] + out["billed_vae"]
    out["never_executed_opt"] = int(max(r["k"] for r in starts) < opt)
    out["never_allocated_opt"] = int(
        max(
            (
                r.get("new_k", len(r["new_ranks"]))
                for r in switches
                if r["stage"] == "dit"
            ),
            default=0,
        )
        < opt
    )
    real_changes = [
        r
        for r in switches
        if r["stage"] == "dit"
        and r.get("old_k", 0)
        and r.get("new_k", 0)
        and r["old_k"] != r["new_k"]
    ]
    # TetriServe releases between blocks: compare successive executed blocks too.
    out["scale_ups"] = sum(b["k"] > a["k"] for a, b in zip(starts, starts[1:]))
    out["scale_downs"] = sum(b["k"] < a["k"] for a, b in zip(starts, starts[1:]))
    out["drain_scale_ups"] = sum(
        b["k"] > a["k"] and b["time"] >= last for a, b in zip(starts, starts[1:])
    )
    out["drain_scale_downs"] = sum(
        b["k"] < a["k"] and b["time"] >= last for a, b in zip(starts, starts[1:])
    )
    for k in (1, 2, 4, 8):
        out[f"steps_k{k}"] = sum(r["k"] == k for r in starts)
    out["inflight_rank_changes"] = sum(
        any(
            s["time"] + EPS < r["time"] < s["time"] + s["duration_s"] - EPS
            for s in starts
        )
        for r in real_changes
    )
    done = [r for r in records if r["event"] == "dit_step_done"]
    out["remaining_steps_at_last_arrival"] = 50 - sum(
        float(r["time"]) <= last + EPS for r in done
    )
    for label, lo, hi in (("arrival_window", 0, last), ("drain", last, finish)):
        for kind in PHASES + ("backlog", "billed_dit", "billed_vae", "ownership"):
            out[f"{label}_{kind}"] = integral(intervals, kind, lo, max(lo, hi))
    return out, intervals, owned_rank_intervals


def case_analysis(directory, profile, rate, policy, output):
    lifecycle = list(
        csv.DictReader((directory / "ddit_lifecycle.csv").open(encoding="utf-8"))
    )
    records = jsonl(directory / "ddit_op_trace.jsonl")
    switches = jsonl(directory / "ddit_rank_switch.jsonl")
    by_req, switch_req = defaultdict(list), defaultdict(list)
    for r in records:
        by_req[r["request_id"]].append(r)
    for r in switches:
        switch_req[r["request_id"]].append(r)
    last = max(float(r["add_time"]) for r in lifecycle)
    end = max(float(r["vae_end"]) for r in lifecycle)
    rows, intervals, owned = [], [], []
    for r in lifecycle:
        result, spans, ownership = request_metrics(
            r, by_req[r["request_id"]], switch_req[r["request_id"]], profile, last
        )
        rows.append({"rate": rate, "policy": policy, **result})
        intervals.extend(spans)
        owned.extend(ownership)
    for rank in range(16):
        spans = sorted(
            (a, b, rid) for rk, a, b, rid in owned if rk == rank and b - a > EPS
        )
        for a, b in zip(spans, spans[1:]):
            if b[0] < a[1] - EPS:
                raise ValueError(f"Overlapping rank ownership: {rank}, {a}, {b}")
    series = sweep(intervals, end)
    arrival_records = [r for r in records if r["event"] == "arrival"]
    batch_sizes = Counter(r["time"] for r in arrival_records)
    arrival_index = {r["request_id"]: index for index, r in enumerate(arrival_records)}
    completion_order = {
        r["request_id"]: index
        for index, r in enumerate(sorted(rows, key=lambda r: r["finish"]))
    }
    for r in rows:
        t = r["arrival"]
        r["arrival_index"] = arrival_index[r["request_id"]]
        r["completion_index"] = completion_order[r["request_id"]]
        r["simultaneous_arrivals"] = batch_sizes[t]
        # Before this arrival batch, with same-time completions already removed.
        r["queue_before_arrival"] = sum(
            i.weight
            for i in intervals
            if i.kind in WAIT and i.start < t - EPS and i.end > t + EPS
        )
        r["backlog_before_arrival"] = sum(
            i.weight
            for i in intervals
            if i.kind == "backlog" and i.start < t - EPS and i.end > t + EPS
        )
        r["free_gpus_before_arrival"] = 16 - sum(
            i.weight
            for i in intervals
            if i.kind == "ownership" and i.start < t - EPS and i.end > t + EPS
        )
    if len(rows) != 128 or Counter(r["resolution"] for r in rows) != {
        "720p": 32,
        "2k": 96,
    }:
        raise ValueError("Incorrect experiment population")
    base = {
        "rate": rate,
        "policy": policy,
        "last_arrival_s": last,
        "makespan_s": end,
        "drain_s": end - last,
    }
    metrics = []
    for res in ("all", "720p", "2k"):
        subset = [r for r in rows if res == "all" or r["resolution"] == res]
        m = {
            **base,
            "resolution": res,
            "count": len(subset),
            "mean": mean([r["latency"] for r in subset]),
            "p50": quantile([r["latency"] for r in subset], 0.5),
            "p90": quantile([r["latency"] for r in subset], 0.9),
            "p99": quantile([r["latency"] for r in subset], 0.99),
            "max": max(r["latency"] for r in subset),
            "max_wait": max(r["wait"] for r in subset),
            "slo5": mean([r["slo5"] for r in subset]),
            "slo10": mean([r["slo10"] for r in subset]),
            "batch_throughput": len(subset) / end,
            "batch_slo5_goodput": sum(r["slo5"] for r in subset) / end,
            "batch_slo10_goodput": sum(r["slo10"] for r in subset) / end,
            "wait_fraction": sum(r["wait"] for r in subset)
            / sum(r["latency"] for r in subset),
            "waited_fraction": mean([int(r["wait"] > EPS) for r in subset]),
            "never_executed_opt_fraction": mean(
                [r["never_executed_opt"] for r in subset]
            ),
            "never_allocated_opt_fraction": mean(
                [r["never_allocated_opt"] for r in subset]
            ),
            "inflight_rank_changes": sum(r["inflight_rank_changes"] for r in subset),
        }
        for kind in PHASES + (
            "gpu_seconds",
            "billed_dit",
            "billed_vae",
            "ownership",
            "ownership_dit",
            "ownership_vae",
            "underopt_execution",
            "underopt_ownership",
            "scale_ups",
            "scale_downs",
            "slowdown_8gpu",
        ):
            m[f"mean_{kind}"] = mean([r[kind] for r in subset])
        for k in (1, 2, 4, 8):
            m[f"step_fraction_k{k}"] = sum(r[f"steps_k{k}"] for r in subset) / (
                50 * len(subset)
            )
        metrics.append(m)
    windows = []
    for name, lo, hi in (("arrival", 0, last), ("drain", last, end), ("full", 0, end)):
        w = {**base, "window": name, **window_metrics(series, lo, hi)}
        completions = [
            r
            for r in rows
            if lo - EPS <= r["finish"]
            and (
                r["finish"] < hi - EPS if name == "arrival" else r["finish"] <= hi + EPS
            )
        ]
        w["completed"] = len(completions)
        for key in ("slo5", "slo10"):
            w[f"{key}_goodput"] = (
                sum(r[key] for r in completions) / (hi - lo) if hi > lo + EPS else None
            )
        w["completion_rate"] = len(completions) / (hi - lo) if hi > lo + EPS else None
        w["rank_busy_fraction"] = (
            integral(intervals, "ownership", lo, hi) / (16 * (hi - lo))
            if hi > lo + EPS
            else None
        )
        w["te_lane_busy_fraction"] = (
            integral(intervals, "te", lo, hi) / (2 * (hi - lo))
            if hi > lo + EPS
            else None
        )
        windows.append(w)
    unfinished = [r for r in rows if r["finish"] > last + EPS]
    snapshot = {
        **base,
        "backlog_at_last_arrival": len(unfinished),
        "waiting_at_last_arrival": sum(
            i.weight
            for i in intervals
            if i.kind in WAIT and i.start <= last + EPS and i.end > last + EPS
        ),
        "remaining_steps_at_last_arrival": sum(
            r["remaining_steps_at_last_arrival"] for r in rows
        ),
        "completed_during_drain": len(unfinished),
        "late_completed": sum(not r["slo10"] for r in rows),
        "dropped_requests": 0,
        "completed_requests": len(rows),
    }
    for kind in PHASES + ("backlog", "billed_dit", "billed_vae", "ownership"):
        snapshot[f"arrival_window_{kind}_sum_s"] = sum(
            r[f"arrival_window_{kind}"] for r in rows
        )
        snapshot[f"drain_{kind}_sum_s"] = sum(r[f"drain_{kind}"] for r in rows)
    snapshot["rank_changes_during_drain"] = sum(
        r["time"] >= last
        and r.get("stage") == "dit"
        and r.get("old_k", 0) > 0
        and r.get("new_k", 0) > 0
        and r["old_k"] != r["new_k"]
        for r in switches
    )
    snapshot["block_dispatches_during_drain"] = sum(
        r["event"] == "dit_block_start" and r["time"] >= last for r in records
    )
    snapshot["execution_scaleups_during_drain"] = sum(
        r["drain_scale_ups"] for r in rows
    )
    snapshot["execution_scaledowns_during_drain"] = sum(
        r["drain_scale_downs"] for r in rows
    )
    for r in series:
        r["completed"] = sum(req["finish"] <= r["time"] + EPS for req in rows)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "requests.csv", rows)
    write_csv(output / "queue_timeseries.csv", series)
    write_csv(output / "metrics.csv", metrics)
    write_csv(output / "windows.csv", windows)
    write_csv(output / "drain.csv", [snapshot])
    return rows, series, metrics, windows, snapshot


def paired_cohorts(hungry, tetri):
    groups = defaultdict(list)
    tetri = {r["request_id"]: r for r in tetri}
    for h in hungry:
        t = tetri[h["request_id"]]
        if h["simultaneous_arrivals"] > 1:
            cohort = "simultaneous_batch_not_low_load"
        elif not h["queue_before_arrival"] and not t["queue_before_arrival"]:
            cohort = "both_no_queue_before_arrival"
        elif h["queue_before_arrival"] and t["queue_before_arrival"]:
            cohort = "both_queued_before_arrival"
        else:
            cohort = "only_one_queued_before_arrival"
        groups[cohort].append((h, t))
    result = []
    for cohort, pairs in groups.items():
        r = {
            "cohort": cohort,
            "count": len(pairs),
            "request_ids": json.dumps([h["request_id"] for h, _ in pairs]),
        }
        for index, label in ((0, "hungry"), (1, "tetriserve")):
            for key in (
                "latency",
                "wait",
                "dit",
                "vae",
                "gpu_seconds",
                "backlog_before_arrival",
                "free_gpus_before_arrival",
            ):
                r[f"{label}_mean_{key}"] = mean([pair[index][key] for pair in pairs])
        result.append(r)
    return result


def chart(path, series_by_policy, last, key, title):
    # Static scientific chart; no plotting dependency or browser/server is required.
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1400, 670), "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
        heading = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 23)
    except OSError:
        font = heading = ImageFont.load_default()
    left, top, right, bottom = 85, 80, 1350, 530
    maxx = max(rs[-1]["end"] for rs in series_by_policy.values())
    maxy = (
        128
        if key == "completed"
        else max(max(r.get(key, 0) for r in rs) for rs in series_by_policy.values())
        or 1
    )
    xy = lambda x, y: (
        left + x / maxx * (right - left),
        bottom - y / maxy * (bottom - top),
    )
    draw.text((left, 20), title, fill="black", font=heading)
    for n in range(6):
        x, y = maxx * n / 5, maxy * n / 5
        xx, yy = xy(x, y)
        draw.line((left, yy, right, yy), fill="#e0e0e0")
        draw.text((10, yy - 10), f"{y:.0f}", fill="black", font=font)
        draw.text((xx - 18, bottom + 8), f"{x:.0f}", fill="black", font=font)
    draw.text((600, bottom + 33), "Simulated time (s)", fill="black", font=font)
    if last > 0:
        xx, _ = xy(last, 0)
        draw.line((xx, top, xx, bottom), fill="#555555", width=2)
        draw.text((min(xx + 5, 1150), top), "Last arrival", fill="#555555", font=font)
    colors = ("#999999", "#137c8b", "#c92a2a", "#3274b0", "#957137", "#269b49")
    for index, ((policy, rows), color) in enumerate(
        zip(series_by_policy.items(), colors)
    ):
        points = []
        for r in rows:
            points.extend((xy(r["time"], r.get(key, 0)), xy(r["end"], r.get(key, 0))))
        points.append(xy(rows[-1]["end"], 128 if key == "completed" else 0))
        draw.line(points, fill=color, width=3)
        x, y = left + index % 3 * 430, 605 + index // 3 * 27
        draw.line((x, y + 8, x + 25, y + 8), fill=color, width=4)
        draw.text((x + 35, y), policy, fill="black", font=font)
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    root = args.out_dir or args.validation_root / "analysis"
    repo = Path(__file__).resolve().parents[2]
    if root.resolve() == repo or repo in root.resolve().parents:
        parser.error("Analysis artifacts must remain outside the repository")
    root.mkdir(parents=True, exist_ok=True)
    comparison = args.validation_root / "runs/comparison"
    if (
        json.loads((comparison / "comparison_manifest.json").read_text())["status"]
        != "completed"
    ):
        raise ValueError(
            "All five TetriServe cases must complete before comparison analysis"
        )
    profile = DDiTProfile.load(
        Path(__file__).with_name("ddit_profile_a100_data.json"), "z-image"
    )
    (
        all_metrics,
        all_windows,
        all_snapshots,
        all_cohorts,
        decomposition,
        decisions,
        contributions,
    ) = [], [], [], [], [], [], []
    for rate in DEFAULT_RATES:
        rate_rows, all_series = {}, {}
        for policy in (*BASELINE_POLICIES, "tetriserve"):
            source = (
                (comparison if policy == "tetriserve" else args.baseline_root)
                / rate_dir(rate)
                / policy
            )
            rows, series, metrics, windows, snapshot = case_analysis(
                source, profile, rate, policy, root / rate_dir(rate) / policy
            )
            all_metrics.extend(metrics)
            all_windows.extend(windows)
            all_snapshots.append(snapshot)
            rate_rows[policy] = rows
            all_series[policy] = series
            if policy == "tetriserve":
                plans = jsonl(source / "tetriserve_decisions.jsonl")
                diag = Counter()
                for plan in plans:
                    diag["planner_calls"] += 1
                    diag["single_candidate_calls"] += len(plan["candidates"]) == 1
                    diag["candidates"] += len(plan["candidates"])
                    diag["expired_candidates"] += sum(
                        c["remaining_deadline_s"] < 0 for c in plan["candidates"]
                    )
                    before = {c[0]: len(c[1]) for c in plan["dp_combos"]}
                    diag["bubble_expansions"] += sum(
                        len(c[1]) > before[c[0]] for c in plan["bubble_combos"]
                    )
                    for dispatch in plan["dispatches"]:
                        c = next(
                            c
                            for c in plan["candidates"]
                            if c["request_id"] == dispatch["request_id"]
                        )
                        diag["dispatched_blocks"] += 1
                        diag["expired_dispatched_blocks"] += (
                            c["remaining_deadline_s"] < 0
                        )
                        diag["dispatched_steps_k8"] += (
                            dispatch["steps"] if len(dispatch["ranks"]) == 8 else 0
                        )
                        diag["expired_dispatched_steps_k8"] += (
                            dispatch["steps"]
                            if len(dispatch["ranks"]) == 8
                            and c["remaining_deadline_s"] < 0
                            else 0
                        )
                decisions.append({"rate": rate, **diag})
        all_cohorts.extend(
            {"rate": rate, **r}
            for r in paired_cohorts(rate_rows["hungry_first"], rate_rows["tetriserve"])
        )
        for phase in PHASES:
            h, t = rate_rows["hungry_first"], rate_rows["tetriserve"]
            decomposition.append(
                {
                    "rate": rate,
                    "phase": phase,
                    "hungry_mean_s": mean([r[phase] for r in h]),
                    "tetriserve_mean_s": mean([r[phase] for r in t]),
                    "tetriserve_minus_hungry_s": mean([r[phase] for r in t])
                    - mean([r[phase] for r in h]),
                }
            )
        h, t = rate_rows["hungry_first"], rate_rows["tetriserve"]
        contribution = {"rate": rate}
        for key in (
            "latency",
            "gpu_seconds",
            "ownership",
            "arrival_window_backlog",
            "drain_backlog",
        ):
            contribution[f"hungry_mean_{key}"] = mean([r[key] for r in h])
            contribution[f"tetriserve_mean_{key}"] = mean([r[key] for r in t])
            contribution[f"tetriserve_minus_hungry_{key}"] = mean(
                [r[key] for r in t]
            ) - mean([r[key] for r in h])
        if not math.isclose(
            contribution["tetriserve_minus_hungry_latency"],
            contribution["tetriserve_minus_hungry_arrival_window_backlog"]
            + contribution["tetriserve_minus_hungry_drain_backlog"],
            abs_tol=EPS,
        ):
            raise ValueError("Arrival/drain contribution does not reconcile")
        contributions.append(contribution)
        for key in ("queue", "backlog", "completed"):
            chart(
                root / f"{rate_dir(rate)}_{key}.png",
                all_series,
                snapshot["last_arrival_s"],
                key,
                f"{rate} req/s: {key} (finite 128-request workload)",
            )
    for name, rows in (
        ("metrics", all_metrics),
        ("windows", all_windows),
        ("draining", all_snapshots),
        ("paired_cohorts", all_cohorts),
        ("mean_latency_decomposition", decomposition),
        ("tetriserve_decision_statistics", decisions),
        ("paired_window_contributions", contributions),
    ):
        write_csv(root / f"{name}.csv", rows)
    (root / "methodology.json").write_text(
        json.dumps(
            {
                "input_cases": len(all_snapshots),
                "requests_per_case": 128,
                "steps_per_request": 50,
                "old_policy_simulations_executed": 0,
                "arrival_window": "[0,last_arrival)",
                "drain_window": "[last_arrival,last_vae_end]",
                "burst_is_drain_only": True,
                "queue": "TE-admission wait + DIT-ready wait + inter-block pause + VAE-ready wait",
                "backlog": "arrived minus VAE-completed, includes execution",
                "billed_gpu_seconds": "sum(step_duration * step_start_k) + VAE_duration * VAE_k",
                "ownership_gpu_seconds": "integral of exact rank allocations until release, including in-flight expansions",
                "busy_fraction": "simulated occupied ranks / 16, not measured SM utilization",
                "te_lane_busy_fraction": "TE service area / (2 * window_length); excluded from DiT/VAE GPU pool",
                "slo_reference": "TE + 50*DIT[8] + VAE[8], separately for each resolution",
                "quantiles": "linear interpolation; single run, 128 requests; no confidence claim",
                "paired_cohorts": "same IDs; queue snapshot before arrival batch, not a causal low-load control",
                "baseline_limitation": "existing in-flight scale-up behavior preserved; no migration, interference or scheduler CPU cost modeled",
                "time_rounding_s": 1e-9,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "cases": len(all_snapshots),
                "metric_rows": len(all_metrics),
                "output": str(root),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
