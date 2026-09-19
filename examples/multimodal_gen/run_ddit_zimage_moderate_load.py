"""Paired Z-Image load sweep; policies are unchanged and artifacts stay on Desktop."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict
import csv
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

from analyze_ddit_tetriserve_comparison import (
    PHASES, WAIT, mean, quantile, request_metrics, sweep, write_csv,
)
from ddit_mock_simulator import (
    DDiTMockSimulator, SimRequest, SimulationConfig, _write_jsonl, write_outputs,
)
from gf_dit_mock.simulator import GFDiTMockSimulator
from tetriserve_mock.replay import Arrival, ReplayCase, rate_dir, sha256_file

REPO = Path(__file__).resolve().parents[2]
DESKTOP = Path.home() / "Desktop"
POLICIES = ("hungry_first", "gf_dit")
NAMES = {"hungry_first": "FlexDiT", "gf_dit": "GF-DiT"}
EPS = 1e-6
OLD_ROOTS = (
    DESKTOP / "hungry_fixed_vs_gf_20260915_115721",
    DESKTOP / "gf_dit_comparison_20260915_103844",
)
MEASURES = (
    "mean", "p50", "p99", "mean_wait", "mean_wait_te", "mean_wait_dit",
    "mean_pause", "mean_wait_vae", "mean_dit", "mean_post_start",
    "mean_gpu_seconds", "mean_underopt_execution", "mean_scale_ups",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str),
        encoding="utf-8",
    )


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key, value in row.items():
            if key in ("rate", "policy", "resolution", "cohort", "request_id", "window"):
                continue
            if value == "":
                row[key] = None
            else:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def inventory(root):
    result = []
    for base, directories, files in os.walk(root):
        directories[:] = [d for d in directories if d != ".git"]
        result.extend(str((Path(base) / name).relative_to(root)) for name in files)
    return sorted(result)


def close(a, b, label):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=EPS):
        raise ValueError(f"{label}: {a} != {b}")


def disjoint(spans, label):
    by_resource = defaultdict(list)
    for resource, start, end, rid in spans:
        if end < start - EPS:
            raise ValueError(f"Negative {label} duration")
        if end - start > EPS:
            by_resource[resource].append((start, end, rid))
    for resource, intervals in by_resource.items():
        intervals.sort()
        for left, right in zip(intervals, intervals[1:]):
            if right[0] < left[1] - EPS:
                raise ValueError(f"Overlapping {label} {resource}: {left}, {right}")


class FlexReplaySimulator(DDiTMockSimulator):
    def __init__(self, config, replay):
        self.replay = replay
        super().__init__(config)

    def _build_workload(self):
        return [
            SimRequest(
                request_id=a.request_id, resolution=a.resolution, arrival_time=a.time,
                total_steps=self.profile.dit_step_num, arrival_index=i,
                times={"add_time": a.time}, phase="pending_te",
            )
            for i, a in enumerate(self.replay.arrivals)
        ]


def case_path(root, rate, seed, policy):
    return root / "runs" / rate_dir(rate) / f"seed_{seed}" / policy


def analysis_case_path(root, config, rate, seed, policy):
    reference = config.get("reference")
    if reference and rate == reference["rate"]:
        return case_path(Path(reference["root"]), rate, seed, policy)
    return case_path(root, rate, seed, policy)


def replay_input(root, rate, seed):
    path = root / "inputs" / f"{rate_dir(rate)}_seed_{seed}.json"
    value = read_json(path)
    return ReplayCase(
        root / "inputs", rate, tuple(Arrival(**a) for a in value["arrivals"]),
        {}, [], {str(path): sha256_file(path)}, {},
    )


def window_row(series, finishes, lo, hi, name, final=False):
    keys = ("queue", "backlog", "ownership", *WAIT)
    sums, peaks, occupied = Counter(), Counter(), Counter()
    for row in series:
        dt = max(0.0, min(hi, row["end"]) - max(lo, row["time"]))
        if dt <= 0:
            continue
        for key in keys:
            value = row.get(key, 0)
            sums[key] += value * dt
            peaks[key] = max(peaks[key], value)
            occupied[key] += dt if value > 0 else 0
    duration = hi - lo
    count = (bisect_right(finishes, hi) if final else bisect_left(finishes, hi)) - bisect_left(finishes, lo)
    return {
        "window": name, "start": lo, "end": hi, "duration_s": duration,
        "completed": count, "completion_rate": count / duration if duration else None,
        "completed_at_end": bisect_right(finishes, hi),
        **{f"mean_{k}": sums[k] / duration if duration else None for k in keys},
        **{f"max_{k}": peaks[k] for k in keys},
        **{f"nonempty_fraction_{k}": occupied[k] / duration if duration else None for k in keys},
    }


def validate_and_analyze(result, replay, profile, policy, rate, seed, out):
    expected = [(a.request_id, a.resolution, a.time) for a in replay.arrivals]
    observed = [(r["request_id"], r["resolution"], r["time"])
                for r in result["op_trace"] if r["event"] == "arrival"]
    if observed != expected or len({a[0] for a in expected}) != len(expected):
        raise ValueError("Arrival replay/uniqueness mismatch")
    population = Counter(a[1] for a in expected)
    lifecycle = {r["request_id"]: r for r in result["lifecycle"]}
    if (len(lifecycle) != len(expected) or len(result["lifecycle"]) != len(expected)
            or set(lifecycle) != {a[0] for a in expected}
            or result["summary"]["completed_count"] != len(expected)):
        raise ValueError("Incomplete/duplicate lifecycle")
    if Counter(r["resolution"] for r in lifecycle.values()) != population:
        raise ValueError("Resolution population changed")
    records, changes = defaultdict(list), defaultdict(list)
    for r in result["op_trace"]:
        if r["request_id"] not in lifecycle:
            raise ValueError("Unknown trace request")
        records[r["request_id"]].append(r)
    for r in result["rank_switch"]:
        if r["request_id"] not in lifecycle:
            raise ValueError("Unknown rank-switch request")
        changes[r["request_id"]].append(r)
    last = max(a.time for a in replay.arrivals)
    end = max(r["vae_end"] for r in lifecycle.values())
    rows, intervals, ownership, execution, te_lanes = [], [], [], [], []
    for index, arrival in enumerate(replay.arrivals):
        rid = arrival.request_id
        row, trace, switches = lifecycle[rid], records[rid], changes[rid]
        node = int(row["node_id"])
        if node not in (0, 1) or row["resolution"] != arrival.resolution:
            raise ValueError("Invalid node/resolution")
        close(row["add_time"], arrival.time, "arrival")
        local = set(range(8 * node, 8 * node + 8))
        for event in trace + switches:
            if event.get("node_id", node) != node:
                raise ValueError("Cross-node lifecycle")
            for key in ("ranks", "old_ranks", "new_ranks"):
                ranks = event.get(key, [])
                if len(set(ranks)) != len(ranks) or not set(ranks) <= local:
                    raise ValueError("Invalid/cross-node ranks")
        starts = sorted((r for r in trace if r["event"] == "dit_step_start"), key=lambda r: r["step"])
        dones = [r for r in trace if r["event"] == "dit_step_done"]
        steps = list(range(profile.dit_step_num))
        if ([r["step"] for r in starts] != steps
                or sorted(r["step"] for r in dones) != steps or row["steps"] != len(steps)):
            raise ValueError("Missing/duplicate DiT steps")
        done_by_step = {r["step"]: r for r in dones}
        for start in starts:
            done = done_by_step[start["step"]]
            k = start["k"]
            if k not in (1, 2, 4, 8) or len(start["ranks"]) != k:
                raise ValueError("Invalid width")
            cost = profile.per_step_time(arrival.resolution, k)
            close(start["duration_s"], cost, "DiT profile")
            finish = start["time"] + cost
            close(done["time"], finish, "DiT completion")
            if done["ranks"] != start["ranks"] or any(
                c["old_ranks"] != c["new_ranks"] and start["time"] + EPS < c["time"] < finish - EPS
                for c in switches
            ):
                raise ValueError("In-flight rank change")
            execution.extend((rank, start["time"], finish, rid) for rank in start["ranks"])
        for event, done_event, a, b in (
            ("text_encoder_start", "text_encoder_done", "text_start", "text_end"),
            ("vae_start", "vae_done", "vae_start", "vae_end"),
        ):
            ss = [r for r in trace if r["event"] == event]
            dd = [r for r in trace if r["event"] == done_event]
            if len(ss) != 1 or len(dd) != 1:
                raise ValueError("Missing/duplicate phase event")
            start = ss[0]
            close(row[a], start["time"], event)
            close(row[b], dd[0]["time"], done_event)
            cost = (profile.text_time(arrival.resolution) if a == "text_start"
                    else profile.vae_time(arrival.resolution, 1))
            close(row[b] - row[a], cost, "phase cost")
            close(start["duration_s"], cost, "phase duration")
            if a == "text_start":
                te_lanes.append((node, row[a], row[b], rid))
            else:
                if start["k"] != 1 or len(start["ranks"]) != 1 or row["vae_k"] != 1:
                    raise ValueError("Expected one-GPU VAE")
                if policy == "hungry_first" and start["ranks"] != sorted(starts[-1]["ranks"])[:1]:
                    raise ValueError("FlexDiT VAE no longer retains first final rank")
                execution.extend((rank, row[a], row[b], rid) for rank in start["ranks"])
        computed, spans, owned = request_metrics(row, trace, switches, profile, last)
        if any(computed[k] < -EPS for k in WAIT) or computed["inflight_rank_changes"]:
            raise ValueError("Negative waiting/in-flight change")
        positive_wait = sum(max(0, computed[k]) for k in WAIT)
        close(positive_wait + computed["te"] + computed["dit"] + computed["vae"], computed["latency"], "time conservation")
        close(computed["gpu_seconds"], computed["ownership"], "execution/ownership integral")
        opt = profile.opt_gpus_num[arrival.resolution]
        promotions = [b["time"] - row["dit_start"] for a, b in zip(starts, starts[1:]) if b["k"] > a["k"]]
        reached = [s["time"] - row["dit_start"] for s in starts if s["k"] >= opt]
        computed.update(
            rate=rate, seed=seed, policy=policy, arrival_index=index,
            wait=positive_wait, queue_free=int(positive_wait <= EPS),
            post_start=row["vae_end"] - row["dit_start"],
            first_promotion_s=min(promotions) if promotions else None,
            first_target_s=min(reached) if reached else None,
            underopt_time_fraction=computed["underopt_execution"] / computed["dit"],
        )
        rows.append(computed)
        intervals.extend(spans)
        ownership.extend(owned)
    disjoint(execution, "execution")
    disjoint(ownership, "ownership")
    disjoint(te_lanes, "TE lane")
    owned_by_request = defaultdict(list)
    for rank, a, b, rid in ownership:
        owned_by_request[(rank, rid)].append((a, b))
    for rank, a, b, rid in execution:
        covered = sum(max(0, min(b, y) - max(a, x)) for x, y in owned_by_request[(rank, rid)])
        close(covered, b - a, "execution coverage")
    series = sweep(intervals, end)
    finishes = sorted(r["finish"] for r in rows)
    for r in series:
        r["completed"] = bisect_right(finishes, r["time"] + 1e-9)
    windows = [window_row(series, finishes, last * i / 10, last * (i + 1) / 10, f"arrival_{i + 1}") for i in range(10)]
    windows += [window_row(series, finishes, 0, last, "arrival"),
                window_row(series, finishes, last, end, "drain", True),
                window_row(series, finishes, 0, end, "full", True)]
    for r in windows:
        r.update(rate=rate, seed=seed, policy=policy)
    metrics = []
    lower, upper = math.ceil(len(rows) * .1), math.floor(len(rows) * .9)
    for cohort in ("all", "middle80"):
        for resolution in ("all", "720p", "2k"):
            selected = [r for r in rows if (resolution == "all" or r["resolution"] == resolution)
                        and (cohort == "all" or lower <= r["arrival_index"] < upper)]
            if not selected:
                continue
            m = dict(rate=rate, seed=seed, policy=policy, cohort=cohort,
                     resolution=resolution, count=len(selected),
                     mean=mean([r["latency"] for r in selected]),
                     **{f"p{p}": quantile([r["latency"] for r in selected], p / 100) for p in (50, 90, 99)},
                     max=max(r["latency"] for r in selected),
                     slo5=mean([r["slo5"] for r in selected]), slo10=mean([r["slo10"] for r in selected]),
                     queue_free_count=sum(r["queue_free"] for r in selected),
                     makespan_s=end, last_arrival_s=last, drain_s=end-last)
            for key in (*PHASES, "wait", "post_start", "gpu_seconds", "billed_dit", "billed_vae", "ownership",
                        "underopt_execution", "underopt_time_fraction", "scale_ups", "scale_downs", "never_executed_opt"):
                m[f"mean_{key}"] = mean([r[key] for r in selected])
            for k in (1, 2, 4, 8):
                m[f"step_fraction_k{k}"] = sum(r[f"steps_k{k}"] for r in selected) / (50 * len(selected))
            metrics.append(m)
    for key in ("mean", "p50", "p99", "slo5", "slo10"):
        close(metrics[0][key], result["summary"][key], "raw trace vs summary")
    audit = dict(valid=True, completed_count=len(rows), resolution_counts=dict(population),
                 workload_sha256=replay.workload_hash, in_flight_rank_changes=0,
                 queue_free_count=sum(r["queue_free"] for r in rows),
                 execution_gpu_seconds=sum(r["gpu_seconds"] for r in rows),
                 ownership_gpu_seconds=sum(r["ownership"] for r in rows),
                 middle80_arrival_index_start=lower, middle80_arrival_index_end_exclusive=upper)
    for name, data in (("requests", rows), ("metrics", metrics), ("queue_timeseries", series), ("windows", windows)):
        write_csv(out / f"{name}.csv", data)
    write_json(out / "validation.json", audit)
    return metrics[0]


def run_case(root, rate, seed, policy):
    replay = replay_input(root, rate, seed)
    out = case_path(root, rate, seed, policy)
    out.mkdir(parents=True, exist_ok=False)
    config = SimulationConfig(
        profile_path=str(root / "inputs/profile.json"), model_id="z-image",
        policy="hungry_first" if policy == "hungry_first" else "naive_greedy",
        num_requests=len(replay.arrivals), ratios=(.25, .75), rate=rate, seed=seed,
        num_nodes=2, gpus_per_node=8, te_resource_mode="lane", out_dir=str(out),
    )
    cls = FlexReplaySimulator if policy == "hungry_first" else GFDiTMockSimulator
    simulator = cls(config, replay)
    if simulator.profile.dit_step_num != 50:
        raise ValueError("This comparison fixes 50 steps")
    manifest = dict(status="running", policy=policy, config=asdict(config), workload_sha256=replay.workload_hash)
    write_json(out / "manifest.json", manifest)
    started = time.monotonic()
    try:
        result = simulator.run()
        manifest["simulation_wall_s"] = time.monotonic() - started
        write_outputs(result, out)
        if "decisions" in result:
            _write_jsonl(out / "gf_decisions.jsonl", result["decisions"])
        metric = validate_and_analyze(result, replay, simulator.profile, policy, rate, seed, out)
        manifest.update(status="completed", completed_count=metric["count"], p99=metric["p99"], mean=metric["mean"])
        print(json.dumps(manifest), flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        _write_jsonl(out / "partial_op_trace.jsonl", simulator.op_trace_records)
        _write_jsonl(out / "partial_rank_switch.jsonl", simulator.rank_switch_records)
        write_json(out / "failure_state.json", {"requests": [asdict(r) for r in simulator.requests], "events": simulator.events})
        raise
    finally:
        manifest["cpu_wall_s"] = time.monotonic() - started
        write_json(out / "manifest.json", manifest)


def reduction(flex, gf):
    return 100 * (gf - flex) / gf if gf > EPS else (0.0 if abs(gf-flex) <= EPS else None)


def plot_lines(path, title, series, ylabel):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.new("RGB", (1400, 720), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 19)
        heading = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 24)
    except OSError:
        font = heading = ImageFont.load_default()
    left, right, top, bottom = 110, 1350, 100, 590
    maxx = max(x for points in series.values() for x, _ in points) or 1
    maxy = max(y for points in series.values() for _, y in points) * 1.08 or 1
    xy = lambda x, y: (left + x / maxx * (right-left), bottom - y / maxy * (bottom-top))
    draw.text((left, 20), title, fill="black", font=heading)
    draw.text((left, 60), ylabel, fill="black", font=font)
    for i in range(6):
        x, y = maxx*i/5, maxy*i/5
        xx, yy = xy(x, y)
        draw.line((left, yy, right, yy), fill="#dddddd")
        draw.text((12, yy-12), f"{y:.2f}", fill="black", font=font)
        draw.text((xx-15, bottom+10), f"{x:.2f}", fill="black", font=font)
    for i, (label, points) in enumerate(series.items()):
        color = ("#167d8d", "#c43d3d")[i % 2]
        draw.line([xy(x, y) for x, y in points], fill=color, width=3)
        draw.text((left+i*400, 650), label, fill=color, font=font)
    canvas.save(path)


def analyze(root):
    config = read_json(root / "inputs/manifest.json")
    rates, seeds = config["rates"], config["seeds"]
    all_metrics, comparisons, pairs, tails, all_windows = [], [], [], [], []
    for rate in rates:
        for seed in seeds:
            metrics, rows, windows = {}, {}, {}
            for policy in POLICIES:
                out = analysis_case_path(root, config, rate, seed, policy)
                audit = read_json(out / "validation.json")
                replay = replay_input(root, rate, seed)
                if not audit["valid"] or audit["workload_sha256"] != replay.workload_hash:
                    raise ValueError("Case audit/workload mismatch")
                metrics[policy] = read_csv(out / "metrics.csv")
                rows[policy] = read_csv(out / "requests.csv")
                windows[policy] = read_csv(out / "windows.csv")
                all_metrics.extend(metrics[policy])
                all_windows.extend(windows[policy])
            gm = {(r["cohort"], r["resolution"]): r for r in metrics["gf_dit"]}
            for h in metrics["hungry_first"]:
                g = gm[(h["cohort"], h["resolution"])]
                c = dict(rate=rate, seed=seed, cohort=h["cohort"], resolution=h["resolution"], count=h["count"])
                for key in (*MEASURES, "slo5", "slo10", "queue_free_count", "drain_s"):
                    c[f"flex_{key}"], c[f"gf_{key}"] = h[key], g[key]
                    c[f"{key}_reduction_pct"] = reduction(h[key], g[key])
                c["flex_p99_win"] = int(h["p99"] < g["p99"] - EPS)
                comparisons.append(c)
            hrows = {r["request_id"]: r for r in rows["hungry_first"]}
            grows = {r["request_id"]: r for r in rows["gf_dit"]}
            if hrows.keys() != grows.keys():
                raise ValueError("Unmatched paired IDs")
            hp99, gp99 = metrics["hungry_first"][0]["p99"], metrics["gf_dit"][0]["p99"]
            local_pairs = []
            for rid, h in hrows.items():
                g = grows[rid]
                if any(h[k] != g[k] for k in ("arrival", "arrival_index", "resolution")):
                    raise ValueError("Paired inputs changed")
                p = dict(rate=rate, seed=seed, request_id=rid, resolution=h["resolution"],
                         arrival=h["arrival"], arrival_index=h["arrival_index"],
                         flex_tail=int(h["latency"] >= hp99), gf_tail=int(g["latency"] >= gp99))
                for key in ("latency", *PHASES, "wait", "post_start", "gpu_seconds", "underopt_execution",
                            "scale_ups", "scale_downs", "first_promotion_s", "first_target_s", "slo5", "slo10"):
                    p[f"flex_{key}"], p[f"gf_{key}"] = h[key], g[key]
                    p[f"flex_minus_gf_{key}"] = h[key]-g[key] if h[key] is not None and g[key] is not None else None
                pairs.append(p)
                local_pairs.append(p)
            for name in ("flex_tail", "gf_tail"):
                selected = [p for p in local_pairs if p[name]]
                tails.append(dict(rate=rate, seed=seed, cohort=name, count=len(selected),
                                  **{f"mean_{policy}_{key}": mean([p[f"{policy}_{key}"] for p in selected])
                                     for policy in ("flex", "gf") for key in ("latency", "dit", "wait", "post_start", "gpu_seconds", "underopt_execution")}))
            label = f"{rate_dir(rate)}_seed_{seed}"
            plot_lines(root / "analysis" / f"{label}_queue.png", f"Arrival-window average queue: {rate} req/s, seed {seed}",
                       {NAMES[p]: [((w["start"]+w["end"])/2, w["mean_queue"]) for w in windows[p] if w["window"].startswith("arrival_")] for p in POLICIES}, "Waiting requests; x = simulated time (s)")
            plot_lines(root / "analysis" / f"{label}_completed.png", f"Completion curve: {rate} req/s, seed {seed}",
                       {NAMES[p]: [(0, 0)] + [(r["finish"], i+1) for i, r in enumerate(sorted(rows[p], key=lambda r: r["finish"]))] for p in POLICIES}, "Completed requests; x = simulated time (s)")
    aggregates = []
    for rate in rates:
        for cohort in ("all", "middle80"):
            for resolution in ("all", "720p", "2k"):
                selected = [c for c in comparisons if (c["rate"], c["cohort"], c["resolution"]) == (rate, cohort, resolution)]
                if len(selected) != len(seeds):
                    raise ValueError("Incomplete seed group")
                a = dict(rate=rate, cohort=cohort, resolution=resolution, seeds=len(selected),
                         p99_winning_seeds=sum(c["flex_p99_win"] for c in selected),
                         p99_seed_reduction_min=min(c["p99_reduction_pct"] for c in selected),
                         p99_seed_reduction_max=max(c["p99_reduction_pct"] for c in selected))
                for key in (*MEASURES, "slo5", "slo10", "queue_free_count", "drain_s"):
                    h, g = mean([c[f"flex_{key}"] for c in selected]), mean([c[f"gf_{key}"] for c in selected])
                    a[f"flex_{key}"], a[f"gf_{key}"], a[f"{key}_reduction_pct"] = h, g, reduction(h, g)
                for policy in ("flex", "gf"):
                    a[f"{policy}_p99_min"] = min(c[f"{policy}_p99"] for c in selected)
                    a[f"{policy}_p99_max"] = max(c[f"{policy}_p99"] for c in selected)
                aggregates.append(a)
    core = [a for a in aggregates if a["cohort"] == a["resolution"] == "all"]
    consecutive, current = [], []
    for a in core:
        if a["p99_winning_seeds"] == len(seeds) and a["p99_reduction_pct"] > 0:
            current.append(a["rate"])
        else:
            if len(current) >= 2:
                consecutive.append(current)
            current = []
    if len(current) >= 2:
        consecutive.append(current)
    for name, data in (("metrics", all_metrics), ("per_seed_comparison", comparisons), ("aggregate_metrics", aggregates),
                       ("paired_requests", pairs), ("tail_cohorts", tails), ("windows", all_windows)):
        write_csv(root / "analysis" / f"{name}.csv", data)
    write_csv(root / "summary_p99.csv", core)
    write_json(root / "analysis/trend.json", dict(consistent_adjacent_load_advantages=consecutive,
               seed_count=len(seeds), exploratory=True, statistical_significance_claim=False))
    title = ("Single-seed E2E P99: exploratory load extension" if len(seeds) == 1
             else "Mean per-run P99 across independent seeds (not pooled requests)")
    plot_lines(root / "analysis/p99_by_load.png", title,
               {NAMES[p]: [(float(a["rate"]), a[f"{prefix}_p99"]) for a in core] for p, prefix in zip(POLICIES, ("flex", "gf"))}, "E2E P99 (s); x = request rate (req/s)")
    lines = ["# Z-Image moderate-load comparison", "", "## Scope", "",
             f"Both unchanged policies contribute {len(rates)*len(seeds)*2} cases: {config['num_requests']} requests per case, seeds {seeds}, rates {rates}.",
             f"New runs: {len(config.get('run_rates', rates))*len(seeds)*2}; reference cases are read-only, not rerun. Reference: {config.get('reference')}.",
             "Two eight-A100 nodes; fixed-interval arrivals; 25% 720p and 75% 2K; 50 steps; independent TE lanes; node-local requests; one-GPU VAE.",
             "GF-DiT plans against arrival + 10B. Both keep their original policy until all VAE decoding completes.",
             "Results are exploratory common-backend simulations, not native systems, statistical significance, or sustainable-throughput estimates.",
             "Communication/migration/interference and scheduler CPU costs are not added to simulated time.", "",
             "## P99 across all loads", "", "| req/s | FlexDiT P99 (s) | GF-DiT P99 (s) | Reduction (%) | Winning seeds | Seed reduction range (%) |",
             "|---|---:|---:|---:|---:|---:|"]
    for a in core:
        lines.append(f"| {a['rate']} | {a['flex_p99']:.4f} | {a['gf_p99']:.4f} | {a['p99_reduction_pct']:+.4f} | {a['p99_winning_seeds']}/{len(seeds)} | {a['p99_seed_reduction_min']:+.4f} to {a['p99_seed_reduction_max']:+.4f} |")
    lines += ["", "Consistent advantages on consecutive loads: " + (str(consecutive) if consecutive else "none under the predeclared all-seeds rule."),
              f"A positive reduction favors FlexDiT. Every rate and seed is retained; no confidence or significance claim is made with {len(seeds)} seed(s).",
              "", "## Individual seeds", "", "| req/s | Seed | FlexDiT P99 | GF-DiT P99 | Reduction (%) |", "|---|---:|---:|---:|---:|"]
    for c in comparisons:
        if c["cohort"] == c["resolution"] == "all":
            lines.append(f"| {c['rate']} | {c['seed']} | {c['flex_p99']:.4f} | {c['gf_p99']:.4f} | {c['p99_reduction_pct']:+.4f} |")
    lines += ["", "## Costs and mechanisms", "", "All entries are FlexDiT / GF-DiT, averaged over seeds.", "",
              "| req/s | Mean E2E (s) | DiT service (s) | Waiting (s) | GPU-s/request | Below-target execution (s) | Scale-ups/request |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for a in core:
        vals = [f"{a['flex_'+k]:.4f} / {a['gf_'+k]:.4f}" for k in ("mean", "mean_dit", "mean_wait", "mean_gpu_seconds", "mean_underopt_execution", "mean_scale_ups")]
        lines.append("| " + a["rate"] + " | " + " | ".join(vals) + " |")
    lines += ["", "## Interpretation and safeguards", "",
              "Use per-resolution and middle80 rows in aggregate_metrics.csv as sensitivity analyses, not replacements for the all-request primary metric.",
              "Middle80 selects arrival indices [ceil(0.1*N), floor(0.9*N)); every selected request is followed to VAE completion.",
              "paired_requests.csv preserves all outcomes. tail_cohorts.csv tracks each policy's own tail in both policies, rather than comparing different tail members as identical requests.",
              "Queue windows divide the arrival period into ten equal intervals; arrival/drain/full rows are also retained. Persistent backlog growth must not be called stable moderate load.",
              "Step profile costs and ownership reconcile. DiT service excludes pauses; post_start includes inter-step and VAE waiting. Stage quantiles must not be added to explain E2E P99.",
              "Lower DiT service is not automatically lower E2E: compare admission waiting and GPU-seconds. SLO5 is secondary because GF-DiT plans against 10B.",
              "Mechanism traces are diagnostic associations, not a single-rule ablation. Legacy 128-request seed-42 observations are not included in these statistics."]
    if config.get("reference"):
        lines += ["", "The extension seed was selected among winners at the reference load. This is a selected-seed exploratory trend, not independent confirmation or a replacement for the previous three-seed results."]
    (root / "analysis/report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"summary": core, "consistent_adjacent_load_advantages": consecutive}), flush=True)


def child_environment(root):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    for key in ("TEMP", "TMP", "TMPDIR", "MPLCONFIGDIR", "XDG_CACHE_HOME", "HF_HOME", "TORCH_HOME"):
        env[key] = str(root / "tmp")
    return env


def child(root, label, options, timeout):
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--out-dir", str(root), *options]
    started = time.monotonic()
    print(f"START {label}; timeout={timeout}s", flush=True)
    with (root / "tmp" / f"{label}.log").open("x", encoding="utf-8") as stream:
        proc = subprocess.Popen(command, cwd=root / "tmp", env=child_environment(root), stdout=stream,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            while True:
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError(f"{label} exceeded {timeout}s; see tmp/{label}.log")
                try:
                    code = proc.wait(timeout=min(10, remaining))
                    break
                except subprocess.TimeoutExpired:
                    print(f"RUNNING {label}; wall={time.monotonic()-started:.1f}s", flush=True)
            if code:
                raise RuntimeError(f"{label} failed ({code}); see tmp/{label}.log")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return time.monotonic() - started


def prepare(root, args, rates, seeds):
    from PIL import Image  # Check only the dependency used by final figures.

    del Image
    source_files = sorted(set(Path(__file__).parent.glob("*.py"))
                          | set((Path(__file__).parent / "gf_dit_mock").glob("*.py"))
                          | set((Path(__file__).parent / "tetriserve_mock").glob("*.py")))
    for path in source_files:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    before = inventory(REPO)
    source_hashes = {str(p): sha256_file(p) for p in source_files}
    source_hashes[str(args.profile_path.resolve())] = sha256_file(args.profile_path)
    for path in source_files:
        destination = root / "inputs/source" / path.relative_to(REPO)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    shutil.copyfile(args.profile_path, root / "inputs/profile.json")
    history = {}
    reference, orders = None, {}
    if args.reference_root:
        old_root = args.reference_root.resolve()
        previous = read_json(old_root / "inputs/manifest.json")
        if read_json(old_root / "status.json")["status"] != "completed":
            raise ValueError("Reference experiment is incomplete")
        if (previous["num_requests"] != args.num_requests or args.reference_rate not in previous["rates"]
                or any(seed not in previous["seeds"] for seed in seeds)):
            raise ValueError("Reference count/rate/seeds do not match")
        if sha256_file(args.profile_path) != previous["profile_sha256"]:
            raise ValueError("Profile differs from reference experiment")
        policy_files = [Path(__file__).with_name("ddit_mock_simulator.py"),
                        *sorted(Path(__file__).with_name("gf_dit_mock").glob("*.py"))]
        for path in policy_files:
            if previous["source_hashes"].get(str(path)) != sha256_file(path):
                raise ValueError(f"Policy source differs from reference: {path}")
        for seed in seeds:
            name = f"order_seed_{seed}.json"
            path = old_root / "inputs" / name
            if sha256_file(path) != previous["input_hashes"][name]:
                raise ValueError("Reference order checksum changed")
            orders[seed] = read_json(path)
            trace_name = f"{rate_dir(args.reference_rate)}_seed_{seed}.json"
            trace_path = old_root / "inputs" / trace_name
            if sha256_file(trace_path) != previous["input_hashes"][trace_name]:
                raise ValueError("Reference arrivals checksum changed")
            expected = [dict(item, time=i/float(args.reference_rate)) for i, item in enumerate(orders[seed])]
            if read_json(trace_path)["arrivals"] != expected:
                raise ValueError("Reference arrivals/order mismatch")
            for policy in POLICIES:
                audit = read_json(case_path(old_root, args.reference_rate, seed, policy) / "validation.json")
                if not audit["valid"] or audit["completed_count"] != args.num_requests:
                    raise ValueError("Reference case was not validated")
        reference = dict(root=str(old_root), rate=args.reference_rate, seeds=seeds,
                         selection="Smallest-ID winning seed at 0.20; selected-seed exploratory extension")
    for old in (*OLD_ROOTS, *((args.reference_root.resolve(),) if args.reference_root else ())):
        if old.exists():
            print(f"Hashing read-only prior results: {old.name}", flush=True)
            history[str(old)] = {relative: sha256_file(old / relative) for relative in inventory(old)}
    write_json(root / "inputs/protected_files.json", {"sources": source_hashes, "history": history})
    write_json(root / "inputs/workspace_before.json", before)
    hashes = {}
    analysis_rates = sorted(set(rates + ([args.reference_rate] if reference else [])), key=float)
    for seed in seeds:
        if reference:
            order = orders[seed]
        else:
            order = [{"request_id": f"ddit_{resolution}_{i:05d}_{seed}", "resolution": resolution}
                     for resolution, count in (("720p", args.num_requests//4), ("2k", args.num_requests*3//4)) for i in range(count)]
            random.Random(seed).shuffle(order)
        path = root / "inputs" / f"order_seed_{seed}.json"
        write_json(path, order)
        hashes[path.name] = sha256_file(path)
        for rate in analysis_rates:
            path = root / "inputs" / f"{rate_dir(rate)}_seed_{seed}.json"
            if reference and rate == args.reference_rate:
                shutil.copyfile(args.reference_root / "inputs" / path.name, path)
            else:
                write_json(path, {"rate": rate, "seed": seed,
                                 "arrivals": [dict(item, time=i/float(rate)) for i, item in enumerate(order)]})
            hashes[path.name] = sha256_file(path)
    manifest = dict(kind="zimage_moderate_load", rates=analysis_rates, run_rates=rates, reference=reference,
                    seeds=seeds, num_requests=args.num_requests,
                    profile_sha256=sha256_file(root / "inputs/profile.json"), source_hashes=source_hashes, input_hashes=hashes,
                    primary="E2E P99 per seed, then mean across seeds; all declared rates retained",
                    inference=f"Exploratory, {len(seeds)} request order(s); no statistical significance claim",
                    deadline_multiplier=10, te_resource_mode="lane", num_nodes=2, gpus_per_node=8,
                    extra_communication_cost=False, legacy_results_reused=bool(reference),
                    consistency_rule="Positive mean P99 reduction and all seeds positive at every adjacent claimed load",
                    middle80="ceil(0.1*N) <= arrival_index < floor(0.9*N)", case_timeout_s=600, analysis_timeout_s=300)
    write_json(root / "inputs/manifest.json", manifest)
    (root / "usage.md").write_text(
        "# Z-Image paired moderate-load sweep\n\n"
        "Run from the repository with Python 3.10+ and Pillow. No GPU or unit-test suite is used.\n\n"
        "```powershell\npython -B examples/multimodal_gen/run_ddit_zimage_moderate_load.py "
        f"--rates {','.join(rates)} --seeds {','.join(map(str, seeds))} --num-requests {args.num_requests} "
        + (f'--reference-root "{args.reference_root}" --reference-rate {args.reference_rate} ' if reference else "")
        +
        "--out-dir \"C:\\Users\\woshi\\Desktop\\zimage_moderate_load_new_run\"\n```\n\n"
        "Existing output directories are rejected. status.json records progress; tmp contains process logs. "
        "summary_p99.csv contains the primary comparison; analysis/report.md explains all rates and safeguards. "
        "Both policies run on identical inputs at the new rates. Reference cases, when specified, are read-only; "
        "they are included only as labeled same-seed context and are never rerun.\n",
        encoding="utf-8",
    )


def check_protected(root):
    protected = read_json(root / "inputs/protected_files.json")
    changed = [path for path, digest in protected["sources"].items() if sha256_file(Path(path)) != digest]
    history_changes = []
    for old, recorded in protected["history"].items():
        parent = Path(old)
        if inventory(parent) != sorted(recorded):
            history_changes.append(old + ": file inventory changed")
        history_changes.extend(str(parent / relative) for relative, digest in recorded.items()
                               if not (parent / relative).is_file() or sha256_file(parent / relative) != digest)
    before = set(read_json(root / "inputs/workspace_before.json"))
    additions = sorted(set(inventory(REPO)) - before)
    noncode = [name for name in additions if Path(name).suffix not in (".py", ".mjs", ".js", ".ts")]
    manifest = read_json(root / "inputs/manifest.json")
    input_changes = [name for name, digest in manifest["input_hashes"].items()
                     if sha256_file(root / "inputs" / name) != digest]
    if sha256_file(root / "inputs/profile.json") != manifest["profile_sha256"]:
        input_changes.append("profile.json")
    result = dict(protected_source_changes=changed, historical_changes=history_changes,
                  workspace_additions=additions, new_noncode_files=noncode, input_changes=input_changes)
    write_json(root / "integrity.json", result)
    if changed or history_changes or noncode or input_changes:
        raise RuntimeError("Protection check failed; see integrity.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", default="0.10,0.15,0.20")
    parser.add_argument("--seeds", default="1001,1002,1003")
    parser.add_argument("--num-requests", type=int, default=1024)
    parser.add_argument("--profile-path", type=Path, default=Path(__file__).with_name("ddit_profile_a100_data.json"))
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--reference-root", type=Path, help="Completed experiment supplying order and a read-only reference load")
    parser.add_argument("--reference-rate", default="0.20")
    parser.add_argument("--stage", choices=("case", "analysis"), help=argparse.SUPPRESS)
    parser.add_argument("--rate", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--policy", choices=POLICIES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = (args.out_dir or DESKTOP / time.strftime("zimage_moderate_load_%Y%m%d_%H%M%S")).resolve()
    if DESKTOP.resolve() not in root.parents:
        raise ValueError("All outputs must be in a new Desktop directory")
    for protected in (REPO, *OLD_ROOTS, *((args.reference_root,) if args.reference_root else ())):
        protected = protected.resolve()
        if root == protected or root in protected.parents or protected in root.parents:
            raise ValueError("Output overlaps protected workspace/results")
    if args.stage:
        manifest = read_json(root / "inputs/manifest.json")
        if manifest.get("kind") != "zimage_moderate_load":
            raise ValueError("Not an owned experiment directory")
        if args.stage == "case":
            if args.rate not in manifest.get("run_rates", manifest["rates"]) or args.seed not in manifest["seeds"] or args.policy not in POLICIES:
                raise ValueError("Case is not in the declared experiment")
            run_case(root, args.rate, args.seed, args.policy)
        else:
            analyze(root)
        return
    rates = sorted({str(float(x)) for x in args.rates.split(",")}, key=float)
    args.reference_rate = str(float(args.reference_rate))
    if args.reference_root and (not math.isfinite(float(args.reference_rate))
                               or float(args.reference_rate) <= 0 or args.reference_rate in rates):
        raise ValueError("Reference rate must be positive and excluded from new run rates")
    seeds = [int(x) for x in args.seeds.split(",")]
    if (len(seeds) != len(set(seeds)) or not seeds or args.num_requests < 8 or args.num_requests % 4
            or any(not math.isfinite(float(r)) or float(r) <= 0 for r in rates)):
        raise ValueError("Unique seeds, finite positive rates, and request count divisible by four are required")
    root.mkdir(parents=True, exist_ok=False)
    for name in ("inputs", "runs", "analysis", "tmp"):
        (root / name).mkdir()
    os.environ.update(child_environment(root))
    state = dict(status="preparing", rates=rates, seeds=seeds, num_requests=args.num_requests,
                 planned_cases=len(rates)*len(seeds)*2, completed_cases=[])
    write_json(root / "status.json", state)
    print(f"Output: {root}", flush=True)
    started = time.monotonic()
    observed = defaultdict(list)
    try:
        prepare(root, args, rates, seeds)
        cases = [(r, s, p) for r in rates for s in seeds for p in POLICIES]
        for index, (rate, seed, policy) in enumerate(cases):
            label = f"{rate_dir(rate)}_seed_{seed}_{policy}"
            state.update(status="running", current_case=label)
            write_json(root / "status.json", state)
            elapsed = child(root, label, ["--stage", "case", "--rate", rate, "--seed", str(seed), "--policy", policy], 600)
            observed[policy].append(elapsed)
            m = read_json(case_path(root, rate, seed, policy) / "manifest.json")
            state["completed_cases"].append(dict(rate=rate, seed=seed, policy=policy, wall_s=elapsed, p99=m["p99"]))
            print(f"DONE {index+1}/{len(cases)} {label}; wall={elapsed:.1f}s; P99={m['p99']:.4f}s", flush=True)
            if all(observed[p] for p in POLICIES):
                estimate = sum(mean(observed[p]) for _, _, p in cases[index+1:])
                print(f"Remaining case estimate from observed wall times: {estimate:.0f}s (analysis excluded)", flush=True)
            write_json(root / "status.json", state)
        state.update(status="analyzing", current_case=None)
        write_json(root / "status.json", state)
        state["analysis_wall_s"] = child(root, "analysis", ["--stage", "analysis"], 300)
        check_protected(root)
        state.update(status="completed", total_wall_s=time.monotonic()-started)
        print(f"COMPLETED {len(cases)} cases; total wall={state['total_wall_s']:.1f}s; output={root}", flush=True)
    except BaseException as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error=repr(error), traceback=traceback.format_exc(), total_wall_s=time.monotonic()-started)
        raise
    finally:
        write_json(root / "status.json", state)


if __name__ == "__main__":
    main()
