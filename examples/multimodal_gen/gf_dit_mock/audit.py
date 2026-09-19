"""Runtime evidence checks for formal cases, not a test harness."""

from collections import Counter, defaultdict
import math

from analyze_ddit_tetriserve_comparison import request_metrics

EPS = 1e-6
WAIT_FIELDS = ("wait_te", "wait_dit", "pause", "wait_vae")


def close(a, b, label):
    if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=EPS):
        raise RuntimeError(f"{label}: {a} != {b}")


def disjoint(spans, label):
    grouped = defaultdict(list)
    for resource, start, end, rid in spans:
        if end < start - EPS:
            raise RuntimeError(f"Negative interval: {label}")
        if end > start + EPS:
            grouped[resource].append((start, end, rid))
    for resource, intervals in grouped.items():
        intervals.sort()
        for prev, curr in zip(intervals, intervals[1:]):
            if curr[0] < prev[1] - EPS:
                raise RuntimeError(f"Overlapping {label} {resource}: {prev}, {curr}")


def audit_result(result, replay, profile):
    expected = [(a.request_id, a.resolution, a.time) for a in replay.arrivals]
    arrivals = [(r["request_id"], r["resolution"], r["time"])
                for r in result["op_trace"] if r["event"] == "arrival"]
    if expected != arrivals or len(set(a[0] for a in arrivals)) != 128:
        raise RuntimeError("Input IDs/order/timestamps changed")
    if Counter(a[1] for a in arrivals) != {"720p": 32, "2k": 96}:
        raise RuntimeError("Wrong resolution population")
    if result["summary"]["completed_count"] != 128 or len(result["lifecycle"]) != 128:
        raise RuntimeError("Incomplete case")
    records, changes = defaultdict(list), defaultdict(list)
    for r in result["op_trace"]:
        records[r["request_id"]].append(r)
    for r in result["rank_switch"]:
        changes[r["request_id"]].append(r)
    ownership, execution, te_lanes, checked = [], [], [], []
    last = max(a.time for a in replay.arrivals)
    by_id = {r["request_id"]: r for r in result["lifecycle"]}
    if set(by_id) != {a[0] for a in expected}:
        raise RuntimeError("Lifecycle population differs")
    for rid, res, time in expected:
        row, trace, switches = by_id[rid], records[rid], changes[rid]
        node = int(row["node_id"])
        if node not in (0, 1) or row["resolution"] != res or row["steps"] != 50:
            raise RuntimeError("Invalid lifecycle")
        close(row["add_time"], time, "arrival")
        close(row["deadline_s"], time + 10 * profile.unit_slo(res, gpu_count=8), "deadline")
        for r in trace + switches:
            if "node_id" in r and r["node_id"] != node:
                raise RuntimeError("Request crossed node boundary")
            for field in ("ranks", "old_ranks", "new_ranks"):
                if field in r and (len(r[field]) != len(set(r[field])) or
                                   not set(r[field]) <= set(range(node * 8, (node + 1) * 8))):
                    raise RuntimeError("Duplicate/cross-node ranks")
        starts = [r for r in trace if r["event"] == "dit_step_start"]
        ends = [r for r in trace if r["event"] == "dit_step_done"]
        if sorted(r["step"] for r in starts) != list(range(50)) or sorted(r["step"] for r in ends) != list(range(50)):
            raise RuntimeError("Missing/duplicate DiT step")
        for start in starts:
            done = next(r for r in ends if r["step"] == start["step"])
            if start["k"] not in (1, 2, 4, 8) or len(start["ranks"]) != start["k"] or start["ranks"] != done["ranks"]:
                raise RuntimeError("Invalid/inflight rank assignment")
            close(start["duration_s"], profile.dit_step_times[res][start["k"]], "step cost")
            close(done["time"], start["time"] + start["duration_s"], "step finish")
            if any(c["old_ranks"] != c["new_ranks"] and start["time"] + EPS < c["time"] < done["time"] - EPS for c in switches):
                raise RuntimeError("Rank switch inside a running step")
            execution.extend((rank, start["time"], done["time"], rid) for rank in start["ranks"])
        for event, done_event, start_key, end_key in (
            ("text_encoder_start", "text_encoder_done", "text_start", "text_end"),
            ("vae_start", "vae_done", "vae_start", "vae_end"),
        ):
            beginning = [r for r in trace if r["event"] == event]
            ending = [r for r in trace if r["event"] == done_event]
            if len(beginning) != 1 or len(ending) != 1:
                raise RuntimeError("Incomplete TE/VAE events")
            a, b = beginning[0], ending[0]
            cost = profile.text_encoder_times[res] if event == "text_encoder_start" else profile.vae_times[res][1]
            close(a["time"], row[start_key], "stage start")
            close(b["time"], row[end_key], "stage end")
            close(b["time"] - a["time"], cost, "stage service")
            close(a["duration_s"], cost, "stage profile")
            if event == "text_encoder_start":
                te_lanes.append((node, a["time"], b["time"], rid))
            else:
                if a["k"] != 1 or len(a["ranks"]) != 1:
                    raise RuntimeError("GF-DiT VAE must be single rank")
                execution.append((a["ranks"][0], a["time"], b["time"], rid))
        computed, _, owned = request_metrics(row, trace, switches, profile, last)
        raw = [computed[k] for k in WAIT_FIELDS]
        if any(not math.isfinite(v) or v < -EPS for v in raw):
            raise RuntimeError("Negative/nonfinite waiting time")
        computed["positive_wait_s"] = sum(max(0, v) for v in raw)
        computed["numerical_wait_residual_s"] = sum(min(0, v) for v in raw)
        computed["queue_free"] = computed["positive_wait_s"] <= EPS
        close(computed["latency"], row["total_latency_s"], "latency accounting")
        close(computed["gpu_seconds"], computed["ownership"], "GPU accounting")
        checked.append(computed)
        ownership.extend(owned)
    for spans, label in ((ownership, "ownership"), (execution, "execution"), (te_lanes, "TE lane")):
        disjoint(spans, label)
    owned = defaultdict(list)
    for rank, a, b, rid in ownership:
        owned[(rank, rid)].append((a, b))
    for rank, a, b, rid in execution:
        covered = sum(max(0, min(b, y) - max(a, x)) for x, y in owned[(rank, rid)])
        close(covered, b - a, "execution covered by ownership")
    return {
        "valid": True, "completed_count": 128, "resolution_counts": {"720p": 32, "2k": 96},
        "workload_sha256": replay.workload_hash, "inflight_rank_changes": 0,
        "queue_free_count": sum(r["queue_free"] for r in checked),
        "queue_free_case": all(r["queue_free"] for r in checked),
        "max_wait_s": max(r["positive_wait_s"] for r in checked), "requests": checked,
    }
