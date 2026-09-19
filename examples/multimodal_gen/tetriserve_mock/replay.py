"""Read-only baseline replay, provenance and common-backend validation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ddit_mock_simulator import DDiTProfile, normalize_model_id, parse_rate

BASELINE_POLICIES = ("naive", "naive_greedy", "hungry_first", "wsjf", "wsjf_scale_up")
DEFAULT_RATES = ("0.2", "0.6", "1.0", "2.0", "burst")
WAIT_METRICS = (
    "mean_queue_to_text_s",
    "mean_queue_to_dit_s",
    "mean_inter_block_wait_s",
    "mean_dit_compute_s",
    "mean_vae_service_s",
    "mean_total_wait_s",
    "wait_fraction",
)
LIMITATIONS = [
    "Scheduling-policy comparison on the common two-node backend, not native TetriServe E2E.",
    "Fixed-interval/burst legacy replay, not the paper's Poisson single-node workload.",
    "Legacy five-policy results are reused unchanged, including known in-flight scale-up behavior.",
    "No migration, extra communication, interference or CPU scheduler cost is added to simulated time.",
    "SLO uses eight-GPU TE+DiT+VAE reference, not the paper's opt-k reference.",
]


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_rate(raw: str) -> str:
    rate = parse_rate(raw)
    return "burst" if rate is None else str(float(rate))


def rate_dir(rate: str) -> str:
    return "rr_" + normalize_rate(rate).replace(".", "p")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"Invalid JSON at {path}:{number}") from error


def read_lifecycle(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass(frozen=True)
class Arrival:
    request_id: str
    resolution: str
    time: float


@dataclass
class ReplayCase:
    directory: Path
    rate: str
    arrivals: tuple[Arrival, ...]
    summary: dict
    lifecycle: list[dict]
    hashes: dict[str, str]
    dit_compute: dict[str, float]

    @property
    def workload_hash(self) -> str:
        payload = [[a.request_id, a.resolution, a.time] for a in self.arrivals]
        return hashlib.sha256(
            json.dumps(payload, separators=(",", ":")).encode()
        ).hexdigest()


def load_case(
    root: Path,
    rate: str,
    profile: DDiTProfile,
    policy: str = "naive_greedy",
    *,
    expected_count: int = 128,
) -> ReplayCase:
    directory = root.resolve() / rate_dir(rate) / policy
    names = (
        "summary.json",
        "ddit_lifecycle.csv",
        "ddit_op_trace.jsonl",
        "ddit_rank_switch.jsonl",
    )
    hashes = {name: sha256_file(directory / name) for name in names}
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    required = {
        "num_nodes": 2,
        "gpus_per_node": 8,
        "te_resource_mode": "lane",
        "num_requests": expected_count,
        "completed_count": expected_count,
        "policy": policy,
    }
    for key, value in required.items():
        if summary.get(key) != value:
            raise ValueError(f"Baseline {directory}: {key} must be {value!r}")
    if normalize_model_id(summary["model_id"]) != normalize_model_id(profile.model_id):
        raise ValueError("Baseline/profile model mismatch")
    if normalize_rate(str(summary["rate"])) != normalize_rate(rate):
        raise ValueError("Baseline rate mismatch")
    arrivals, step_counts, dit_compute = [], Counter(), Counter()
    steps_seen = set()
    for record in read_jsonl(directory / "ddit_op_trace.jsonl"):
        event = record.get("event")
        if event == "arrival":
            arrivals.append(
                Arrival(
                    record["request_id"], record["resolution"], float(record["time"])
                )
            )
        elif event in ("dit_step_start", "text_encoder_start", "vae_start"):
            resolution = record["resolution"]
            if event == "dit_step_start":
                expected = profile.dit_step_times[resolution][int(record["k"])]
                identity = (record["request_id"], int(record["step"]))
                if identity in steps_seen:
                    raise ValueError(f"Duplicate baseline step: {identity}")
                steps_seen.add(identity)
                step_counts[record["request_id"]] += 1
                dit_compute[record["request_id"]] += float(record["duration_s"])
            elif event == "vae_start":
                expected = profile.vae_times[resolution][int(record["k"])]
            else:
                expected = profile.text_encoder_times[resolution]
            if not math.isclose(
                float(record["duration_s"]), expected, rel_tol=1e-8, abs_tol=1e-9
            ):
                raise ValueError(
                    f"Profile cost differs from baseline {directory}: {record}"
                )
    if (
        len(arrivals) != expected_count
        or len({a.request_id for a in arrivals}) != expected_count
    ):
        raise ValueError("Baseline has missing/duplicate arrival records")
    if expected_count == 128 and Counter(a.resolution for a in arrivals) != {
        "720p": 32,
        "2k": 96,
    }:
        raise ValueError("Expected 32 720p and 96 2k requests")
    numeric_rate = parse_rate(rate)
    for index, arrival in enumerate(arrivals):
        expected_time = 0.0 if numeric_rate is None else index / numeric_rate
        if not math.isclose(arrival.time, expected_time, abs_tol=1e-9, rel_tol=1e-10):
            raise ValueError(
                "Arrival trace is not the agreed fixed-interval/burst workload"
            )
        if step_counts[arrival.request_id] != profile.dit_step_num:
            raise ValueError(f"Incomplete baseline steps: {arrival.request_id}")
    lifecycle = read_lifecycle(directory / "ddit_lifecycle.csv")
    by_id = {row["request_id"]: row for row in lifecycle}
    if len(lifecycle) != expected_count or set(by_id) != {
        a.request_id for a in arrivals
    }:
        raise ValueError("Lifecycle and arrival IDs differ")
    for arrival in arrivals:
        row = by_id[arrival.request_id]
        if (
            row["resolution"] != arrival.resolution
            or not row["vae_end"]
            or int(row["steps"]) != profile.dit_step_num
            or not math.isclose(float(row["add_time"]), arrival.time, abs_tol=1e-9)
        ):
            raise ValueError(f"Invalid baseline lifecycle for {arrival.request_id}")
    return ReplayCase(
        directory,
        normalize_rate(rate),
        tuple(arrivals),
        summary,
        lifecycle,
        hashes,
        dict(dit_compute),
    )


def wait_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {key: 0.0 for key in WAIT_METRICS}
    fields = (
        "queue_to_text_s",
        "queue_to_dit_s",
        "inter_block_wait_s",
        "dit_compute_s",
        "vae_service_s",
        "total_wait_s",
    )
    result = {
        f"mean_{key}": sum(float(row[key]) for row in rows) / len(rows)
        for key in fields
    }
    latency = sum(float(row["total_latency_s"]) for row in rows)
    result["wait_fraction"] = (
        sum(float(row["total_wait_s"]) for row in rows) / latency if latency else 0.0
    )
    return result


def baseline_wait_rows(case: ReplayCase) -> list[dict]:
    rows = []
    for original in case.lifecycle:
        row = dict(original)
        queue_te = float(row["text_start"]) - float(row["add_time"])
        queue_dit = float(row["dit_start"]) - float(row["text_end"])
        compute = case.dit_compute[row["request_id"]]
        pauses = float(row["dit_end"]) - float(row["dit_start"]) - compute
        if abs(pauses) < 1e-8:
            pauses = 0.0
        # Keep substantial negative legacy residuals visible instead of "repairing" old data.
        row.update(
            queue_to_text_s=queue_te,
            queue_to_dit_s=queue_dit,
            dit_compute_s=compute,
            inter_block_wait_s=pauses,
            vae_service_s=float(row["vae_end"]) - float(row["vae_start"]),
            total_wait_s=queue_te
            + queue_dit
            + pauses
            + float(row["vae_start"])
            - float(row["dit_end"]),
        )
        rows.append(row)
    return rows


def verify_unchanged(case: ReplayCase) -> None:
    for name, digest in case.hashes.items():
        if sha256_file(case.directory / name) != digest:
            raise RuntimeError(
                f"Baseline changed during execution: {case.directory / name}"
            )


def reserve_output(out_dir: Path, baseline_root: Path) -> Path:
    out_dir, baseline_root = out_dir.resolve(), baseline_root.resolve()
    if (
        out_dir == baseline_root
        or baseline_root in out_dir.parents
        or out_dir in baseline_root.parents
    ):
        raise ValueError("Output must be separate from the read-only baseline tree")
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir
