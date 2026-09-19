"""Run one TetriServe policy case by replaying existing DDiT arrivals (CPU only)."""

from __future__ import annotations

import argparse
from pathlib import Path

from ddit_mock_simulator import DEFAULT_PROFILE_PATH, DDiTProfile, resolve_path
from tetriserve_mock.policy import validate_profile
from tetriserve_mock.replay import load_case, reserve_output
from tetriserve_mock.simulator import execute_case


def add_common_arguments(parser):
    parser.add_argument(
        "--baseline-root",
        type=Path,
        required=True,
        help="Read-only root containing rr_*/<legacy_policy> outputs",
    )
    parser.add_argument("--profile-path", default=DEFAULT_PROFILE_PATH)
    parser.add_argument("--model-id", default="z-image")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="New output directory; existing directories are never overwritten",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--rate", default="1.0", help="Fixed requests/second, or burst")
    args = parser.parse_args(argv)
    profile_path = resolve_path(args.profile_path)
    profile = DDiTProfile.load(profile_path, args.model_id)
    validate_profile(profile, ("720p", "2k"))
    replay = load_case(args.baseline_root, args.rate, profile)
    output = reserve_output(args.out_dir, args.baseline_root)
    result = execute_case(replay, profile_path, args.model_id, output)
    summary = result["summary"]
    print(
        f"Completed TetriServe rate={replay.rate}: {summary['completed_count']}/128 requests; "
        f"p50={summary['p50']:.6f}s p99={summary['p99']:.6f}s; output={output}"
    )


if __name__ == "__main__":
    main()
