"""Bounded CPU validation; all generated files stay in an external output root."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples/multimodal_gen"
TEST = REPO / "test/registered/unit/multimodal_gen/test_tetriserve_mock.py"


def standalone_tests():
    """Run unchanged test bodies without importing the GPU-serving CI wrapper.

    Only CI registration and CustomTestCase's retry/logging wrapper are replaced.
    No simulator, planner, estimator, test method or assertion is substituted.
    """
    tree = ast.parse(TEST.read_text(encoding="utf-8"), filename=str(TEST))
    tree.body = [
        node
        for node in tree.body
        if not (
            isinstance(node, ast.ImportFrom)
            and node.module in ("sglang.test.ci.ci_register", "sglang.test.test_utils")
        )
    ]
    namespace = {
        "__file__": str(TEST),
        "__name__": "tetriserve_standalone_tests",
        "CustomTestCase": unittest.TestCase,
        "register_cpu_ci": lambda **kwargs: None,
    }
    exec(compile(tree, str(TEST), "exec"), namespace)
    suite = unittest.TestSuite()
    for name, cls in namespace.items():
        if name.startswith("Test") and isinstance(cls, type):
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    print(
        "Standalone CPU mode: CI retry/logging wrapper omitted; policy unchanged.",
        flush=True,
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


def hashes(root):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--stage", choices=("tests", "simulate", "analysis"))
    parser.add_argument("--analysis-name", default="analysis")
    parser.add_argument("--standalone-test-child", action="store_true")
    args = parser.parse_args()
    if args.standalone_test_child:
        return standalone_tests()
    root = args.out_root.resolve()
    if Path(args.analysis_name).name != args.analysis_name:
        parser.error("--analysis-name must be a directory name, not a path")
    if root == REPO or REPO in root.parents:
        parser.error("Generated validation files must be outside the repository")
    for name in ("tests", "runs", "analysis", "tmp"):
        (root / name).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(REPO / "python"))
    for key in (
        "TMP",
        "TEMP",
        "MPLCONFIGDIR",
        "XDG_CACHE_HOME",
        "TORCH_HOME",
        "HF_HOME",
    ):
        env[key] = str(root / "tmp")
    python = [sys.executable, "-B", "-X", "utf8"]
    if args.stage == "tests":
        command = python + [str(Path(__file__)), "--standalone-test-child"]
        timeout = 300
    elif args.stage == "simulate":
        passed = json.loads((root / "tests/tests_status.json").read_text())
        if passed["returncode"] != 0:
            raise RuntimeError("Tests must pass before simulations")
        command = python + [
            str(EXAMPLES / "run_ddit_tetriserve_comparison.py"),
            "--baseline-root",
            str(args.baseline_root),
            "--profile-path",
            str(EXAMPLES / "ddit_profile_a100_data.json"),
            "--model-id",
            "z-image",
            "--rates",
            "0.2,0.6,1.0,2.0,burst",
            "--out-dir",
            str(root / "runs/comparison"),
        ]
        timeout = 1800
    else:
        command = python + [
            str(EXAMPLES / "analyze_ddit_tetriserve_comparison.py"),
            "--validation-root",
            str(root),
            "--baseline-root",
            str(args.baseline_root),
            "--out-dir",
            str(root / args.analysis_name),
        ]
        timeout = 300
    before = hashes(args.baseline_root) if args.baseline_root else None
    destination = root / ("tests" if args.stage != "analysis" else args.analysis_name)
    destination.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = destination / f"{args.stage}_{stamp}.log"
    status = {
        "command": command,
        "timeout_s": timeout,
        "log": str(log_path),
        "standalone_cpu_tests": args.stage == "tests",
    }
    start = time.monotonic()
    try:
        with log_path.open("x", encoding="utf-8") as log:
            completed = subprocess.run(
                command,
                cwd=REPO,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        status["returncode"] = completed.returncode
    except subprocess.TimeoutExpired:
        status.update(
            returncode=124, error="bounded child process timed out and was killed"
        )
    finally:
        status["wall_s"] = time.monotonic() - start
        if before is not None:
            status["baseline_unchanged"] = before == hashes(args.baseline_root)
            (destination / f"{args.stage}_baseline_hashes.json").write_text(
                json.dumps(before, indent=2), encoding="utf-8"
            )
        (destination / f"{args.stage}_status.json").write_text(
            json.dumps(status, indent=2), encoding="utf-8"
        )
    print(log_path.read_text(encoding="utf-8"))
    print(json.dumps(status, indent=2))
    return status["returncode"] if status.get("baseline_unchanged", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
