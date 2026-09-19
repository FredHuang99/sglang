"""Run only TetriServe; join unchanged legacy summaries in a separate output tree."""

from __future__ import annotations

import argparse
import csv
import json

from ddit_mock_simulator import DDiTProfile, _write_csv, parse_csv, resolve_path
from ddit_tetriserve_mock_simulator import add_common_arguments
from run_ddit_mock_sweep import SUMMARY_METRICS
from tetriserve_mock.policy import POLICY, UPSTREAM_COMMIT, validate_profile
from tetriserve_mock.replay import (
    BASELINE_POLICIES,
    DEFAULT_RATES,
    LIMITATIONS,
    WAIT_METRICS,
    baseline_wait_rows,
    load_case,
    normalize_rate,
    rate_dir,
    reserve_output,
    verify_unchanged,
    wait_metrics,
)
from tetriserve_mock.simulator import execute_case


def prepare_comparison(root, rates, profile):
    """Validate all inputs before any simulation or creation of an output directory."""
    cases = {}
    common_order = None
    for rate in rates:
        reference = None
        for policy in BASELINE_POLICIES:
            case = load_case(root, rate, profile, policy)
            if reference is not None and reference != case.arrivals:
                raise ValueError(
                    f"Policies used different input workloads at rate={rate}"
                )
            reference = case.arrivals
            order = [(a.request_id, a.resolution) for a in case.arrivals]
            if common_order is not None and common_order != order:
                raise ValueError("Request order differs across rates (including burst)")
            common_order = order
            cases[(rate, policy)] = case
    return cases


def write_tables(out_dir, rates, table):
    policies = (*BASELINE_POLICIES, POLICY)
    metrics = (*SUMMARY_METRICS, *WAIT_METRICS)
    for metric in metrics:
        with (out_dir / f"summary_{metric}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.writer(stream)
            writer.writerow(["request_rate", *policies])
            for rate in rates:
                writer.writerow(
                    [rate, *[table[(rate, policy)][metric] for policy in policies]]
                )
    try:
        from openpyxl import Workbook
    except ImportError:
        return "csv_only (openpyxl unavailable)"
    workbook = Workbook()
    workbook.remove(workbook.active)
    for metric in metrics:
        sheet = workbook.create_sheet(metric[:31])
        sheet.append(["request_rate", *policies])
        for rate in rates:
            sheet.append(
                [rate, *[table[(rate, policy)][metric] for policy in policies]]
            )
        sheet.freeze_panes = "B2"
        sheet.column_dimensions["A"].width = 18
        for column in "BCDEFG":
            sheet.column_dimensions[column].width = 21
    workbook.save(out_dir / "summary.xlsx")
    return "xlsx_and_csv"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--rates", default=",".join(DEFAULT_RATES))
    args = parser.parse_args(argv)
    rates = [normalize_rate(rate) for rate in parse_csv(args.rates)]
    if not rates or len(set(rates)) != len(rates):
        parser.error("--rates must contain unique, non-empty rates")
    profile_path = resolve_path(args.profile_path)
    profile = DDiTProfile.load(profile_path, args.model_id)
    validate_profile(profile, ("720p", "2k"))
    cases = prepare_comparison(args.baseline_root, rates, profile)
    out_dir = reserve_output(args.out_dir, args.baseline_root)
    status = {
        "status": "running",
        "rates": rates,
        "upstream_commit": UPSTREAM_COMMIT,
        "legacy_runs_executed": 0,
        "completed_tetriserve_rates": [],
        "limitations": LIMITATIONS,
        "legacy_inputs": {
            f"{rate}/{policy}": case.hashes for (rate, policy), case in cases.items()
        },
    }
    manifest_path = out_dir / "comparison_manifest.json"
    table = {}
    try:
        manifest_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        for rate in rates:
            for policy in BASELINE_POLICIES:
                case = cases[(rate, policy)]
                rows = baseline_wait_rows(case)
                table[(rate, policy)] = {**case.summary, **wait_metrics(rows)}
                diagnostic_dir = out_dir / rate_dir(rate) / "legacy_wait_breakdown"
                diagnostic_dir.mkdir(parents=True, exist_ok=True)
                _write_csv(diagnostic_dir / f"{policy}.csv", rows)
            replay = cases[(rate, "naive_greedy")]
            case_out = out_dir / rate_dir(rate) / POLICY
            case_out.mkdir(parents=True, exist_ok=False)
            result = execute_case(replay, profile_path, args.model_id, case_out)
            table[(rate, POLICY)] = result["summary"]
            status["completed_tetriserve_rates"].append(rate)
            manifest_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
            print(
                f"Completed TetriServe {rate}: {result['summary']['completed_count']}/128; "
                "legacy results reused, not rerun",
                flush=True,
            )
        for case in cases.values():
            verify_unchanged(case)
        status["summary_format"] = write_tables(out_dir, rates, table)
        status["status"] = "completed"
        print(f"Comparison complete: {out_dir}")
    except Exception as error:
        status.update(status="failed", error=repr(error))
        raise
    finally:
        manifest_path.write_text(json.dumps(status, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
