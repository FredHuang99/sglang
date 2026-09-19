"""Write the SLO5 interpretation from an already completed Hungry/GF comparison."""

import argparse
import csv
import json
from pathlib import Path

from tetriserve_mock.replay import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    repo = Path(__file__).resolve().parents[2]
    if Path.home() / "Desktop" not in root.parents or repo == root or repo in root.parents:
        raise ValueError("Analysis must remain in the completed Desktop experiment")
    if json.loads((root / "status.json").read_text())["status"] != "completed":
        raise ValueError("All eight cases must have completed")

    def read(name):
        with (root / "analysis" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    comparisons, metrics, changes = read("slo5_comparison"), read("metrics"), read("hungry_old_vs_fixed")
    paired, windows = read("paired_requests"), read("windows")
    overall = [r for r in comparisons if r["resolution"] == "all"]
    rates = [r["rate"] for r in overall]

    def metric(rate, policy):
        return next(r for r in metrics if (r["rate"], r["policy"], r["resolution"]) == (rate, policy, "all"))

    lines = ["# Corrected Hungry versus GF-DiT: complete SLO5 comparison", "",
             "## Scope and checks", "",
             "Eight corrected Hungry cases ran once each. GF-DiT was not rerun or modified. All cases use identical GF input replay, profile, two eight-A100 nodes, Z-Image, 128 requests (32 720p / 96 2k) and 50 steps.",
             "Every corrected run passes completion, exact-step, node-local rank, disjoint execution/ownership, no in-flight resize and time/resource integral checks. All eight completed with 128 requests. No unit tests or synthetic performance cases were run.",
             "SLO5 = fraction with (VAE end - original arrival) <= 5B. B = TE + 50 * DiT[8] + VAE[8]. Budgets: 720p 85.360940 s; 2k 104.773205 s. GF-DiT's internal planning deadline remains 10B, not 5B.", "",
             "## Overall attainment", "",
             "| Load (req/s) | Hungry | GF-DiT | Hungry gain (percentage points) | Extra passed requests |",
             "|---|---:|---:|---:|---:|"]
    for r in overall:
        lines.append(f'| {r["rate"]} | {100*float(r["hungry_slo5"]):.4f}% ({r["hungry_slo5_count"]}/128) | {100*float(r["gf_slo5"]):.4f}% ({r["gf_slo5_count"]}/128) | {float(r["hungry_slo5_gain_pp"]):+.4f} | {int(r["hungry_slo5_count"])-int(r["gf_slo5_count"]):+d} |')
    lines += ["", "Hungry has a small SLO5 advantage at 0.6/1.0/2.0 and ties at the other five loads; this does not imply dominance in average/tail latency or resource cost.", "",
              "## Resolution and paired outcomes", "",
              "| Load | Resolution | Hungry passed | GF passed | H-only | GF-only |",
              "|---|---|---:|---:|---:|---:|"]
    for r in comparisons:
        if r["resolution"] != "all" and r["rate"] not in ("0.02", "0.04", "0.06"):
            lines.append(f'| {r["rate"]} | {r["resolution"]} | {r["hungry_slo5_count"]}/{r["count"]} | {r["gf_slo5_count"]}/{r["count"]} | {r["hungry_only"]} | {r["gf_only"]} |')
    lines += ["", "At 0.6 the net two additional passes come from 720p; at 1.0 the net one comes from 720p; at 2.0 the net one comes from 2k. Equal counts in one resolution do not mean the same requests passed: paired_requests.csv retains every differing outcome.", "",
              "## Mechanism and counterexamples", "",
              "Hungry retains its running ranks and gives eligible under-provisioned requests step-boundary scale-up priority before starting waiting DiT requests. GF-DiT releases ranks at each step, allocates minimum deadline-feasible widths in EDF order, then assigns surplus where predicted completion improves. It may resize down as well as up. Neither is explicitly optimizing the measured 5B cutoff here.",
              "The trace is consistent with a tradeoff: Hungry speeds selected running requests across the tighter 5B threshold, while GF often spends fewer GPU-seconds and reduces aggregate waiting. Some Hungry-only wins instead include lower TE-admission waiting, so the difference is not exclusively a DiT service-time effect. Common TE admission depends on current free ranks and can also change routing.", "",
              "At 2.0, request ddit_2k_00050_42 illustrates the service-time mechanism. The next table also gives the opposite outcome at 0.6, avoiding a one-sided anecdote.", "",
              "| Load | Request | Outcome | H/GF E2E (s) | H/GF DiT service (s) | H/GF TE wait (s) | H/GF GPU-s |",
              "|---|---|---|---:|---:|---:|---:|"]
    for rate, rid in (("2.0", "ddit_2k_00050_42"), ("0.6", "ddit_2k_00015_42"), ("0.6", "ddit_720p_00018_42")):
        p = next(r for r in paired if r["rate"] == rate and r["request_id"] == rid)
        values = [f'{float(p["hungry_"+key]):.3f} / {float(p["gf_"+key]):.3f}' for key in ("latency", "dit", "wait_te", "gpu_seconds")]
        lines.append(f'| {rate} | {rid} | {p["slo5_outcome"]} | ' + " | ".join(values) + " |")
    lines += ["", "## Do not conflate SLO5 with overall performance", "",
              "All values below are Hungry / GF-DiT. A smaller service time can coexist with more admission waiting and greater GPU cost.", "",
              "| Load | Mean E2E (s) | p99 (s) | Mean DiT (s) | Mean waiting (s) | GPU-s/request | SLO10 passes |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for rate in rates[3:]:
        h, g = metric(rate, "hungry_first"), metric(rate, "gf_dit")
        values = [f'{float(h[key]):.3f} / {float(g[key]):.3f}' for key in ("mean", "p99", "mean_dit", "mean_total_wait_s", "mean_gpu_seconds")]
        lines.append(f'| {rate} | ' + " | ".join(values) + f' | {h["slo10_count"]} / {g["slo10_count"]} |')
    lines += ["", "GF has lower mean E2E and GPU-seconds on all five main loads, and better p99 on 0.6/1.0/2.0/burst. Hungry has better p99 at 0.2. GF also has more SLO10 passes on the four congested loads; the SLO5 advantage must not be generalized to arbitrary deadlines.", "",
              "## Impact of the repair", "",
              "| Load | Old -> fixed SLO5 passes | Mean latency reduction | p99 reduction |",
              "|---|---:|---:|---:|"]
    for r in changes[3:]:
        mean_gain = 100 * (1 - float(r["fixed_mean"]) / float(r["old_mean"]))
        p99_gain = 100 * (1 - float(r["fixed_p99"]) / float(r["old_p99"]))
        lines.append(f'| {r["rate"]} | {r["old_slo5_count"]} -> {r["fixed_slo5_count"]} | {mean_gain:.2f}% | {p99_gain:.2f}% |')
    lines += ["", "The repair removes rank claims while an older-width step is still executing, and makes execution/ownership accounting consistent. Three isolated loads are unchanged; not every latency reduction changes a binary SLO outcome.", "",
              "## Queue and draining", "",
              "The three lowest rates have 128/128 queue-free requests for both policies, identical latency/resource allocations and saturated SLO5. At 0.2 all requests pass SLO5 but only 11 Hungry and 4 GF requests have zero lifecycle waiting; do not call this a no-queue experiment.", "",
              "| Load | Policy | Window | Mean queue | Queue nonempty (%) | Draining time (s) |",
              "|---|---|---|---:|---:|---:|"]
    for w in windows:
        if w["rate"] in ("0.2", "0.6", "2.0", "burst") and w["window"] == ("drain" if w["rate"] == "burst" else "arrival"):
            lines.append(f'| {w["rate"]} | {w["policy"]} | {w["window"]} | {float(w["avg_queue"]):.3f} | {100*float(w["nonempty_fraction_queue"]):.2f} | {float(w["drain_s"]):.3f} |')
    lines += ["", "Both keep their own policy after the last arrival until all VAEs complete; neither drops expired requests nor switches to a shared FIFO drain. Burst is a finite-batch drain experiment, not steady-state throughput.", "",
              "## Claim boundary", "",
              "The defensible result is a modest SLO5 attainment tradeoff on this particular trace: +2, +1, +1 requests at 0.6, 1.0, 2.0. One request is 0.78125 percentage points overall. Do not call this statistical significance, overall superiority or a native GPU-system result. Communication, migration, interference and CPU scheduling costs remain outside the common cost model; all three winning loads reuse one input order rather than independent repetitions.", "",
              "Artifacts: summary_slo5.csv; analysis/slo5_comparison.csv; paired_requests.csv; slo5_cohorts.csv; metrics.csv; windows.csv; draining.csv; hungry_old_vs_fixed.csv; runs/ contains all eight raw traces and validation records."]
    output = root / "analysis/slo5_findings.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "analysis/findings_provenance.json").write_text(json.dumps({
        "script": str(Path(__file__).resolve()), "script_sha256": sha256_file(Path(__file__)),
        "inputs": {name: sha256_file(root / "analysis" / f"{name}.csv") for name in
                   ("slo5_comparison", "metrics", "hungry_old_vs_fixed", "paired_requests", "windows")},
        "simulation_rerun": False,
    }, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
