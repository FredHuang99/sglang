"""Step 1C self-checks (plan section 6.2-6.5, 6.7) on small runs. Writes JSON + a short markdown per check into <checks dir>.

usage: python -m pave_sim.osdi.selfcheck --inputs <inputs> --checks <checks dir> [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .invariants import check as inv_check, idle_while_waiting
from .run import PIPELINES, load_case, simulate
from .workload import poisson_ticks

HOUR_LONG, HOUR_MIX, HOUR_SHORT = 66, 57, 56   # 10-18 06:00, 10-17 21:00, 10-17 20:00


def cfg(pipeline, policy, rate, trace, seed=0, **extra):
    c = {"pipeline": pipeline, "policy": policy, "rate": rate, "trace": trace, "arrival": {"kind": "poisson", "seed": seed}}
    c.update(extra)
    return c


def vote(hour, window=60, long_len=None):
    t = {"kind": "vote", "hour": hour, "window_s": window}
    if long_len:
        t["long_len"] = long_len
    return t


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--checks", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.checks)
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    def sim(c):
        return simulate(a.inputs, c, None, events=False, return_result=True)

    # 6.2 invariants: every policy x every pipeline on a mixed hour (and Cornserve on all), two rates
    inv = []
    policies = ["static_low", "static_peak", "helix", "cornserve", "dynamollm", "splitwise", "pave", "pave_v0", "oracle"]
    for p in PIPELINES:
        for pol in policies:
            for rate_frac in ((0.8,) if a.quick else (0.5, 0.9)):
                settings, case, ladder = load_case(str(Path(a.inputs).resolve()), p, "hardware_matched", "interp")
                rate = round(60 * ladder.caps(PIPELINES[p]["lo"])[0] * rate_frac, 2)
                extra = {"params": {"plan_length": 1100 if p.startswith("HY") else 330}} if pol == "helix" else {}
                s, r = sim(cfg(p, pol, rate, vote(HOUR_MIX), **extra))
                res = inv_check(r)
                res.update(pipeline=p, policy=pol, rate=rate, idle_while_waiting=idle_while_waiting(r), flips=s["flips"])
                inv.append(res)
                print("inv", p, pol, rate, res["ok"], res["error_count"], flush=True)
    report["6.2_invariants"] = {"ok": all(x["ok"] for x in inv), "runs": inv}

    # 6.3a no-queue latency at very low rate: latency == sum of service times on the instances used
    lowq = []
    for p in PIPELINES:
        c = cfg(p, "static_low", 0.2, vote(HOUR_MIX))
        c["arrival"] = {"kind": "equal", "seed": 0}
        s, r = sim(c)
        excess = []
        for q in r["requests"]:
            atts = [x for x in r["attempts"] if x["request_id"] == q["id"]]
            service = sum(x["exit_s"] - x["start_s"] for x in atts)
            excess.append(q["finished_s"] - q["arrival_s"] - service)
        lowq.append({"pipeline": p, "requests": len(excess), "max_wait_s": max(excess), "attainment_2x": s["attainment"]["2"]})
    report["6.3a_no_queue"] = {"ok": all(x["max_wait_s"] < 1e-6 and x["attainment_2x"] == 1.0 for x in lowq), "runs": lowq,
                               "note": "equally spaced arrivals every 300 s; max_wait_s = latency - sum of executed service times"}

    # 6.3b saturation: fixed configuration at 2x its capacity with a constant length -> completion rate ~= model capacity
    sat = []
    for p in PIPELINES:
        settings, case, ladder = load_case(str(Path(a.inputs).resolve()), p, "hardware_matched", "interp")
        P = PIPELINES[p]
        for pol, lvl in (("static_low", 0), ("static_peak", ladder.K)):
            for L in (P["lo"], P["hi"]):
                cap = 60 * ladder.caps(L)[lvl]
                s, r = sim(cfg(p, pol, round(2 * cap, 3), {"kind": "const", "length": L}, seed=1))
                fin = np.sort([q["finished_s"] for q in r["requests"]])
                n = ((fin > 900) & (fin <= 3600)).sum()
                measured = n / (2700 / 60)
                sat.append({"pipeline": p, "policy": pol, "length": L, "model_capacity_req_min": cap, "measured_req_min": measured,
                            "rel_err": measured / cap - 1})
    report["6.3b_saturation"] = {"ok": all(abs(x["rel_err"]) <= 0.02 for x in sat), "runs": sat,
                                 "note": "completions in (900 s, 3600 s] / 45 min at 2x capacity, constant PE length"}

    # 6.3c Poisson arrivals
    pois = []
    for rate in (4.0, 10.0):
        counts, cvs = [], []
        for seed in range(30):
            t = poisson_ticks(rate, seed)
            g = np.diff([0] + t) / 1e9
            counts.append(len(t)); cvs.append(g.std() / g.mean())
        pois.append({"rate": rate, "mean_count": float(np.mean(counts)), "expected": rate * 60, "z": (np.mean(counts) - rate * 60) / math.sqrt(rate * 60 / 30),
                     "mean_cv": float(np.mean(cvs)), "same_seed_identical": poisson_ticks(rate, 7) == poisson_ticks(rate, 7),
                     "different_seed_differs": poisson_ticks(rate, 7) != poisson_ticks(rate, 8)})
    report["6.3c_poisson"] = {"ok": all(abs(x["z"]) < 3 and abs(x["mean_cv"] - 1) < 0.05 and x["same_seed_identical"] and x["different_seed_differs"] for x in pois), "runs": pois}

    # 6.4 degenerate cases: policies switched off == fixed configuration, request by request
    deg = []
    for p in ("HY_W21", "QW_W21"):
        settings, case, ladder = load_case(str(Path(a.inputs).resolve()), p, "hardware_matched", "interp")
        rate = round(0.8 * 60 * ladder.caps(PIPELINES[p]["lo"])[0], 2)
        base_lw, rb = sim(cfg(p, "static_low", rate, vote(HOUR_MIX)))
        base_ec, rbe = sim(cfg(p, "static_low", rate, vote(HOUR_MIX), overrides={"routing": "estimated_completion"}))
        cases = [("pave h=inf vs static_low (EC routing)", cfg(p, "pave", rate, vote(HOUR_MIX), params={"h": 1e18}), rbe),
                 ("dynamollm period=inf vs static_low", cfg(p, "dynamollm", rate, vote(HOUR_MIX), params={"period_s": 1e9}), rb),
                 ("splitwise theta=inf vs static_low", cfg(p, "splitwise", rate, vote(HOUR_MIX), params={"theta_s": 1e18}), rb)]
        for name, c, ref in cases:
            s, r = sim(c)
            same = [q["finished_s"] for q in r["requests"]] == [q["finished_s"] for q in ref["requests"]]
            deg.append({"pipeline": p, "case": name, "identical_finish_times": same, "flips": s["flips"]})
        for L in (PIPELINES[p]["lo"], PIPELINES[p]["hi"]):
            s, r = sim(cfg(p, "cornserve", rate if L == PIPELINES[p]["lo"] else round(rate / 3, 2), {"kind": "const", "length": L}))
            deg.append({"pipeline": p, "case": f"cornserve constant length {L}", "redeploys": s["flips"], "ok": s["flips"] <= 1})
    report["6.4_degenerate"] = {"ok": all(x.get("identical_finish_times", True) and x.get("ok", True) and x.get("flips", 0) == 0 for x in deg if "identical_finish_times" in x) and all(x.get("ok", True) for x in deg), "runs": deg}

    # 6.3d monotonicity and Oracle on one pipeline/hour (3 seeds)
    mono = []
    p = "HY_W21"
    settings, case, ladder = load_case(str(Path(a.inputs).resolve()), p, "hardware_matched", "interp")
    rates = [4, 6, 8, 10, 12]
    for pol in ("static_low", "static_peak", "pave", "oracle"):
        att = []
        for rate in rates:
            vals = [sim(cfg(p, pol, rate, vote(HOUR_MIX), seed=sd))[0]["attainment"] for sd in range(3)]
            att.append({m: float(np.mean([v[m] for v in vals])) for m in vals[0]})
        mono.append({"policy": pol, "rates": rates, "attainment": att})
    viol = []
    for row in mono:
        for m in row["attainment"][0]:
            seq = [x[m] for x in row["attainment"]]
            viol += [(row["policy"], m, i) for i in range(1, len(seq)) if seq[i] > seq[i - 1] + 0.02]
        for x in row["attainment"]:
            ms = sorted(x, key=float)
            viol += [(row["policy"], "m-order", ms[i]) for i in range(1, len(ms)) if x[ms[i]] + 1e-12 < x[ms[i - 1]]]
    orc = next(r for r in mono if r["policy"] == "oracle")
    beat = [(r["policy"], rates[i], m) for r in mono if r["policy"] != "oracle" for i in range(len(rates)) for m in r["attainment"][i]
            if r["attainment"][i][m] > orc["attainment"][i][m] + 0.02]
    report["6.3d_monotone_oracle"] = {"ok": not viol and not beat, "violations": viol, "beats_oracle_by_2pct": beat, "runs": mono}

    for k, v in report.items():
        (out / f"{k}.json").write_text(json.dumps(v, indent=1, default=str))
    lines = ["# Step 1C self-checks", ""] + [f"- {k}: {'PASS' if v['ok'] else 'FAIL'}" for k, v in report.items()]
    (out / "selfcheck_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
