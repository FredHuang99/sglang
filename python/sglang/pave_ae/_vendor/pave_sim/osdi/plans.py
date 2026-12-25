"""Helix-style planning lengths (plan v4, Fable r2 section 4.1 / E3 / E4 / E5).

Helix-style plans once for the whole week: plan length = typical + s * (long - typical), where s is the week-level share
of long under the same trace construction. Numbers below were computed from the Azure trace (sha256 eeaba4ba...) with
`python -m pave_sim.osdi.plans --check <inputs>`; the main-trace values 1098 / 455 are the user-confirmed ones (s = 0.441).
"""
from __future__ import annotations

FAMILY = {"HY_W21": "HY", "HY_W22": "HY", "QW_W21": "QW", "QW_W22": "QW"}
TYPICAL = {"HY": 512, "QW": 128}
MAIN_LONG = {"HY": 1840, "QW": 870}
MAIN_HELIX = {"HY": 1098, "QW": 455}                      # user-confirmed (plan 1.1 item 6)
VOTE_SHARE = {10: 0.4957, 30: 0.4791, 60: 0.4667, 120: 0.4510, 300: 0.4449, 600: 0.441}   # week share of long windows
REQ_LONG_SHARE = 0.5019                                    # week share of requests with G >= 98 (mixed trace)
PERCENTILE_MEAN = {"HY": 542, "QW": 150}                   # week mean of equal-percentile lengths (= txt mean)
NATURAL_MEAN = {("HY", "quantile"): 550, ("HY", "proportional"): 757, ("QW", "quantile"): 147, ("QW", "proportional"): 176}
E4_LONG = {"HY": (662, 1024, 1126, 1280, 1536, 1656, 2048), "QW": (230, 282, 343, 384, 512, 640, 768)}
E5_SHARES = (0.1, 0.25, 0.5)


def helix_plan_length(pipeline: str, trace: dict) -> int:
    f = FAMILY[pipeline]
    lo = TYPICAL[f]
    long_len = int(trace.get("long_len", MAIN_LONG[f]))
    kind = trace["kind"]
    if kind == "vote":
        W = int(trace.get("window_s", 600))
        if W == 600 and long_len == MAIN_LONG[f]:
            return MAIN_HELIX[f]
        return int(round(lo + VOTE_SHARE[W] * (long_len - lo)))
    if kind == "mixed":
        return int(round(lo + REQ_LONG_SHARE * (long_len - lo)))
    if kind == "percentile":
        return PERCENTILE_MEAN[f]
    if kind == "natural":
        return NATURAL_MEAN[(f, trace["mapping"])]
    if kind == "square":
        return int(round(lo + float(trace["long_share"]) * (long_len - lo)))
    if kind == "shift":   # Helix-style plans for the whole trace, so the replayed shape does not change its plan
        return MAIN_HELIX[f] if long_len == MAIN_LONG[f] else int(round(lo + VOTE_SHARE[600] * (long_len - lo)))
    raise ValueError(kind)


def exact_plan_lengths(pipeline: str) -> list[int]:
    f = FAMILY[pipeline]
    lo, L = TYPICAL[f], MAIN_LONG[f]
    out = {MAIN_HELIX[f], PERCENTILE_MEAN[f], NATURAL_MEAN[(f, "quantile")], NATURAL_MEAN[(f, "proportional")],
           int(round(lo + REQ_LONG_SHARE * (L - lo)))}
    out |= {int(round(lo + s * (L - lo))) for W, s in VOTE_SHARE.items() if W != 600}
    out |= {int(round(lo + 0.441 * (x - lo))) for x in E4_LONG[f]}
    out |= {int(round(lo + s * (L - lo))) for s in E5_SHARES}
    return sorted(out)


def main(argv=None):
    import argparse
    import numpy as np
    from .run import azure, mapped, pe_lengths, PIPELINES
    from .workload import TOP10_APPS, app_keys, vote_windows
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True, help="inputs dir")
    a = ap.parse_args(argv)
    az = azure(a.check)
    for W in VOTE_SHARE:
        rows = vote_windows(az, 0, float(W), 168 * 3600.0)
        print("vote", W, round(float(np.mean([r["resolved"] == "Long" for r in rows])), 4))
    print("request long share", round(float(np.mean(az.generated >= az.median)), 4))
    keep = np.isin(az.app, app_keys(TOP10_APPS))
    for line, f in (("hunyuan7b", "HY"), ("qwen14b", "QW")):
        pe = pe_lengths(a.check, line)
        print(f, "percentile mean", round(float(mapped(a.check, line, "quantile", int(pe.max())).mean()), 1))
        for mp in ("quantile", "proportional"):
            print(f, "natural", mp, round(float(mapped(a.check, line, mp, int(pe.max()))[keep].mean()), 1))
    for p in PIPELINES:
        print(p, exact_plan_lengths(p))


if __name__ == "__main__":
    main()
