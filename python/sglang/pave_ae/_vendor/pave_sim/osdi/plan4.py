"""Plan v4 (Fable r2, revision 3): policy variants, arrival-rate grids and the run matrices of every experiment.

usage: python -m pave_sim.osdi.plan4 <experiment> --inputs <inputs> --out <jobs.jsonl> [--main-idx N] [--trial]
experiments: e0b e0 e1 e3 e4 e5 e6 e7, the follow-up diagnostics e5d e0c e3r, and e10 (six continuous hours). --trial writes the ~1% trial subset (every 100th job, stratified by policy)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .plans import E4_LONG, E5_SHARES, FAMILY, MAIN_LONG, helix_plan_length

PIPES = ("HY_W21", "HY_W22", "QW_W21", "QW_W22")
G16 = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.4, 1.6)
GF = tuple(sorted(set((0.2, 0.3, 0.4, 1.3, 1.4, 1.6) + tuple(round(0.5 + 0.025 * i, 3) for i in range(29)))))
SEEDS5 = (0, 1, 2, 3, 4)
SEEDS10 = tuple(range(10))   # E1 after K12 fired on E0b (PAVE seed std > 4% of the mean on HY_W22 and QW_W22 at m=5, 99%)
WARMUP_S = 1800
SHORTLIST = (358, 198, 342, 32, 594, 875, 127, 785)      # plan 3.6, default first
NATURAL_IDX = 168                                      # 10-16 16:00 UTC
DEFAULT_PARAMS = {"cornserve": {"alpha": 0.05}, "dynamollm": {"period_s": 300.0}, "splitwise": {"theta_s": 30.0}}
SWEEP_PARAMS = {"cornserve": ("alpha", (0.02, 0.05, 0.10)), "dynamollm": ("period_s", (120.0, 300.0, 600.0)),
                "splitwise": ("theta_s", (15.0, 30.0, 60.0))}
# variant name -> (base policy, policy overrides, controller params); CSV keeps policy and variant apart
VARIANTS = {
    "noswitch_peak": ("pave", {"controller": "static", "level": "K"}, {}),
    "noswitch_low": ("pave", {"controller": "static", "level": 0}, {}),
    "jsq_routing": ("pave", {"routing": "shortest_queue"}, {}),
    "oracle_jsq_routing": ("oracle", {"routing": "shortest_queue"}, {}),
    "eager_remove": ("pave", {}, {"lazy": False}),
    "pave_v0": ("pave_v0", {}, {}),
    "no_demand": ("pave", {}, {"demand": False}),
    "N8": ("pave", {}, {"N": 8}),
    "N24": ("pave", {}, {"N": 24}),
    "h2": ("pave", {}, {"h": 2.0}),
    "h8": ("pave", {}, {"h": 8.0}),
    "fast_up": ("pave", {}, {"fast_up": True}),
    "indep_plan": ("pave", {"indep_plan": True}, {}),
    "random_source": ("pave", {"selection": "random_feasible"}, {}),
    "no_migration": ("pave", {"migrate": False}, {}),
    "no_migration_random": ("pave", {"migrate": False, "selection": "random_feasible"}, {}),
    "startup_nonopt": ("pave", {"startup_mode": "none_optimized"}, {}),
}
ABLATIONS = tuple(VARIANTS)                            # E6: 17 variants
MAIN7 = ("static_low", "helix", "cornserve", "dynamollm", "splitwise", "pave", "oracle")


def c0(inputs: str) -> dict:
    from .run import PIPELINES, load_case
    out = {}
    for p in PIPES:
        _, _, lad = load_case(str(Path(inputs).resolve()), p, "hardware_matched", "interp")
        out[p] = round(60 * lad.caps(PIPELINES[p]["lo"])[0], 4)
    return out


def main_trace(idx: int, pipeline: str, **kw) -> dict:
    tr = {"kind": "vote", "start_idx10": int(idx), "warmup_s": WARMUP_S, "window_s": 600, "long_len": MAIN_LONG[FAMILY[pipeline]]}
    tr.update(kw)
    return tr


def job(exp, pipeline, name, trace, frac, C0, seed, log, params=None):
    """name is a base policy (MAIN7 / pave_v0) or a variant key; params extend the controller parameters."""
    if name in VARIANTS:
        policy, ov, pr = VARIANTS[name]
        variant = name
    else:
        policy, ov, pr, variant = name, {}, {}, ""
    pr = {**DEFAULT_PARAMS.get(policy, {}), **pr, **(params or {})}
    if policy == "helix":
        pr["plan_length"] = helix_plan_length(pipeline, trace)
    cfg = {"experiment": exp, "pipeline": pipeline, "policy": policy, "rate": round(frac * C0[pipeline], 4), "rate_frac": frac,
           "trace": trace, "arrival": {"kind": "poisson", "seed": int(seed)}, "log": log}
    if variant:
        cfg["variant"] = variant
    if ov:
        cfg["overrides"] = ov
    if pr:
        cfg["params"] = pr
    return cfg


def e0b(C0, **_):
    return [job("e0b", p, n, main_trace(i, p), f, C0, s, "light")
            for i in SHORTLIST for p in PIPES for n in MAIN7 + ("noswitch_peak",) for f in GF for s in SEEDS5]


def e0(C0, **_):
    names = MAIN7 + ("jsq_routing", "noswitch_peak", "noswitch_low")
    return [job("e0", p, n, main_trace(6 * h, p), f, C0, 0, "light") for h in range(1, 168) for p in PIPES for n in names for f in G16]


def e1(C0, main_idx, **_):
    # seed 0 at 0.6 / 0.8 / 0.9 x C0 of the 7 lines also keeps the event timeline (plan E1: 84 timeline runs)
    out = [job("e1", p, n, main_trace(main_idx, p), f, C0, s, "timeline" if (s == 0 and f in (0.6, 0.8, 0.9)) else "full")
           for p in PIPES for n in MAIN7 for f in GF for s in SEEDS10]
    for pol, (key, vals) in SWEEP_PARAMS.items():
        for v in vals:
            if v == DEFAULT_PARAMS[pol][key]:
                continue
            out += [job("e1", p, pol, main_trace(main_idx, p), f, C0, s, "full", {key: v}) for p in PIPES for f in GF for s in SEEDS10]
    return out


def e3_other_traces(p, main_idx):
    """E3 traces other than the vote-window sweep: mixed, natural (quantile, proportional), equal-percentile"""
    L = MAIN_LONG[FAMILY[p]]
    out = [{"kind": "mixed", "start_idx10": main_idx, "warmup_s": WARMUP_S, "window_s": 60, "long_len": L}]
    out += [{"kind": "natural", "mapping": mp, "start_idx10": NATURAL_IDX, "warmup_s": WARMUP_S} for mp in ("quantile", "proportional")]
    out.append({"kind": "percentile", "start_idx10": main_idx, "warmup_s": WARMUP_S})
    return out


def e3(C0, main_idx, **_):
    names = ("static_low", "helix", "dynamollm", "pave", "noswitch_peak", "oracle")
    out = []
    for p in PIPES:
        variants = [main_trace(main_idx, p, window_s=w) for w in (10, 30, 60, 120, 300)] + e3_other_traces(p, main_idx)
        out += [job("e3", p, n, tr, f, C0, s, "standard") for tr in variants for n in names for f in G16 for s in SEEDS5]
    return out


def e4(C0, main_idx, **_):
    names = ("static_low", "helix", "pave", "noswitch_peak", "oracle")
    return [job("e4", p, n, main_trace(main_idx, p, long_len=L), f, C0, s, "standard")
            for p in PIPES for L in E4_LONG[FAMILY[p]] for n in names for f in G16 for s in SEEDS5]


E5_PIPES = ("HY_W21", "QW_W21")
E5_PERIODS = (60, 120, 300, 600, 1200, 1800)


def square_trace(p, per, sh):
    return {"kind": "square", "period_s": per, "long_share": sh, "warmup_s": WARMUP_S, "start_idx10": 3, "long_len": MAIN_LONG[FAMILY[p]]}


def e5(C0, **_):
    names = ("static_low", "helix", "dynamollm", "splitwise", "pave_v0", "pave", "noswitch_peak", "oracle")
    return [job("e5", p, n, square_trace(p, per, sh), f, C0, s, "standard")
            for p in E5_PIPES for per in E5_PERIODS for sh in E5_SHARES for n in names for f in G16 for s in SEEDS5]


def e6(C0, main_idx, **_):
    return [job("e6", p, n, main_trace(main_idx, p), f, C0, s, "full") for p in PIPES for n in ABLATIONS for f in G16 for s in SEEDS5]


def e7(C0, main_idx, **_):
    out = []
    for p in ("HY_W21", "QW_W21"):
        for sc in (0.0, 0.5, 2.0, 4.0, 8.0):
            out += [job("e7", p, n, main_trace(main_idx, p), f, C0, s, "standard", {"startup_scale": sc})
                    for n in ("pave", "dynamollm", "cornserve") for f in G16 for s in SEEDS5]
    return out


# ---------------------------------------------------------------- follow-up diagnostics (after E5's stop condition, user decision 12-03)
# E0's 10 worst PAVE cells against Oracle at m = 5, 99% (figB5_shortfall_cells.csv, seed 0), one per distinct run: hours 13 and 23 of
# QW_W22 repeat hours 1 and 89 exactly (same labels from warm-up on, same goodput) and are left out.
E0C_CELLS = (("QW_W21", 52), ("QW_W21", 75), ("QW_W21", 140), ("QW_W22", 1), ("QW_W21", 143),
             ("QW_W22", 73), ("QW_W22", 26), ("QW_W22", 89), ("QW_W21", 5), ("QW_W22", 24))


E5D_VARIANTS = ("fast_up", "eager_remove", "indep_plan")
E0C_NAMES = ("pave", "oracle", "fast_up")


def e5d(C0, **_):
    """E5 square waves with one part of PAVE changed: faster add-PE evidence, immediate remove, re-deploy to the ILP optimum
    at every decision (E6 found indep_plan +1% on HY_W21 with one flip; here flips are frequent)"""
    return [job("e5d", p, n, square_trace(p, per, sh), f, C0, s, "standard")
            for p in E5_PIPES for per in E5_PERIODS for sh in E5_SHARES for n in E5D_VARIANTS for f in G16 for s in SEEDS5]


def e0c(C0, **_):
    """E0's worst PAVE-vs-Oracle cells with 5 seeds (E0 ran seed 0 only; seed 0 repeats E0 exactly), plus pave|fast_up"""
    return [job("e0c", p, n, main_trace(6 * h, p), f, C0, s, "standard") for p, h in E0C_CELLS for n in E0C_NAMES for f in G16 for s in SEEDS5]


def e3r(C0, main_idx, **_):
    """PAVE pinned at level 0 (= static's deployment with PAVE's routing) on E3's non-vote traces: where PAVE's gain over static comes from"""
    return [job("e3r", p, "noswitch_low", tr, f, C0, s, "standard") for p in PIPES for tr in e3_other_traces(p, main_idx) for f in G16 for s in SEEDS5]


# ---------------------------------------------------------------- E10 (user decision 12-03 evening): one continuous six-hour run
# The six whole UTC hours around the main window (10-17 20:00 to 10-18 02:00, measured windows 336..371, warm-up 333..335):
# typical 90 min -> long 80 -> typical 80 -> long 110, three phase changes in both directions. State carries across hours.
E10_START = 336
E10_HOURS = 6
E10_FULL_LOG_FRAC = 0.8                                # attempts / instances logs for the timeline figure at this rate only


def e10(C0, **_):
    """six continuous hours: the deployable lines (adaptive baselines with all three parameter sets) and PAVE pinned at the top
    level (= the fixed deployment tuned on this workload in hindsight)"""
    out = []
    for p in PIPES:
        tr = main_trace(E10_START, p, hours=E10_HOURS)
        log = lambda f: "full" if abs(f - E10_FULL_LOG_FRAC) < 1e-9 else "standard"
        out += [job("e10", p, n, tr, f, C0, s, log(f)) for n in ("static_low", "helix", "pave", "noswitch_peak") for f in G16 for s in SEEDS5]
        for pol, (key, vals) in SWEEP_PARAMS.items():
            for v in vals:
                prm = None if v == DEFAULT_PARAMS[pol][key] else {key: v}
                out += [job("e10", p, pol, tr, f, C0, s, log(f), prm) for f in G16 for s in SEEDS5]
    return out


EXPERIMENTS = {"e0b": e0b, "e0": e0, "e1": e1, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "e5d": e5d, "e0c": e0c, "e3r": e3r,
               "e10": e10}


def trial(jobs, every=100):
    """~1% subset spread over policies, pipelines and the rate grid (deterministic)."""
    by = {}
    for j in jobs:
        by.setdefault((j["pipeline"], j["policy"], j.get("variant", "")), []).append(j)
    out = []
    for key, js in sorted(by.items()):
        js = sorted(js, key=lambda j: (j["rate_frac"], j["arrival"]["seed"], json.dumps(j["trace"], sort_keys=True)))
        n = max(1, round(len(js) / every))
        step = max(1, len(js) // n)
        out += js[::step][:n]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--main-idx", type=int, default=SHORTLIST[0])
    ap.add_argument("--trial", action="store_true")
    a = ap.parse_args(argv)
    C0 = c0(a.inputs)
    jobs = EXPERIMENTS[a.experiment](C0, main_idx=a.main_idx)
    if a.trial:
        jobs = trial(jobs)
    from .run import run_id_of
    ids = [run_id_of(j) for j in jobs]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate run ids in the matrix")
    Path(a.out).write_text("".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs))
    print(json.dumps({"experiment": a.experiment, "jobs": len(jobs), "C0": C0, "main_idx": a.main_idx, "trial": a.trial}))


if __name__ == "__main__":
    main()
