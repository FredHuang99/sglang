"""One OSDI'27 simulation run: config dict -> raw outputs + summary.json.

usage (as module): python -m pave_sim.osdi.run --inputs <inputs dir> --config '<json>' --out <runs dir> [--no-events]
The run directory is <out>/<run_id>; run_id = <pipeline>-<policy>-<sha256(canonical config)[:16]>.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import Settings
from ..inputs import Case
from ..records import Journal, write_json, write_jsonl
from ..timing import ticks
from . import controllers as C
from .engine import OsdiSimulator, OsdiSpec
from .model import ILPMenu, InterpProfiles, Ladder, capacity, pe_time, signature
from .workload import (TOP10_APPS, AzureTrace, equal_ticks, load_pe_lengths, map_lengths, mixed_requests, natural_requests,
                       natural_series, poisson_ticks, square_labels, vote_requests, vote_windows)

PIPELINES = {
    "HY_W21": dict(line="hunyuan7b", generator="wan2.1-t2v-1.3b", ilp="hunyuan_ilp", inp=128, lo=512, hi=2048, kv=4096, pe_model="pe7b", median=485, pe_hw="a100_80g"),
    "HY_W22": dict(line="hunyuan7b", generator="wan2.2-ti2v-5b", ilp="hunyuan_ilp", inp=128, lo=512, hi=2048, kv=4096, pe_model="pe7b", median=485, pe_hw="a100_80g"),
    "QW_W21": dict(line="qwen14b", generator="wan2.1-t2v-1.3b", ilp="qwen_ilp16", inp=16, lo=128, hi=768, kv=1024, pe_model="qwen2.5-14b", median=100, pe_hw="a100_40g"),
    "QW_W22": dict(line="qwen14b", generator="wan2.2-ti2v-5b", ilp="qwen_ilp16", inp=16, lo=128, hi=768, kv=1024, pe_model="qwen2.5-14b", median=100, pe_hw="a100_40g"),
}
SLO_MULTIPLES = (2.0, 2.5, 3.0, 5.0, 10.0)
SLO_MULTIPLES_FIG = (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0)   # figure B3 sweep (post-processing only)
LOG_TIERS = ("light", "standard", "full", "timeline")
POLICY_DEFAULTS = {
    "static_low": dict(controller="static", level=0, routing="shortest_queue", migrate=False, selection="fixed"),
    "static_peak": dict(controller="static", level="K", routing="shortest_queue", migrate=False, selection="fixed"),
    "helix": dict(controller="static", level=None, routing="iwrr", migrate=False, selection="fixed"),
    "cornserve": dict(controller="cornserve", level=0, routing="round_robin", migrate=False, selection="fixed"),
    "dynamollm": dict(controller="dynamollm", level=0, routing="shortest_queue", migrate=False, selection="fixed"),
    "splitwise": dict(controller="splitwise", level=0, routing="shortest_queue", migrate=False, selection="fixed"),
    "pave": dict(controller="pave", level=0, routing="estimated_completion", migrate=True, selection="min_disruption"),
    "pave_v0": dict(controller="pave_v0", level=0, routing="estimated_completion", migrate=True, selection="min_disruption"),
    "oracle": dict(controller="oracle", level="oracle", routing="estimated_completion", migrate=True, selection="min_disruption", startup_scale=0.0),
}


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


ID_EXCLUDE = ("code", "log", "experiment")   # log tier and experiment label do not change what is simulated


def run_id_of(cfg: dict) -> str:
    key = {k: v for k, v in cfg.items() if k not in ID_EXCLUDE}
    return f"{cfg['pipeline']}-{cfg['policy']}-{hashlib.sha256(canonical(key).encode()).hexdigest()[:16]}"


def code_commit() -> str:
    env = os.environ.get("PAVE_CODE_COMMIT")
    if env:
        return env
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


@lru_cache(maxsize=None)
def azure(inputs: str) -> AzureTrace:
    root = Path(inputs)
    return AzureTrace(root / "azure" / "AzureLMMInferenceTrace_multimodal.csv", cache=root / "azure" / "azure_cache.npz")


@lru_cache(maxsize=None)
def pe_lengths(inputs: str, line: str):
    return load_pe_lengths(line, Path(inputs) / "pe_lengths" / line)


@lru_cache(maxsize=None)
def mapped(inputs: str, line: str, mapping: str, cap: int):
    return map_lengths(azure(inputs), pe_lengths(inputs, line), mapping, cap)


@lru_cache(maxsize=None)
def load_case(inputs: str, pipeline: str, startup: str, lookup: str):
    P = PIPELINES[pipeline]
    settings = Settings(ilp_dir=str(Path(inputs) / P["ilp"]), input_tokens=P["inp"], short_output_tokens=P["lo"],
                        long_output_tokens=P["hi"], scenarios=("cluster1",), monitor_period_s=10.0)
    case = Case.load(settings, P["generator"], "cluster1")
    case = replace(case, profiles=InterpProfiles(case.profiles, lookup=lookup, startup=startup))
    ladder = Ladder.build(case, case.profiles, P["inp"])
    return settings, case, ladder


@lru_cache(maxsize=None)
def ilp_menu(inputs: str, pipeline: str):
    P = PIPELINES[pipeline]
    snap = json.loads((Path(inputs) / P["ilp"] / "profiles.json").read_text("utf-8"))
    step = 32 if P["line"] == "hunyuan7b" else 16
    from .plans import exact_plan_lengths
    grid = sorted(set(range(step, P["hi"] + 1, step)) | set(exact_plan_lengths(pipeline)))
    menu = ILPMenu(snap, P["pe_model"], P["generator"], "cluster1", P["inp"], P["lo"], P["hi"], P["kv"], grid)
    cache = Path(inputs) / "menus" / f"{pipeline}.json"
    if cache.exists():
        menu.plans = {int(k): v for k, v in json.loads(cache.read_text("utf-8")).items()}
    return menu


def slo_base_s(case, P) -> dict:
    """No-queue latency of a median-length request whose DiT runs on an A100 of the start configuration."""
    prof = case.profiles
    src = case.source["instances"]
    pe_raw = {"hardware": P["pe_hw"], "bundle_size": 1}
    dit_raw = next(r for r in src if r["hardware"] == P["pe_hw"] and "DiT" in r["stages"])
    vae_raw = dit_raw if "VAE" in dit_raw["stages"] else min((r for r in src if "VAE" in r["stages"]), key=lambda r: prof.latency(r, "VAE", P["inp"], P["lo"]))
    parts = {"PE": pe_time(prof, pe_raw, P["inp"], P["median"]), "TE": case.source["cpu_te"]["latency_s"],
             "DiT": prof.latency(dit_raw, "DiT", P["inp"], P["lo"]), "VAE": prof.latency(vae_raw, "VAE", P["inp"], P["lo"])}
    return {"L0_s": sum(parts.values()), "parts_s": parts, "representative_length": P["median"],
            "dit_hardware": dit_raw["hardware"], "vae_hardware": vae_raw["hardware"]}


def segment(tr: dict) -> tuple[int, float, float]:
    """(start_ms of the simulated segment, warm-up seconds, measured seconds). Measured part starts at start_idx10*600 s
    (or hour*3600 s); the warm-up precedes it."""
    warm = float(tr.get("warmup_s", 0.0))
    measured = 3600.0 * int(tr.get("hours", 1))
    if tr.get("kind") == "shift":
        measured = float(tr["short_s"]) + float(tr["long_s"])
    if "start_idx10" in tr:
        start = int(tr["start_idx10"]) * 600_000
    else:
        start = int(tr.get("hour", 0)) * 3_600_000
    return start - int(round(warm * 1000)), warm, measured


def shift_labels(duration_s: float, long_from_s: float, window_s: float = 10.0) -> list[dict]:
    """Probe trace: short phase until long_from_s (warm-up included), long phase after it. Rows like vote_windows."""
    w = ticks(window_s, positive=True)
    n = int(round(duration_s / window_s))
    rows = []
    for i in range(n):
        lab = "Long" if i * window_s >= long_from_s - 1e-9 else "Short"
        rows.append({"start_tick": i * w, "end_tick": (i + 1) * w, "short": 0, "long": 0, "source": lab, "resolved": lab})
    return rows


def build_requests(inputs: str, cfg: dict, P: dict):
    tr, arr = cfg["trace"], cfg["arrival"]
    rate = cfg["rate"]
    start_ms, warm, measured = segment(tr)
    if start_ms < 0 and tr["kind"] not in ("square", "const", "shift"):
        raise ValueError("Segment starts before the Azure trace (hour 0 has no warm-up data)")
    dur = warm + measured
    times = poisson_ticks(rate, arr["seed"], dur) if arr["kind"] == "poisson" else equal_ticks(rate, dur)
    az = azure(inputs)
    window = {"measure_start_s": warm, "measure_end_s": warm + measured, "segment_start_ms": start_ms}
    long_len = int(tr.get("long_len", P["hi"]))
    if tr["kind"] == "vote":
        legacy = "start_idx10" not in tr and not warm
        rows = vote_windows(az, tr["hour"], tr["window_s"], dur) if legacy else vote_windows(az, None, tr["window_s"], dur, start_ms=start_ms)
        meta = {"vote_windows": rows, **window}
        return vote_requests(rows, times, P["inp"], P["lo"], long_len, rate, dur, meta)
    if tr["kind"] == "shift":
        rows = shift_labels(dur, warm + float(tr["short_s"]), window_s=10.0)
        meta = {"shift": {"short_s": tr["short_s"], "long_s": tr["long_s"]}, **window}
        return vote_requests(rows, times, P["inp"], P["lo"], long_len, rate, dur, meta)
    if tr["kind"] == "square":
        rows = square_labels(dur, float(tr["period_s"]), float(tr["long_share"]), window_s=10.0)
        meta = {"square": {"period_s": tr["period_s"], "long_share": tr["long_share"]}, **window}
        return vote_requests(rows, times, P["inp"], P["lo"], long_len, rate, dur, meta)
    if tr["kind"] == "mixed":
        return mixed_requests(az, start_ms, times, P["inp"], P["lo"], long_len, rate, dur, arr.get("seed", 0),
                              float(tr.get("window_s", 60.0)), window)
    if tr["kind"] == "const":
        from .workload import RequestList
        L = int(tr["length"])
        rows = tuple((i, t, P["inp"], L, "Long" if L >= (P["lo"] + P["hi"]) / 2 else "Short") for i, t in enumerate(times))
        return RequestList(rows, float(rate), dur, {"const_length": L, **window})
    if tr["kind"] in ("natural", "percentile"):
        pe = pe_lengths(inputs, P["line"])
        cap = int(tr.get("cap", pe.max())) if tr["kind"] == "percentile" or "start_idx10" in tr or warm else P["hi"]
        mapping = "quantile" if tr["kind"] == "percentile" else tr["mapping"]
        lens = mapped(inputs, P["line"], mapping, cap)
        apps = None if tr["kind"] == "percentile" else TOP10_APPS
        legacy = tr["kind"] == "natural" and "start_idx10" not in tr and not warm
        series, stats = (natural_series(az, tr["hour"], lens, duration_s=dur) if legacy
                         else natural_series(az, None, lens, apps=apps, duration_s=dur, start_ms=start_ms))
        return natural_requests(series, times, P["inp"], int(round((P["lo"] + P["hi"]) / 2)), rate, dur, {tr["kind"]: stats, **window})
    raise ValueError(tr["kind"])


def oracle_levels(plan, ladder) -> list[int]:
    out = []
    for m in range(int(round(plan.duration_s / 60))):
        L = [o for _, t, _, o, _ in plan.rows if m * 60e9 <= t < (m + 1) * 60e9]
        out.append(ladder.best(sum(L) / len(L)) if L else (out[-1] if out else 0))
    return out


class NullJournal:
    def emit(self, event, **fields):
        pass

    def close(self):
        pass


def simulate(inputs: str, cfg: dict, out_root: Path | None, events: bool = True, return_result: bool = False):
    t_start = time.perf_counter()
    inputs = str(Path(inputs).resolve())
    P = PIPELINES[cfg["pipeline"]]
    pol = {**POLICY_DEFAULTS[cfg["policy"]], **cfg.get("overrides", {})}
    settings, case, ladder = load_case(inputs, cfg["pipeline"], cfg.get("startup", "hardware_matched"), cfg.get("pe_lookup", "interp"))
    plan = build_requests(inputs, cfg, P)
    params = dict(cfg.get("params", {}))
    weight_fn = None
    oracle_mode = params.get("oracle_mode", "queue")
    if pol["level"] == "K":
        initial = ladder.levels[ladder.K]["instances"]
    elif pol["level"] == "oracle":
        if oracle_mode == "arrival":
            minute_best = oracle_levels(plan, ladder)
            initial = ladder.levels[minute_best[0]]["instances"]
        else:
            initial = ladder.levels[0]["instances"]
    elif pol["level"] is None:
        L_plan = params["plan_length"]
        initial = ilp_menu(inputs, cfg["pipeline"]).plan(L_plan)["instances"]
    else:
        initial = ladder.levels[pol["level"]]["instances"]
    if pol["routing"] == "iwrr":
        L_plan = params.get("plan_length", P["median"])
        prof = case.profiles

        def weight_fn(lane):
            if lane.stage == "PE":
                return 1 / pe_time(prof, lane.raw, P["inp"], L_plan)
            if lane.stage == "TE":
                return 1 / lane.raw["stages"]["TE"]["latency_s"]
            return 1 / prof.latency(lane.raw, lane.stage, P["inp"], P["lo"])
    name = pol["controller"]
    if name == "cornserve":
        ctrl = C.Cornserve(ilp_menu(inputs, cfg["pipeline"]), **{k: v for k, v in params.items() if k in C.Cornserve.DEFAULTS})
    elif name == "oracle":
        ctrl = C.Oracle(minute_best) if oracle_mode == "arrival" else C.OracleQueue()
    elif name == "static":
        ctrl = C.Static()
    else:
        cls = {"pave": C.Pave, "pave_v0": C.PaveV0, "dynamollm": C.DynamoLLM, "splitwise": C.Splitwise}[name]
        ctrl = cls(**{k: v for k, v in params.items() if k in getattr(cls, "DEFAULTS", {})})
        if pol.get("indep_plan"):
            ctrl.indep_menu = ilp_menu(inputs, cfg["pipeline"])
    spec = OsdiSpec(P["generator"], "cluster1", float(cfg["rate"]), name, pol["routing"], seed=cfg["arrival"].get("seed", 0),
                    window_s=params.get("window_s", 60.0), margin=params.get("margin", 0.15), migrate=pol["migrate"],
                    source_selection=pol["selection"], source_selection_seed=params.get("selection_seed", 0),
                    startup_scale=pol.get("startup_scale", 1.0) * params.get("startup_scale", 1.0),
                    startup_mode=pol.get("startup_mode", "all_optimized"),
                    allow_pe_conversion=(name == "cornserve") or bool(pol.get("indep_plan")))
    cfg = {**cfg, "code": code_commit()}
    run_id = run_id_of(cfg)
    run_dir = (out_root / run_id) if out_root else None
    if run_dir:
        run_dir.mkdir(parents=True, exist_ok=True)
    tier = cfg.get("log", "full")
    if tier not in LOG_TIERS:
        raise ValueError(f"unknown log tier {tier}")
    events = events and LOG_TIERS.index(tier) >= LOG_TIERS.index("timeline") if "log" in cfg else events
    journal = Journal(run_dir / "events.jsonl.gz", run_id) if (run_dir and events) else NullJournal()
    sim = OsdiSimulator(settings, spec, case, plan, journal, run_id=run_id, controller=ctrl, initial_instances=initial,
                        ladder=ladder, weight_fn=weight_fn, max_events=20_000_000)
    result = sim.run()
    journal.close()
    wall = time.perf_counter() - t_start
    slo = slo_base_s(case, P)
    summary, req_rows = summarize(result, plan, slo, ladder)
    ids = [q["id"] for q in result["requests"]]
    summary["invariants"] = {"gpus": len(sim.gpu_set), "requests_planned": len(plan.rows) if hasattr(plan, "rows") else None, "requests_simulated": len(ids),
                             "unique_ids": len(set(ids)) == len(ids), "all_completed": all(q["finished_s"] is not None for q in result["requests"]),
                             "state_check": "every_event", "endpoint_check": "every_flip",
                             "expected_measured_arrivals": float(cfg["rate"]) * (summary["measure_end_s"] - summary["measure_start_s"]) / 60.0}
    summary.update(run_id=run_id, wall_s=wall, config=cfg, spec=asdict(spec), controller_params=ctrl.params,
                   initial_signature=signature(initial), python=sys.version.split()[0], numpy=np.__version__)
    if run_dir:
        write_json(run_dir / "run.json", {"run_id": run_id, "config": cfg, "spec": asdict(spec), "controller": name,
                                          "controller_params": ctrl.params, "policy_defaults": pol, "slo_base": slo,
                                          "initial_instances": initial, "ladder_levels": [signature(l["instances"]) for l in ladder.levels],
                                          "trace_meta": plan.meta, "semantics": result["simulation_semantics"]})
        level = LOG_TIERS.index(tier)
        if level >= LOG_TIERS.index("standard"):
            write_jsonl(run_dir / "requests.jsonl.gz", req_rows)
        if level >= LOG_TIERS.index("full"):
            write_jsonl(run_dir / "attempts.jsonl.gz", result["attempts"])
            write_jsonl(run_dir / "instances.jsonl.gz", result["instances"])
        write_json(run_dir / "flips.json", result["flips"])
        write_json(run_dir / "summary.json", summary)
    if return_result:
        return summary, result
    return summary


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def summarize(result: dict, plan, slo: dict, ladder) -> tuple[dict, list[dict]]:
    """Metrics over the measured window [measure_start_s, measure_end_s) of arrivals (the whole run when there is no
    warm-up). Warm-up arrivals are served but not scored. Flips are counted inside the measured window and in total."""
    reqs = result["requests"]
    ms = float(plan.meta.get("measure_start_s", 0.0))
    me = float(plan.meta.get("measure_end_s", plan.duration_s))
    by_req = {}
    for a in result["attempts"]:
        r = by_req.setdefault(a["request_id"], {})
        st = a["stage"]
        e = r.setdefault(st, {"enter_s": a["enter_s"], "start_s": a["start_s"], "end_s": None, "attempts": 0, "instances": []})
        e["attempts"] += 1
        if e["start_s"] is None and a["start_s"] is not None:
            e["start_s"] = a["start_s"]
        if a.get("exit_reason") == "completed":
            e["end_s"] = a["exit_s"]
        e["instances"].append(a["placement_id"])
    rows, lat, measured = [], [], []
    for q in reqs:
        L = q["finished_s"] - q["arrival_s"]
        inside = ms <= q["arrival_s"] < me
        st = by_req.get(q["id"], {})
        rows.append({"id": q["id"], "arrival_s": q["arrival_s"], "pe_length": q["output_tokens"], "kind": q["kind"],
                     "finish_s": q["finished_s"], "latency_s": L, "measured": inside, "stages": st})
        if inside:
            lat.append(L)
            measured.append(q)
    lat = np.array(lat)
    fin_all = np.array([q["finished_s"] for q in reqs])
    L0 = slo["L0_s"]
    flips = result["flips"]
    D = me - ms
    log = result.get("level_log", [])
    shares = {}
    for (t0, lv), nxt in zip(log, log[1:] + [(float("inf"), None)]):
        a, b = max(min(t0, me), ms), max(min(nxt[0], me), ms)
        if b > a:
            shares[str(lv)] = shares.get(str(lv), 0.0) + (b - a) / D
    waits = {}
    mrows = [r for r in rows if r["measured"]]
    for s_ in ("PE", "TE", "DiT", "VAE"):
        w = [r["stages"][s_]["start_s"] - r["stages"][s_]["enter_s"] for r in mrows if s_ in r["stages"] and r["stages"][s_]["start_s"] is not None]
        waits[s_] = {"mean_s": float(np.mean(w)) if w else None, "p99_s": pct(w, 99)}
    trans = []
    for f in flips:
        ls = [g["launch_started_s"] for g in f["groups"] if g["launch_started_s"] is not None]
        rd = [g["ready_s"] for g in f["groups"] if g["ready_s"] is not None]
        trans.append({"flip_id": f["flip_id"], "direction": f["direction"], "from": f["from_level"], "to": f["to_level"],
                      "detected_s": f["detected_s"], "in_measured": ms <= f["detected_s"] < me,
                      "drain_s": (max(ls) - f["detected_s"]) if ls else None,
                      "startup_s": (max(rd) - max(ls)) if rd and ls else None, "total_s": (f["completed_s"] - f["detected_s"]) if f["completed_s"] else None,
                      "migrated_running": sum(len(v) for g in f["groups"] for v in g["migrated_running"].values()),
                      "migrated_waiting": sum(len(v) for g in f["groups"] for v in g["migrated_waiting"].values())})
    lens = np.array([q["output_tokens"] for q in measured]) if measured else np.array([0])
    arr_s = np.array([q["arrival_s"] for q in measured])
    by_hour = {}
    if D > 3600.0:
        for k in range(int(round(D / 3600.0))):
            sel = (arr_s >= ms + 3600.0 * k) & (arr_s < ms + 3600.0 * (k + 1))
            by_hour[str(k)] = {"requests": int(sel.sum()), "attainment": {f"{m:g}": float((lat[sel] <= m * L0).mean()) if sel.any() else None for m in SLO_MULTIPLES}}
    fin_m = np.array([q["finished_s"] for q in measured])
    in_m = [f for f in flips if ms <= f["detected_s"] < me]
    summary = {
        "requests": len(measured), "requests_total": len(reqs), "completed": int(np.isfinite(fin_m).sum()) if len(fin_m) else 0,
        "measure_start_s": ms, "measure_end_s": me,
        "throughput_window_req_min": float(((fin_all >= ms) & (fin_all < me)).sum() / (D / 60.0)),
        "drain_end_s": float(fin_all.max()) if len(fin_all) else None,
        "latency_mean_s": float(lat.mean()) if len(lat) else None, "latency_p50_s": pct(lat, 50), "latency_p90_s": pct(lat, 90),
        "latency_p99_s": pct(lat, 99),
        "slo_base_s": L0,
        "attainment": {f"{m:g}": float((lat <= m * L0).mean()) if len(lat) else None for m in SLO_MULTIPLES},
        "attainment_fig": {f"{m:g}": float((lat <= m * L0).mean()) if len(lat) else None for m in SLO_MULTIPLES_FIG},
        "slo_hits": {f"{m:g}": int((lat <= m * L0).sum()) for m in SLO_MULTIPLES_FIG},
        "duration_s": D,
        "flips": len(in_m), "flips_total": len(flips),
        "flips_add_pe": sum(f["direction"] == "add_pe" for f in in_m), "flips_remove_pe": sum(f["direction"] == "remove_pe" for f in in_m),
        "flips_redeploy": sum(f["direction"] == "redeploy" for f in in_m),
        "level_time_share": shares, "final_level": result.get("final_level"),
        "pe_length_mean": float(lens.mean()), "long_fraction": float(np.mean([q["kind"] == "Long" for q in measured])) if measured else None,
        "stage_wait": waits, "transitions": trans, "attainment_by_hour": by_hour,
    }
    return summary, rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--config", required=True, help="JSON string or @file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-events", action="store_true")
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config[1:]).read_text() if a.config.startswith("@") else a.config)
    s = simulate(a.inputs, cfg, Path(a.out), events=not a.no_events)
    print(json.dumps({k: s[k] for k in ("run_id", "throughput_window_req_min", "latency_p50_s", "latency_p99_s", "flips", "attainment", "wall_s")}))


if __name__ == "__main__":
    main()
