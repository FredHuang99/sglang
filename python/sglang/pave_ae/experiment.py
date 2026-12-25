"""Experiment set-up shared by the simulator and the live engine.

Everything here mirrors ``pave_sim.osdi.run.simulate`` so that a live run and a simulated run of the same
configuration start from the same allocation, controller, routing policy and request list.
"""
from __future__ import annotations

import csv
import gzip
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import os

from . import ASSETS_DIR, INPUTS_DIR, REQUESTS_DIR  # noqa: F401  (also puts _vendor on sys.path)

from pave_sim.osdi import controllers as C  # noqa: E402
from pave_sim.osdi.engine import OsdiSimulator, OsdiSpec  # noqa: E402
from pave_sim.osdi.model import ILPMenu, pe_time  # noqa: E402
from pave_sim.osdi.plans import exact_plan_lengths  # noqa: E402
from pave_sim.osdi.run import PIPELINES, POLICY_DEFAULTS, load_case, slo_base_s  # noqa: E402
from pave_sim.osdi.workload import RequestList  # noqa: E402

SLO_MULTIPLE = 5.0
POLICIES = ("static_low", "helix", "cornserve", "dynamollm", "splitwise", "pave")
DEFAULT_PIPELINES = ("HY_W21", "QW_W22")
ALL_PIPELINES = ("HY_W21", "QW_W22", "HY_W22", "QW_W21")
DEFAULT_SEED = 8


def inputs_dir() -> str:
    """Profile and plan inputs. PAVE_AE_INPUTS points to a re-profiled copy (same allocations, new timings)."""
    return str(Path(os.environ.get("PAVE_AE_INPUTS") or INPUTS_DIR).resolve())


@lru_cache(maxsize=None)
def settings_file() -> dict:
    return json.loads((Path(ASSETS_DIR) / "settings.json").read_text("utf-8"))


def case_of(pipeline: str):
    """(settings, case, ladder) exactly as the simulator builds them."""
    return load_case(inputs_dir(), pipeline, "hardware_matched", "interp")


def menu_of(pipeline: str) -> ILPMenu:
    return _menu(inputs_dir(), pipeline)


@lru_cache(maxsize=None)
def _menu(inputs: str, pipeline: str) -> ILPMenu:
    """Same as pave_sim.osdi.run.ilp_menu, reading the cached plans from menus/<pipeline>.json.gz."""
    P = PIPELINES[pipeline]
    root = Path(inputs)
    snap = json.loads((root / P["ilp"] / "profiles.json").read_text("utf-8"))
    step = 32 if P["line"] == "hunyuan7b" else 16
    grid = sorted(set(range(step, P["hi"] + 1, step)) | set(exact_plan_lengths(pipeline)))
    menu = ILPMenu(snap, P["pe_model"], P["generator"], "cluster1", P["inp"], P["lo"], P["hi"], P["kv"], grid)
    menus = root / "menus" if (root / "menus").exists() else Path(INPUTS_DIR) / "menus"
    with gzip.open(menus / f"{pipeline}.json.gz", "rt", encoding="utf-8") as fh:
        menu.plans = {int(k): v for k, v in json.load(fh).items()}
    return menu


def best_params(pipeline: str, policy: str) -> dict:
    """Parameter set used for each runtime baseline (its best goodput on the real-machine trace in simulation)."""
    raw = settings_file()["best_params"].get(f"{pipeline}|{policy}", "")
    out = {}
    for kv in filter(None, raw.split(",")):
        k, v = kv.split("=")
        out[k] = float(v) if "." in v or k not in ("plan_length",) else int(v)
    if "plan_length" in out:
        out["plan_length"] = int(out["plan_length"])
    return out


@dataclass
class Policy:
    name: str
    routing: str
    migrate: bool
    initial_instances: list
    controller: object
    weight_fn: object
    spec_kwargs: dict


def build_policy(pipeline: str, policy: str, params: dict | None = None) -> Policy:
    """Mirror of the policy section of pave_sim.osdi.run.simulate."""
    P = PIPELINES[pipeline]
    pol = dict(POLICY_DEFAULTS[policy])
    params = dict(best_params(pipeline, policy) if params is None else params)
    settings, case, ladder = case_of(pipeline)
    if pol["level"] == "K":
        initial = ladder.levels[ladder.K]["instances"]
    elif pol["level"] is None:
        initial = menu_of(pipeline).plan(params["plan_length"])["instances"]
    else:
        initial = ladder.levels[pol["level"]]["instances"]
    weight_fn = None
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
        ctrl = C.Cornserve(menu_of(pipeline), **{k: v for k, v in params.items() if k in C.Cornserve.DEFAULTS})
    elif name == "static":
        ctrl = C.Static()
    else:
        cls = {"pave": C.Pave, "dynamollm": C.DynamoLLM, "splitwise": C.Splitwise}[name]
        ctrl = cls(**{k: v for k, v in params.items() if k in getattr(cls, "DEFAULTS", {})})
    spec_kwargs = dict(window_s=params.get("window_s", 60.0), margin=params.get("margin", 0.15), migrate=pol["migrate"],
                       source_selection=pol["selection"], source_selection_seed=params.get("selection_seed", 0),
                       startup_scale=pol.get("startup_scale", 1.0) * params.get("startup_scale", 1.0),
                       startup_mode=pol.get("startup_mode", "all_optimized"), allow_pe_conversion=(name == "cornserve"))
    return Policy(name, pol["routing"], pol["migrate"], initial, ctrl, weight_fn, spec_kwargs)


@dataclass
class RequestFile:
    path: Path
    pipeline: str
    rate_frac: float
    rate_req_min: float
    seed: int
    plan: RequestList
    measure_start_s: float
    measure_end_s: float
    last_scored_arrival_s: float


def request_path(pipeline: str, rate_frac: float, seed: int = DEFAULT_SEED) -> Path:
    root = Path(os.environ.get("PAVE_AE_REQUESTS") or REQUESTS_DIR)
    return root / f"seed{seed}" / f"{pipeline}_rate{rate_frac:g}xC0_seed{seed}.csv"


def load_requests(pipeline: str, rate_frac: float, seed: int = DEFAULT_SEED, path: Path | None = None) -> RequestFile:
    path = Path(path) if path else request_path(pipeline, rate_frac, seed)
    index = {(r["pipeline"], float(r["rate_frac"])): r for r in csv.DictReader(open(path.parent / "index.csv", encoding="utf-8"))}
    meta_row = index[(pipeline, float(rate_frac))]
    shape = settings_file()["trace"]
    rows, scored = [], []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            kind = "Long" if r["phase"] == "long" else "Short"
            rows.append((int(r["request_id"]), int(r["arrival_ns"]), int(r["input_tokens"]), int(r["pe_rewrite_tokens"]), kind))
            if r["scored"] == "1":
                scored.append(int(r["arrival_ns"]) / 1e9)
    ms = float(shape["warmup_s"])
    me = ms + float(shape["short_s"]) + float(shape["long_s"])
    meta = {"measure_start_s": ms, "measure_end_s": me, "source_file": path.name, "seed": seed}
    plan = RequestList(tuple(rows), float(meta_row["rate_req_min"]), me, meta)
    return RequestFile(path, pipeline, float(rate_frac), float(meta_row["rate_req_min"]), seed, plan, ms, me, max(scored))


def make_spec(pipeline: str, pol: Policy, rate_req_min: float, seed: int) -> OsdiSpec:
    P = PIPELINES[pipeline]
    return OsdiSpec(P["generator"], "cluster1", float(rate_req_min), pol.name, pol.routing, seed=seed, **pol.spec_kwargs)


def slo_of(pipeline: str) -> dict:
    settings, case, ladder = case_of(pipeline)
    return slo_base_s(case, PIPELINES[pipeline])


def stop_time_s(req: RequestFile) -> float:
    """Real-machine stop rule: the last scored arrival plus one SLO (5 x idle latency)."""
    return req.last_scored_arrival_s + SLO_MULTIPLE * slo_of(req.pipeline)["L0_s"]


def simulate_reference(pipeline: str, policy: str, rate_frac: float, seed: int = DEFAULT_SEED, journal=None):
    """Run the unchanged simulator on the same request file (reference for the live engine)."""
    from pave_sim.osdi.run import NullJournal
    settings, case, ladder = case_of(pipeline)
    req = load_requests(pipeline, rate_frac, seed)
    pol = build_policy(pipeline, policy)
    spec = make_spec(pipeline, pol, req.rate_req_min, seed)
    sim = OsdiSimulator(settings, spec, case, req.plan, journal or NullJournal(), run_id=f"sim-{pipeline}-{policy}-{rate_frac:g}-s{seed}",
                        controller=pol.controller, initial_instances=pol.initial_instances, ladder=ladder,
                        weight_fn=pol.weight_fn, max_events=20_000_000)
    return sim, sim.run(), req


def isclose(a, b, tol=1e-9):
    return (a is None and b is None) or (a is not None and b is not None and math.isclose(a, b, rel_tol=tol, abs_tol=tol))
