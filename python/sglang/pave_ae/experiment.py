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


class CaseMenu(ILPMenu):
    """ILPMenu for a check cluster resolved by resolve.py: the plans are solved on that cluster's nodes and with only
    the templates the real backend runs there (`resolve menu` writes them all into menus/<pipeline>.json.gz)."""

    def __init__(self, *args, nodes=(), templates=(), **kw):
        super().__init__(*args, **kw)
        from pave_ilp.templates import Node
        self.nodes = tuple(Node(**n) for n in nodes)
        self.allowed = set(templates)

    def compile(self, length: int):
        from pave_ilp.templates import compile_templates
        legal, rejected = compile_templates(self.catalog, self.generator, self.scenario, self.input_tokens, length, self.kv,
                                            self.nodes)
        kept = {hw: tuple(t for t in ts if t.name in self.allowed) for hw, ts in legal.items()}
        rejected = rejected + [{"hardware": hw, "template": t.name, "width": t.width, "reason": "not_run_by_real_backend"}
                               for hw, ts in legal.items() for t in ts if t.name not in self.allowed]
        return kept, rejected

    def _solve(self, L: int) -> dict:
        from pave_ilp.deployment import fill_fragments, make_deployment
        from pave_ilp.solver import solve_counts
        t, rej = self.compile(L)
        p, s = solve_counts(self.nodes, t, self.tl)
        d = make_deployment(self.catalog, self.generator, self.scenario, self.input_tokens, L, self.kv, p, s, rej,
                            self.nodes)
        return fill_fragments(d, t, self.catalog), t

    def plan(self, length: float) -> dict:
        L = self.nearest(length)
        if L not in self.plans:
            # The MILP's rounding check can reject a solution that HiGHS accepts within its own tolerance (seen at one
            # length of the 7 + 4 case): then this length takes the plan of the nearest grid length that solves.
            order = sorted(self.grid, key=lambda g: (abs(g - L), g))
            errors = []
            for g in order[:9]:
                try:
                    plan, t = self._solve(g)
                except (ValueError, RuntimeError) as exc:
                    errors.append(f"{g}: {exc!r}")
                    continue
                if g != L:
                    plan = dict(plan, menu_note=f"planned at {g} tokens; {'; '.join(errors)}")
                self.plans[L], self.templates[L] = plan, t
                break
            else:
                raise RuntimeError(f"no plan near {L} tokens: {errors}")
        return self.plans[L]

    def matched(self, current: dict, length: float) -> dict:
        from pave_ilp.flips import match_target
        L = self.nearest(length)
        opt = self.plan(L)
        if L not in self.templates:
            self.templates[L] = self.compile(L)[0]
        return match_target(current, opt, self.templates[L], self.catalog, self.tl)


@lru_cache(maxsize=None)
def _menu(inputs: str, pipeline: str) -> ILPMenu:
    """Same as pave_sim.osdi.run.ilp_menu, reading the cached plans from menus/<pipeline>.json.gz. Inputs resolved for
    a check cluster (resolve.py) need `resolve menu` first: their plans must be solved on that cluster."""
    P = PIPELINES[pipeline]
    root = Path(inputs)
    snap = json.loads((root / P["ilp"] / "profiles.json").read_text("utf-8"))
    step = 32 if P["line"] == "hunyuan7b" else 16
    grid = sorted(set(range(step, P["hi"] + 1, step)) | set(exact_plan_lengths(pipeline)))
    args = (snap, P["pe_model"], P["generator"], "cluster1", P["inp"], P["lo"], P["hi"], P["kv"], grid)
    resolved = root / f"resolved_{pipeline}.json"
    meta = json.loads(resolved.read_text("utf-8")) if resolved.exists() else None
    if meta is not None:
        if not meta.get("menu_templates"):
            raise RuntimeError(f"{root} was resolved for a check cluster: run `python -m sglang.pave_ae.resolve menu "
                               f"--inputs {root} --pipeline {pipeline}` before Helix- or Cornserve-style")
        menu = CaseMenu(*args, nodes=meta["nodes"], templates=meta["menu_templates"])
    else:
        menu = ILPMenu(*args)
    menus = root / "menus" if (root / "menus").exists() else Path(INPUTS_DIR) / "menus"
    gz = menus / f"{pipeline}.json.gz"
    if meta is None or gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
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
