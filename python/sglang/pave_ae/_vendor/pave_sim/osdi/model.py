"""Capacity model, PE profile interpolation, the configuration ladder and ILP menus at any PE length.

PE time at an unprofiled output length: TTFT and TPOT are linearly interpolated between the two profiled
output keys of the chosen input row (clamped at the ends), and duration = TTFT + (R-1)*TPOT. At a profiled
key this is exactly the archived lookup. All capacities are req/s unless the name says req/min.
"""
from __future__ import annotations

import copy
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from pave_ilp.profiles import ProfileCatalog, digest

from ..inputs import Case, Recipe
from ..profiles import PEMatch, SimulationProfiles


class InterpProfiles(SimulationProfiles):
    """SimulationProfiles with output-length interpolation of TTFT/TPOT (lookup='interp'), or the archived
    nearest-key rule (lookup='nearest')."""

    def __init__(self, base: SimulationProfiles, lookup: str = "interp", startup: str = "hardware_matched"):
        super().__init__(base.catalog, base.generator, base.kv_tokens)
        if lookup not in ("interp", "nearest") or startup not in ("hardware_matched", "archived"):
            raise ValueError((lookup, startup))
        self.lookup, self.startup_source = lookup, startup

    def startup(self, raw: dict, optimized: bool) -> float:
        """archived: the old simulator values (Hunyuan PE uses the April A800 *_old_s numbers on every GPU).
        hardware_matched: every module uses <model>_<hw>_nvlink_init_time_{optimized,non_optimized}_ms of the GPU it
        runs on, all from the September profiling batch (Hunyuan PE on A100-80G TP1: 27.7 s instead of 20.0 s)."""
        if self.startup_source == "archived" or tuple(raw["stages"]) != ("PE",) or self.catalog.pe_model != "pe7b":
            return super().startup(raw, optimized)
        field = f"pe7b_{raw['hardware']}_nvlink_init_time_{'optimized' if optimized else 'non_optimized'}_ms"
        return self.catalog.number(field, raw["bundle_size"]) / 1000

    def pe(self, hardware: str, width: int, actual_input: int, remaining: int) -> PEMatch:
        if self.lookup == "nearest":
            return super().pe(hardware, width, actual_input, remaining)
        if actual_input <= 0 or remaining <= 0:
            raise ValueError("PE lookup requires positive input and remaining output")
        if actual_input + remaining > self.kv_tokens:
            raise ValueError("PE request exceeds the fixed KV pool")
        self._validate_pe_grid(hardware, width)
        prefix = self.pe_prefix(hardware)
        table = self.catalog.values[f"{prefix}_ttft_ms"]
        inp = min(map(int, table), key=lambda x: (abs(x - actual_input), x))
        outs = sorted(map(int, table[str(inp)]))
        num = lambda kind, out: self.catalog.number(f"{prefix}_{kind}_ms", inp, out, width) / 1000
        if remaining <= outs[0] or len(outs) == 1:
            lo = hi = outs[0] if remaining <= outs[0] else outs[-1]
        elif remaining >= outs[-1]:
            lo = hi = outs[-1]
        else:
            hi = next(o for o in outs if o >= remaining)
            lo = max(o for o in outs if o <= remaining)
        if lo == hi:
            ttft, tpot, matched = num("ttft", lo), num("tpot", lo), lo
        else:
            w = (remaining - lo) / (hi - lo)
            ttft = num("ttft", lo) + w * (num("ttft", hi) - num("ttft", lo))
            tpot = num("tpot", lo) + w * (num("tpot", hi) - num("tpot", lo))
            matched = remaining
        return PEMatch(hardware, width, actual_input, remaining, inp, matched, ttft, tpot)


def pe_time(profiles: SimulationProfiles, raw: dict, input_tokens: int, length: float) -> float:
    L = max(1, int(round(length)))
    return profiles.pe(raw["hardware"], raw["bundle_size"], input_tokens, L).duration_s


def stage_caps(profiles: SimulationProfiles, instances: list[dict], cpu_te: dict, input_tokens: int, length: float) -> dict:
    caps = {"PE": 0.0, "TE": cpu_te["instances"] / cpu_te["latency_s"], "DiT": 0.0, "VAE": 0.0}
    for raw in instances:
        for stage in raw["stages"]:
            if stage == "PE":
                caps["PE"] += 1 / pe_time(profiles, raw, input_tokens, length)
            else:
                caps[stage] += 1 / profiles.latency(raw, stage, input_tokens, 512)
    return caps


def capacity(profiles, instances, cpu_te, input_tokens, length) -> float:
    return min(stage_caps(profiles, instances, cpu_te, input_tokens, length).values())


def signature(instances: list[dict]) -> str:
    c = Counter((i["hardware"], i["template"]) for i in instances)
    return ";".join(f"{h}:{t}x{n}" for (h, t), n in sorted(c.items()))


@dataclass
class Ladder:
    """Level k = start configuration with k donor generator instances converted to PE (restricted recipe)."""
    case: Case
    profiles: SimulationProfiles
    input_tokens: int
    recipe: Recipe
    levels: list[dict]           # each: {"instances": [...], "cpu_te": {...}}
    _cache: dict
    conversions: list = None     # conversions[k] = [(donor raw, [replacement ids])] that make level k

    @classmethod
    def build(cls, case: Case, profiles: SimulationProfiles, input_tokens: int) -> Ladder:
        if len(case.recipes) != 1:
            raise ValueError("Ladder expects exactly one restricted recipe")
        recipe = case.recipes[0]
        donors = sorted((i for i in case.source["instances"] if i["hardware"] == recipe.hardware
                         and i["template"] == recipe.source_template and i["bundle_size"] == recipe.width), key=lambda r: r["id"])
        levels, conversions = [], []
        for k in range(recipe.quantity + 1):
            converted = {d["id"] for d in donors[:k]}
            inst = [copy.deepcopy(i) for i in case.source["instances"] if i["id"] not in converted]
            conv = []
            for d in donors[:k]:
                reps = recipe.replacements(d)
                inst += reps
                conv.append((copy.deepcopy(d), [r["id"] for r in reps]))
            levels.append({"instances": inst, "cpu_te": copy.deepcopy(case.source["cpu_te"])})
            conversions.append(conv)
        top = Counter((i["hardware"], i["template"]) for i in levels[-1]["instances"])
        if top != Counter((i["hardware"], i["template"]) for i in case.target["instances"]):
            raise ValueError("Top ladder level does not match the restricted target")
        return cls(case, profiles, input_tokens, recipe, levels, {}, conversions)

    @property
    def K(self) -> int:
        return len(self.levels) - 1

    def caps(self, length: float) -> list[float]:
        """Pipeline capacity of every level at mean PE length `length` (req/s)."""
        key = int(round(length))
        if key not in self._cache:
            self._cache[key] = [capacity(self.profiles, lv["instances"], lv["cpu_te"], self.input_tokens, key) for lv in self.levels]
        return self._cache[key]

    def best(self, length: float) -> int:
        c = self.caps(length)
        top = max(c)
        return min(k for k, v in enumerate(c) if v >= top * (1 - 1e-12))

    def level_of(self, instances: list[dict]) -> int | None:
        sig = signature(instances)
        for k, lv in enumerate(self.levels):
            if signature(lv["instances"]) == sig:
                return k
        return None


# ---------------------------------------------------------------- ILP at any PE length (Helix-style, Cornserve-style)

LINES = {
    "pe7b": dict(prefix="pe7b", testbed="original", mem="profiled"),
    "qwen2.5-14b": dict(prefix="qwen25_14b", testbed="a10040-h100", mem="assume-feasible"),
}


def snapshot_with_lengths(snapshot: dict, pe_model: str, input_tokens: int, lo: int, hi: int, lengths) -> dict:
    """Add interpolated PE TTFT/TPOT rows at extra output lengths (same rule as InterpProfiles; clamped coefficients)."""
    s = copy.deepcopy(snapshot)
    v = s["values"]
    prefix = LINES[pe_model]["prefix"]
    for hw in ("a100_40g", "a100_80g", "a800", "h100"):
        for kind in ("ttft", "tpot"):
            k = f"{prefix}_{hw}_nvlink_{kind}_ms"
            if k not in v:
                continue
            row = v[k][str(input_tokens)]
            a, b = row[str(lo)], row[str(hi)]
            for L in lengths:
                if str(L) in row:
                    continue
                w = min(1.0, max(0.0, (L - lo) / (hi - lo)))
                row[str(L)] = {tp: a[tp] + w * (b[tp] - a[tp]) for tp in a}
    s["values_sha256"] = digest(v)
    return s


class ILPMenu:
    """Independent-optimum deployments from pave_ilp at arbitrary PE length (cached), plus minimal-change matching."""

    def __init__(self, snapshot: dict, pe_model: str, generator: str, scenario: str, input_tokens: int, lo: int, hi: int,
                 kv: int, grid, time_limit_s: float = 120.0):
        from pave_ilp.templates import cluster
        self.line = LINES[pe_model]
        self.grid = sorted(set(int(x) for x in grid) | {lo, hi})
        snap = snapshot_with_lengths(snapshot, pe_model, input_tokens, lo, hi, self.grid)
        self.catalog = ProfileCatalog(snap, pe_model, self.line["mem"])
        self.generator, self.scenario, self.input_tokens, self.kv, self.tl = generator, scenario, input_tokens, kv, time_limit_s
        self.nodes = cluster(scenario, self.line["testbed"])
        self.plans: dict[int, dict] = {}
        self.templates: dict[int, list] = {}

    def nearest(self, length: float) -> int:
        return min(self.grid, key=lambda g: (abs(g - length), g))

    def plan(self, length: float) -> dict:
        from pave_ilp.deployment import fill_fragments, make_deployment
        from pave_ilp.solver import solve_counts
        from pave_ilp.templates import compile_templates
        L = self.nearest(length)
        if L not in self.plans:
            t, rej = compile_templates(self.catalog, self.generator, self.scenario, self.input_tokens, L, self.kv, self.nodes)
            p, s = solve_counts(self.nodes, t, self.tl)
            d = make_deployment(self.catalog, self.generator, self.scenario, self.input_tokens, L, self.kv, p, s, rej, self.nodes)
            self.plans[L] = fill_fragments(d, t, self.catalog)
            self.templates[L] = t
        return self.plans[L]

    def matched(self, current: dict, length: float) -> dict:
        """The independent optimum at `length`, physically re-placed to keep as many current instances as possible."""
        from pave_ilp.flips import match_target
        from pave_ilp.templates import compile_templates
        L = self.nearest(length)
        opt = self.plan(L)
        if L not in self.templates:
            self.templates[L] = compile_templates(self.catalog, self.generator, self.scenario, self.input_tokens, L, self.kv, self.nodes)[0]
        return match_target(current, opt, self.templates[L], self.catalog, self.tl)

    def dump(self, path: Path) -> None:
        path.write_text(json.dumps({str(k): v for k, v in sorted(self.plans.items())}, indent=1), encoding="utf-8")
