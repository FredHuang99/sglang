"""Check 6.1: the new engine in old mode (equal arrivals, two bins, old rule W/alpha, old routing, archived startup
values, nearest-key PE lookup) must reproduce archived runs. Compares per-request finish times with the old engine
and summary metrics with the archived summary.json.

usage: python -m pave_sim.osdi.regression hunyuan <campaign-002 dir> <run_id> [<old-engine rerun dir with requests.jsonl.gz>]
       python -m pave_sim.osdi.regression qwen <campaign root copy> <E#> <job_id> <pave project dir>
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

from ..records import read_jsonl
from .controllers import PaveV0, Static
from .engine import OsdiSimulator, OsdiSpec
from .model import InterpProfiles, Ladder
from .run import NullJournal


def osdi_from_runspec(spec, case, settings):
    static = not spec.can_flip
    ospec = OsdiSpec(spec.generator, spec.scenario, spec.rate_per_min, "static" if static else "pave_v0", spec.scheduler,
                     seed=spec.seed, window_s=spec.window_s, margin=spec.margin, migrate=True,
                     source_selection=spec.source_selection if spec.source_selection != "random_feasible" else "random_feasible",
                     source_selection_seed=spec.source_selection_seed, source_backend=spec.source_backend,
                     startup_mode=spec.startup_mode)
    case2 = replace(case, profiles=InterpProfiles(case.profiles, lookup="nearest", startup="archived"))
    ladder = Ladder.build(case2, case2.profiles, settings.input_tokens)
    initial = case2.source["instances"] if spec.initial_deployment == "source" else case2.target["instances"]
    return ospec, case2, ladder, initial, (Static() if static else PaveV0())


def compare(result, old_summary, old_requests, measure_fn, measure_args, keys):
    new_summary = measure_fn(result, *measure_args)
    rows = []
    for k in keys:
        a, b = old_summary.get(k), new_summary.get(k)
        rows.append((k, a, b, a == b))
    per_req = None
    if old_requests is not None:
        old = {r["id"]: r.get("finished_s", r.get("finish_s")) for r in old_requests}
        new = {r["id"]: r["finished_s"] for r in result["requests"]}
        diff = [i for i in old if old[i] != new.get(i)]
        per_req = {"requests": len(old), "different_finish_times": len(diff), "first_diffs": diff[:5]}
    return rows, per_req, new_summary


def hunyuan(campaign: Path, run_id: str, old_run_dir: Path | None):
    from ..evaluation import campaign as Cmp
    from ..evaluation.analysis import measure
    from ..evaluation.config import EvaluationConfig
    manifest = Cmp.read(campaign / "manifest.json")
    config = EvaluationConfig(**manifest["configuration"])
    binding = next(b for b in manifest["bindings"].values() if b.get("run_id") == run_id)
    row = binding["bound"]
    settings = config.settings(campaign / "inputs/ilp")
    case = Cmp.Case.load(settings, row["generator"], row["scenario"])
    plan = Cmp.RequestPlan.load(Cmp.read(campaign / manifest["requests"][binding["request_key"]]["path"]), settings, row["rate_per_min"])
    spec = Cmp.compile_policy(row, config)
    ospec, case2, ladder, initial, ctrl = osdi_from_runspec(spec, case, settings)
    sim = OsdiSimulator(settings, ospec, case2, plan, NullJournal(), run_id=run_id, controller=ctrl, initial_instances=initial,
                        ladder=ladder, max_events=config.max_events)
    result = sim.run()
    from dataclasses import asdict
    result["spec"] = asdict(spec)
    for f in result["flips"]:
        f["direction"] = {"add_pe": "short_to_long", "remove_pe": "long_to_short"}[f["direction"]]
    old = json.load(open(campaign / "runs" / run_id / "attempt-001" / "summary.json", encoding="utf-8"))
    old_req = read_jsonl(old_run_dir / "requests.jsonl.gz") if old_run_dir and (old_run_dir / "requests.jsonl.gz").exists() else None
    keys = ("requests", "throughput_req_s", "p50_s", "p99_s", "flip_triggered", "flip_completed")
    rows, per_req, _ = compare(result, old, old_req, measure, (binding,), keys)
    return rows, per_req


def qwen(root: Path, E: str, job_id: str, project: Path):
    import importlib
    sys.path[:0] = [str(project / "src"), str(project)]
    import evaluation_tools.qwen14b_study as S
    from evaluation_tools.qwen14b_analysis import analyze_run
    mod = S if E == "1" else importlib.import_module(f"evaluation_tools.qwen14b_e{E}")
    m = S.read(root / "manifest.json")
    j = next(x for x in m["jobs"] if x["job_id"] == job_id)
    resolve = mod.resolve_static if E == "2" else mod.resolve
    spec, case, payload, context, run_id = resolve(root, m, j)
    cfg = mod.settings(root) if E in "789" else S.settings(root, j.get("scale", 16))
    plan = S.RequestPlan.load(payload, cfg, spec.rate_per_min)
    ospec, case2, ladder, initial, ctrl = osdi_from_runspec(spec, case, cfg)
    sim = OsdiSimulator(cfg, ospec, case2, plan, NullJournal(), run_id=run_id, controller=ctrl, initial_instances=initial,
                        ladder=ladder, max_events=m.get("max_events", 2000000))
    result = sim.run()
    from dataclasses import asdict
    result["spec"] = asdict(spec)
    for f in result["flips"]:
        f["direction"] = {"add_pe": "short_to_long", "remove_pe": "long_to_short"}[f["direction"]]
    arch = root / j["attempts"][-1]["path"].replace("\\", "/")
    old = json.load(open(arch / "summary.json", encoding="utf-8-sig"))
    import numpy as np
    arr = [r["arrival_s"] for r in result["requests"]]
    fin = [r["finished_s"] for r in result["requests"]]
    lat = np.array([f - a for f, a in zip(fin, arr)])
    new = {"throughput_req_min": len(fin) / (max(fin) - min(arr)) * 60, "p50_min": float(np.percentile(lat, 50)) / 60,
           "p99_min": float(np.percentile(lat, 99)) / 60, "flip_triggered": len(result["flips"])}
    keys = ("throughput_req_min", "p50_min", "p99_min", "flip_triggered")
    close = lambda a, b: a == b or (isinstance(a, float) and abs(a - b) <= 1e-9 * max(1.0, abs(a)))
    return [(k, old.get(k), new.get(k), close(old.get(k), new.get(k))) for k in keys], None


if __name__ == "__main__":
    kind = sys.argv[1]
    if kind == "hunyuan":
        rows, per_req = hunyuan(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]) if len(sys.argv) > 4 else None)
    else:
        rows, per_req = qwen(Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5]))
    ok = all(r[3] for r in rows) and (per_req is None or per_req["different_finish_times"] == 0)
    print(json.dumps({"ok": ok, "metrics": [{"key": k, "archived": a, "new": b, "equal": e} for k, a, b, e in rows], "per_request": per_req}, indent=1))
