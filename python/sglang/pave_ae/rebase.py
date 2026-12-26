"""Same allocations, new timings: re-evaluate the stored layouts of an inputs copy against its new profiles.

profile_tool writes measured numbers into <inputs>/<ilp>/profiles.json. Every stored layout still carries the old
numbers and the old profile fingerprint, and the simulator refuses it ("Deployment/profile fingerprint mismatch").
This re-evaluates, without re-solving anything:
  deployments/*.json        the allocations the simulator starts from
  flips/*.json              the flip endpoints (restricted target and its added PE instances)
  menus/<pipeline>.json.gz  the cached plans the runtime baselines pick from
Which template runs on which GPUs does not change. Stage latencies and capacities, start-up times, the CPU TE
latency, throughputs and bottlenecks come from the new profiles, and every layout gets the new fingerprint. The flip
files' summary numbers that the simulator does not read (no_flip, full, benefit, gap_to_full_req_s) stay as solved.

CPU TE replicas: kept, unless the new TE latency cannot keep up with an allocation's GPU throughput (the simulator
checks this); then the case's source, target and plans all get the smallest count that does (CPU-only change,
reported in the returned notes). --cpu-te-min N asks for at least N replicas in every case.

  python -m sglang.pave_ae.rebase <inputs copy> [--pipelines HY_W21 HY_W22] [--cpu-te-min N]
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
from pathlib import Path

from . import VENDOR_DIR  # noqa: F401  (puts the vendored simulator on sys.path)
from pave_ilp.deployment import capacities, cpu_count, instance, refresh
from pave_ilp.profiles import ProfileCatalog
from pave_ilp.templates import Node, compile_templates
from pave_sim.osdi.run import PIPELINES


def _rebuild(items: list, dep: dict, catalog: ProfileCatalog) -> None:
    """Stages, startup and per-GPU memory of each instance, rebuilt from the catalog's templates exactly as
    validate_deployment rebuilds them (pave_ilp.deployment.evaluate keeps the old startup metadata)."""
    nodes = tuple(Node(**n) for n in dep["nodes"])
    compiled, _ = compile_templates(catalog, dep["generator"], dep["scenario"], dep["input_tokens"], dep["output_tokens"],
                                    dep["kv_cache_tokens"], nodes)
    lookup = {(hw, t.name): t for hw, ts in compiled.items() for t in ts}
    node_map = {n.name: n for n in nodes}
    for item in items:
        key = (item["hardware"], item["template"])
        if key not in lookup:
            raise ValueError(f"{item['id']}: template {key} is not legal with the new profiles")
        expected = instance(node_map[item["node"]], tuple(item["gpu_ids"]), lookup[key])
        for k in ("stages", "startup", "memory_per_gpu_gb"):
            item[k] = expected[k]


def _needed_cpu(dep: dict, catalog: ProfileCatalog) -> tuple[int, float]:
    """CPU TE replicas the layout needs with the new numbers, and its new GPU throughput (req/s)."""
    items = copy.deepcopy(dep["instances"])
    _rebuild(items, dep, catalog)
    gpu = min(capacities(items).values())
    return cpu_count(gpu, catalog.cpu(dep["generator"])["latency_s"]), gpu


def rebase_deployment(dep: dict, catalog: ProfileCatalog, cpu_instances: int | None = None) -> dict:
    """The same layout, re-evaluated against `catalog` and stamped with its fingerprint."""
    new = copy.deepcopy(dep)
    new.pop("evaluation_only", None)
    _rebuild(new["instances"], new, catalog)
    new = refresh(new, catalog, dep["cpu_te"]["instances"] if cpu_instances is None else cpu_instances)
    if "core_instances" in new:                       # the ILP's own instances before fragment filling
        _rebuild(new["core_instances"], new, catalog)
        caps = capacities(new["core_instances"])
        caps["TE"] = new["cpu_te"]["aggregate_capacity_req_s"]
        new["core_throughput_req_s"] = min(caps.values())
    new["profile_values_sha256"] = catalog.snapshot["values_sha256"]
    return new


def rebase_ilp_dir(root: Path, notes: list, cpu_min: int = 0) -> dict:
    """Deployments and flips of one <inputs>/<ilp> directory. Returns {case_id: cpu replicas} for the menus."""
    prof = root / "profiles.json"
    cats: dict = {}

    def cat(dep):
        key = (dep.get("pe_model", "pe7b"), dep.get("pe_memory_policy", "profiled"))
        if key not in cats:
            cats[key] = ProfileCatalog.load(prof, pe_model=key[0], pe_memory_policy=key[1])
        return cats[key]

    deps = {p: json.loads(p.read_text("utf-8")) for p in sorted((root / "deployments").glob("*.json"))}
    flips = {p: json.loads(p.read_text("utf-8")) for p in sorted((root / "flips").glob("*.json"))}
    case_of = lambda d: f"{d['generator']}|{d['scenario']}"
    # CPU replicas per case: kept unless some layout of the case needs more with the new TE latency
    cpu, need = {}, {}
    layouts = list(deps.values()) + [f["restricted"]["deployment"] for f in flips.values()]
    for d in layouts:
        c = case_of(d)
        need[id(d)] = _needed_cpu(d, cat(d))
        cpu[c] = max(cpu.get(c, 0), d["cpu_te"]["instances"], need[id(d)][0], cpu_min)
    for d in layouts:
        if cpu[case_of(d)] != d["cpu_te"]["instances"]:
            n, gpu = need[id(d)]
            notes.append(f"{root.name} {case_of(d)} ({d['output_tokens']} tokens): CPU TE replicas "
                         f"{d['cpu_te']['instances']} -> {cpu[case_of(d)]} (TE {cat(d).cpu(d['generator'])['latency_s']:.2f} s, "
                         f"GPU throughput {gpu:.3f} req/s; this layout alone needs {n})")
    new_deps = {}
    for p, d in deps.items():
        new_deps[p] = rebase_deployment(d, cat(d), cpu[case_of(d)])
        p.write_text(json.dumps(new_deps[p], indent=1), encoding="utf-8")
    for p, f in flips.items():
        r = f["restricted"]
        c = case_of(r["deployment"])
        src = [d for d in new_deps.values() if case_of(d) == c and d["output_tokens"] == f["source_output_tokens"]]
        if len(src) != 1:
            raise ValueError(f"{p.name}: expected one source deployment, found {len(src)}")
        f["source_layout_sha256"] = src[0]["layout_sha256"]
        new_target = rebase_deployment(r["deployment"], cat(r["deployment"]), cpu[c])
        by_id = {i["id"]: i for i in new_target["instances"]}
        for act in r["actions"]:                       # added PE instances must equal the target's instances
            act["add_instances"] = [copy.deepcopy(by_id[ch["id"]]) for ch in act["add_instances"]]
        r["deployment"] = new_target
        r["cpu_instances_before"] = r["cpu_instances_after"] = cpu[c]
        f["profile_values_sha256"] = cat(new_target).snapshot["values_sha256"]
        p.write_text(json.dumps(f, indent=1), encoding="utf-8")
    return cpu


def rebase_menu(inputs: Path, pipeline: str, cpu_instances: int | None, notes: list) -> None:
    from pave_sim.osdi.model import ILPMenu
    from pave_sim.osdi.plans import exact_plan_lengths
    P = PIPELINES[pipeline]
    path = inputs / "menus" / f"{pipeline}.json.gz"
    if not path.exists():
        return
    snap = json.loads((inputs / P["ilp"] / "profiles.json").read_text("utf-8"))
    step = 32 if P["line"] == "hunyuan7b" else 16
    grid = sorted(set(range(step, P["hi"] + 1, step)) | set(exact_plan_lengths(pipeline)))
    menu = ILPMenu(snap, P["pe_model"], P["generator"], "cluster1", P["inp"], P["lo"], P["hi"], P["kv"], grid)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        plans = json.load(fh)
    out = {}
    for k, v in plans.items():   # the case's CPU count, raised for a plan whose new GPU throughput needs more
        n = max(cpu_instances or 0, v["cpu_te"]["instances"], _needed_cpu(v, menu.catalog)[0])
        out[k] = rebase_deployment(v, menu.catalog, n)
        if n != (cpu_instances or v["cpu_te"]["instances"]):
            notes.append(f"menus/{pipeline} plan {k}: CPU TE replicas -> {n}")
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(out, fh)
    notes.append(f"menus/{pipeline}: {len(out)} plans re-evaluated")


def rebase_inputs(inputs: Path, pipelines=None, cpu_min: int = 0) -> list:
    """Rebase every ILP directory of the given pipelines (default: all four) and their menus, in place."""
    inputs = Path(inputs)
    pipelines = list(pipelines or PIPELINES)
    notes: list = []
    cpu_by_dir = {}
    for sub in sorted({PIPELINES[p]["ilp"] for p in pipelines}):
        cpu_by_dir[sub] = rebase_ilp_dir(inputs / sub, notes, cpu_min)
    for p in pipelines:
        P = PIPELINES[p]
        rebase_menu(inputs, p, cpu_by_dir[P["ilp"]].get(f"{P['generator']}|cluster1"), notes)
    return notes


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--pipelines", nargs="*", default=None)
    ap.add_argument("--cpu-te-min", type=int, default=0, help="at least this many CPU TE replicas in every case")
    a = ap.parse_args(argv)
    for n in rebase_inputs(Path(a.inputs), a.pipelines, a.cpu_te_min):
        print(n)


if __name__ == "__main__":
    main()
