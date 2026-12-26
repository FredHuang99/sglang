"""Allocations for a smaller check cluster (e.g. 8 + 4 GPUs) on a copy of the inputs.

The stored allocations are solved for two 8-GPU nodes. A check on fewer GPUs needs its own:
  solve   runs the same ILP as pave_ilp (scipy milp) for the short and the long rewrite length on the given nodes,
          restricted to the templates the real backend runs and with the inputs' (re-profiled) timings, builds the
          flip file (restricted endpoint and its actions) and writes them over the pipeline's case;
  apply   copies stored case files (assets/cases/<name>) instead, so every machine uses the identical solution (an
          ILP with ties may pick another, equally good layout under another scipy version).
Both check the result with the simulator's own loader and remove the pipeline's cached menu plans (solved for the
old layout), so Helix- and Cornserve-style refuse to run on it until `menu` solves them for the case.

  python -m sglang.pave_ae.resolve solve --inputs in5090 --pipeline HY_W21 --node a100_80g-01=a100_80g:8 \\
      --node h100-01=h100:4 --out in84 [--export assets/cases/rtx5090_8p4]
  python -m sglang.pave_ae.resolve apply --inputs in5090 --case rtx5090_8p4 --out in84
  python -m sglang.pave_ae.resolve menu --inputs in84 --pipeline HY_W21 --sp assets/profiles/rtx5090_sp_HY_W21.json
menu (after solve or apply, in place) adds the plans Helix- and Cornserve-style pick from, solved on the case's nodes,
with the n-GPU DiT+VAE templates whose timings the --sp file gives for this hardware.
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from . import ASSETS_DIR  # also puts the vendored simulator on sys.path
from pave_ilp.deployment import fill_fragments, make_deployment, validate_deployment
from pave_ilp.flips import build_flip_file, match_target, validate_flip
from pave_ilp.profiles import GENERATORS, ProfileCatalog
from pave_ilp.templates import Node, compile_templates
from pave_sim.osdi.run import PIPELINES, load_case

SUPPORTED = ("PE_TP1_Only", "PE_TP2_Only", "DiT_VAE_Comb_SP1_Only")   # what backends/real.py runs and profile_tool measures
CASES_DIR = Path(ASSETS_DIR) / "cases"


def parse_node(spec: str) -> Node:
    """name=hardware:gpus, e.g. h100-01=h100:4"""
    name, rest = spec.split("=", 1)
    hw, n = rest.split(":", 1)
    return Node(name, hw, gpu_count=int(n), hbm_per_gpu_gb=40 if hw == "a100_40g" else 80)


def case_names(pipeline: str) -> tuple[str, str]:
    P = PIPELINES[pipeline]
    return P["ilp"], f"{GENERATORS[P['generator']]}_cluster1"


def _copy_inputs(inputs: Path, out: Path) -> None:
    if out.exists():
        raise SystemExit(f"{out} exists; give a new folder")
    shutil.copytree(inputs, out)


def _install(out: Path, pipeline: str, files: dict, meta: dict) -> None:
    for rel, obj in files.items():
        (out / rel).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    menu = out / "menus" / f"{pipeline}.json.gz"
    if menu.exists():
        menu.unlink()
    (out / f"resolved_{pipeline}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    load_case(str(out), pipeline, "hardware_matched", "interp")      # the simulator's own checks


def solve(inputs: Path, pipeline: str, nodes: tuple, out: Path, templates=SUPPORTED, time_limit_s: float = 60.0):
    from pave_ilp.solver import solve_counts         # scipy (an SGLang dependency); only `solve` needs it
    sub, prefix = case_names(pipeline)
    _copy_inputs(inputs, out)
    root = out / sub
    old_flip = json.loads((root / "flips" / f"{prefix}.json").read_text("utf-8"))
    old = json.loads((root / "deployments" / f"{prefix}_{old_flip['source_output_tokens']}.json").read_text("utf-8"))
    cat = ProfileCatalog.load(root / "profiles.json", pe_model=old.get("pe_model", "pe7b"),
                              pe_memory_policy=old.get("pe_memory_policy", "profiled"))
    deps, kept = [], None
    for tokens in (old_flip["source_output_tokens"], old_flip["target_output_tokens"]):
        legal, rejected = compile_templates(cat, old["generator"], old["scenario"], old["input_tokens"], tokens,
                                            old["kv_cache_tokens"], nodes)
        kept = {hw: tuple(t for t in ts if t.name in templates) for hw, ts in legal.items()}
        rejected = rejected + [{"hardware": hw, "template": t.name, "width": t.width, "reason": "not_run_by_real_backend"}
                               for hw, ts in legal.items() for t in ts if t.name not in templates]
        placements, solver = solve_counts(nodes, kept, time_limit_s)
        dep = make_deployment(cat, old["generator"], old["scenario"], old["input_tokens"], tokens, old["kv_cache_tokens"],
                              placements, solver, rejected, nodes)
        dep = fill_fragments(dep, kept, cat)
        validate_deployment(dep, cat)
        deps.append(dep)
    source, target = deps
    target = match_target(source, target, kept, cat, time_limit_s)
    flip = build_flip_file(source, target, kept, cat, time_limit_s)
    validate_flip(source, target, flip, cat)
    files = {f"{sub}/deployments/{prefix}_{d['output_tokens']}.json": d for d in (source, target)}
    files[f"{sub}/flips/{prefix}.json"] = flip
    meta = {"pipeline": pipeline, "nodes": [asdict(n) for n in nodes], "templates": list(templates),
            "profile_values_sha256": cat.snapshot["values_sha256"], "files": sorted(files)}
    _install(out, pipeline, files, meta)
    return files, meta


def export(case_dir: Path, files: dict, meta: dict) -> None:
    for rel, obj in files.items():
        (case_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (case_dir / rel).write_text(json.dumps(obj, indent=1), encoding="utf-8")
    (case_dir / "case.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def apply(inputs: Path, case: str, out: Path):
    case_dir = Path(case) if Path(case).is_dir() else CASES_DIR / case
    meta = json.loads((case_dir / "case.json").read_text("utf-8"))
    sub, _ = case_names(meta["pipeline"])
    have = json.loads((Path(inputs) / sub / "profiles.json").read_text("utf-8"))["values_sha256"]
    if have != meta["profile_values_sha256"]:
        raise SystemExit(f"{case_dir.name} was solved for profiles {meta['profile_values_sha256'][:12]}, these inputs have "
                         f"{have[:12]}; solve again with `resolve solve`")
    _copy_inputs(Path(inputs), out)
    files = {rel: json.loads((case_dir / rel).read_text("utf-8")) for rel in meta["files"]}
    _install(out, meta["pipeline"], files, meta)
    return files, meta


SP_TEMPLATE = "DiT_VAE_Comb_SP{}_Only"     # n-GPU DiT+VAE workers (Cornserve-style's plans use them)


def patch_sp(inputs: Path, pipeline: str, sp: dict) -> list:
    """Write measured n-GPU DiT+VAE timings (sp file: hardware -> width -> dit_ms, vae_ms, startup_*_ms) into the
    inputs' profiles. Returns the widths measured on every hardware of the file."""
    from pave_ilp.profiles import digest
    from .profile_tool import GEN_PREFIX
    sub, _ = case_names(pipeline)
    path = inputs / sub / "profiles.json"
    snap = json.loads(path.read_text("utf-8"))
    v = snap["values"]
    pre = GEN_PREFIX[PIPELINES[pipeline]["generator"]]
    for hw, widths in sp["hardware"].items():
        for w, m in widths.items():
            v[f"{pre}_{hw}_nvlink_denoiser_duration_ms"][str(w)] = round(float(m["dit_ms"]), 3)
            v[f"{pre}_{hw}_nvlink_decoder_duration_ms"][str(w)] = round(float(m["vae_ms"]), 3)
            for mode in ("optimized", "non_optimized"):
                v[f"{pre}_{hw}_nvlink_init_time_{mode}_ms"][str(w)] = round(float(m[f"startup_{mode}_ms"]), 3)
    snap["values_sha256"] = digest(v)
    snap["source_name"] = snap.get("source_name", "") + f"; n-GPU DiT+VAE from {sp.get('source', 'sp file')}"
    path.write_text(json.dumps(snap, indent=1), encoding="utf-8")
    sets = [set(int(w) for w in widths) for widths in sp["hardware"].values()]
    return sorted(set.intersection(*sets)) if sets else []


def build_menu(inputs: Path, pipeline: str, sp_file: Path | None = None) -> dict:
    """Plans for Helix- and Cornserve-style on a resolved check cluster: every planning length of the pipeline's grid,
    solved on the case's nodes with the templates the real backend runs there (plus the n-GPU DiT+VAE widths measured
    on this hardware, from `sp_file`), written to menus/<pipeline>.json.gz."""
    import gzip
    from .rebase import rebase_inputs
    meta_path = inputs / f"resolved_{pipeline}.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    templates = list(meta["templates"])
    if sp_file is not None:
        widths = patch_sp(inputs, pipeline, json.loads(Path(sp_file).read_text("utf-8")))
        templates += [SP_TEMPLATE.format(w) for w in widths if w > 1 and SP_TEMPLATE.format(w) not in templates]
        for note in rebase_inputs(inputs, [pipeline]):           # the case's layouts get the new fingerprint
            print("rebase:", note)
        meta["sp_file"] = str(sp_file)
    sub, _ = case_names(pipeline)
    meta["menu_templates"] = templates
    meta["profile_values_sha256"] = json.loads((inputs / sub / "profiles.json").read_text("utf-8"))["values_sha256"]
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    from . import experiment
    experiment._menu.cache_clear()
    menu = experiment._menu(str(inputs.resolve()), pipeline)
    for length in menu.grid:
        menu.plan(length)
    (inputs / "menus").mkdir(exist_ok=True)
    with gzip.open(inputs / "menus" / f"{pipeline}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({str(k): v for k, v in sorted(menu.plans.items())}, fh)
    experiment._menu.cache_clear()
    load_case(str(inputs), pipeline, "hardware_matched", "interp")      # the simulator's own checks
    used = sorted({i["template"] for p in menu.plans.values() for i in p["instances"]})
    return {"plans": len(menu.plans), "templates": templates, "templates_used": used}


def describe(files: dict) -> str:
    lines = []
    for rel, obj in sorted(files.items()):
        if "/deployments/" in rel:
            per = {}
            for i in obj["instances"]:
                per.setdefault(i["node"], []).append(f"{i['template'].replace('_Only', '')}{i['gpu_ids']}")
            lines.append(f"{obj['output_tokens']} tokens: {obj['throughput_req_s']:.4f} req/s, CPU TE {obj['cpu_te']['instances']}; "
                         + "; ".join(f"{n}: {', '.join(v)}" for n, v in per.items()))
        else:
            r = obj["restricted"]
            acts = ", ".join(f"{a['node']} GPU {a['gpu_ids']} -> {'+'.join(c['template'].replace('_Only', '') for c in a['add_instances'])}"
                             for a in r["actions"])
            lines.append(f"flip: {acts or 'none'}; long phase without flip {obj['no_flip']['throughput_req_s']:.4f} req/s, "
                         f"after {r['deployment']['throughput_req_s']:.4f} req/s")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("solve")
    s.add_argument("--inputs", required=True)
    s.add_argument("--pipeline", required=True, choices=list(PIPELINES))
    s.add_argument("--node", action="append", required=True, help="name=hardware:gpus, e.g. h100-01=h100:4")
    s.add_argument("--templates", nargs="*", default=list(SUPPORTED))
    s.add_argument("--time-limit", type=float, default=60.0)
    s.add_argument("--out", required=True)
    s.add_argument("--export", help="also store the solved case here (case.json + files) for `apply`")
    a = sub.add_parser("apply")
    a.add_argument("--inputs", required=True)
    a.add_argument("--case", required=True, help="a name under assets/cases or a folder")
    a.add_argument("--out", required=True)
    m = sub.add_parser("menu", help="plans for Helix- and Cornserve-style on a resolved case (in place)")
    m.add_argument("--inputs", required=True, help="the folder `solve` or `apply` wrote")
    m.add_argument("--pipeline", required=True, choices=list(PIPELINES))
    m.add_argument("--sp", help="measured n-GPU DiT+VAE timings (e.g. assets/profiles/rtx5090_sp_HY_W21.json)")
    args = ap.parse_args(argv)
    if args.cmd == "menu":
        res = build_menu(Path(args.inputs), args.pipeline, Path(args.sp) if args.sp else None)
        print(f"{args.pipeline}: {res['plans']} plans on the case's nodes; templates allowed {res['templates']}, "
              f"used {res['templates_used']}")
        return
    if args.cmd == "solve":
        files, meta = solve(Path(args.inputs), args.pipeline, tuple(parse_node(x) for x in args.node), Path(args.out),
                            tuple(args.templates), args.time_limit)
        if args.export:
            export(Path(args.export), files, meta)
    else:
        files, meta = apply(Path(args.inputs), args.case, Path(args.out))
    print(describe(files))
    print(f"{meta['pipeline']} case written to {args.out} (profiles {meta['profile_values_sha256'][:12]})")


if __name__ == "__main__":
    main()
