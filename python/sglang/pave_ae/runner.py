"""Run one real-machine experiment, or the whole matrix of a compare template.

python -m sglang.pave_ae.runner one --pipeline HY_W21 --policy pave --rate 1.2 [--seed 8] --backend real --cluster cluster.json --out runs/
python -m sglang.pave_ae.runner matrix --plan compare_template.csv --backend real --cluster cluster.json --out runs/ [--pipelines ..] [--policies ..]
python -m sglang.pave_ae.runner fill --plan compare_template.csv --runs runs/ --out compare_filled.csv

--backend profile runs emulated workers (no GPU): on the virtual clock by default (seconds per run), or with
--clock scaled:60 in wall time 60x faster, to rehearse the loop, logging and file layout of a real run.

Each run writes runs/<pipeline>-<policy>-r<rate>-s<seed>/:
  run.json        configuration, code commit, host, inputs checksums, backend manifest, wall times
  summary.json    attainment at 5x (stop rule applied), latency percentiles, flips, the simulator's prediction
  requests.csv    one row per request: arrival, phase, scored, per-stage enter/start/end, finish, met_slo
  attempts.jsonl.gz, flips.json, instances.jsonl.gz, events.jsonl.gz (journal, simulator schema)
  backend/        real backend only: worker logs, GPU samples, video hashes and samples
A run directory with a summary.json is skipped on re-run (resume after an interruption); --force re-runs it.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from . import PACKAGE_DIR
from .clock import RealClock, ScaledClock, run_virtual
from .engine import LiveEngine
from .experiment import (POLICIES, build_policy, case_of, inputs_dir, load_requests, make_spec, settings_file,
                         simulate_reference, slo_of, stop_time_s)
from .journal import AsyncJournal
from .summary import request_table, summarize_live

from pave_sim.osdi.model import signature  # noqa: E402
from pave_sim.records import write_json, write_jsonl  # noqa: E402
from pave_sim.timing import ticks  # noqa: E402


def run_name(pipeline, policy, rate, seed):
    return f"{pipeline}-{policy}-r{rate:g}-s{seed}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=PACKAGE_DIR, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return None
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty_files": len(status.splitlines()) if status else 0}


def inputs_checksums() -> dict:
    root = Path(inputs_dir())
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("profiles.json"))}


def make_backend(kind: str, clock, cluster: dict | None, run_dir: Path, pipeline: str):
    if kind == "profile":
        from .backends.profile import ProfileBackend
        return ProfileBackend(clock)
    if kind == "real":
        from .backends.real import RealBackend
        return RealBackend(clock, cluster or {}, run_dir / "backend", pipeline)
    raise ValueError(kind)


_LOOP = None


def persistent_loop():
    """One event loop for all real-backend runs of this process (worker sockets outlive a run)."""
    global _LOOP
    if _LOOP is None:
        _LOOP = asyncio.new_event_loop()
        asyncio.set_event_loop(_LOOP)
    return _LOOP


def shutdown_workers():
    if _LOOP is None:
        return
    from .backends.real import RealBackend
    _LOOP.run_until_complete(RealBackend.shutdown_all())


def make_clock(kind: str):
    if kind == "real":
        return RealClock()
    if kind.startswith("scaled:"):
        return ScaledClock(float(kind.split(":", 1)[1]))
    raise ValueError(kind)


def run_one(pipeline, policy, rate, seed, out_root: Path, backend_kind="profile", clock_kind=None, cluster=None,
            force=False, events=True, stop_rule=True) -> dict:
    name = run_name(pipeline, policy, rate, seed)
    run_dir = Path(out_root) / name
    if (run_dir / "summary.json").exists() and not force:
        return json.loads((run_dir / "summary.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    clock_kind = clock_kind or ("virtual" if backend_kind == "profile" else "real")
    settings, case, ladder = case_of(pipeline)
    req = load_requests(pipeline, rate, seed)
    pol = build_policy(pipeline, policy)
    spec = make_spec(pipeline, pol, req.rate_req_min, seed)
    slo = slo_of(pipeline)
    scored = [i for i, t, *_ in req.plan.rows if req.measure_start_s <= t / 1e9 < req.measure_end_s]
    stop_s = stop_time_s(req)
    wall0 = time.time()
    holder = {}

    async def go(clock):
        backend = make_backend(backend_kind, clock, cluster, run_dir, pipeline)
        journal = AsyncJournal(run_dir / "events.jsonl.gz", name, clock=None) if events else None
        from .journal import NullJournal
        eng = LiveEngine(settings, spec, case, req.plan, journal or NullJournal(), run_id=name, controller=pol.controller,
                         initial_instances=pol.initial_instances, ladder=ladder, weight_fn=pol.weight_fn,
                         max_events=50_000_000, backend=backend,
                         scored_ids=scored if stop_rule else None, stop_tick=ticks(stop_s) if stop_rule else None)
        holder.update(engine=eng, backend=backend, journal=journal)
        try:
            return await eng.run_async()
        finally:
            holder["journal_stats"] = journal.close() if journal else {}

    error = None
    try:
        if clock_kind == "virtual":
            result = run_virtual(go)
        else:
            result = persistent_loop().run_until_complete(go(make_clock(clock_kind)))
    except Exception as exc:  # keep partial results of a failed run
        error = "".join(traceback.format_exception(exc))
        eng = holder.get("engine")
        result = eng.result() if eng is not None else None
    wall1 = time.time()
    eng, backend = holder.get("engine"), holder.get("backend")
    manifest = {
        "run": name, "pipeline": pipeline, "policy": policy, "rate_frac_C0": rate, "rate_req_min": req.rate_req_min,
        "seed": seed, "backend": backend_kind, "clock": clock_kind, "stop_rule": stop_rule, "stop_s": stop_s,
        "slo": slo, "params": pol.controller.params, "spec": asdict(spec), "initial_signature": signature(pol.initial_instances),
        "initial_instances": pol.initial_instances, "request_file": req.path.name, "request_sha256": sha256(req.path),
        "inputs_dir": inputs_dir(), "inputs_sha256": inputs_checksums(), "settings": settings_file(),
        "git": git_info(), "host": socket.gethostname(), "python": sys.version.split()[0], "platform": platform.platform(),
        "wall_start": wall0, "wall_end": wall1, "wall_s": wall1 - wall0, "error": error,
        "journal": holder.get("journal_stats"), "backend_manifest": backend.manifest() if backend else None,
        "loop_stats": result.get("loop_stats") if result else None,
    }
    write_json(run_dir / "run.json", manifest)
    if result is None:
        raise RuntimeError(f"{name} failed before the engine started:\n{error}")
    summary, rows = summarize_live(result, req, slo, ladder)
    ref_sim, ref, _ = simulate_reference(pipeline, policy, rate, seed)
    sim_summary, _ = summarize_live({**ref, "stop_reason": "simulation"}, req, slo, ladder)
    summary.update(run=name, pipeline=pipeline, policy=policy, rate_frac_C0=rate, rate_req_min=req.rate_req_min, seed=seed,
                   backend=backend_kind, error=error is not None, wall_s=wall1 - wall0,
                   sim={k: sim_summary.get(k) for k in ("attain_main", "scored_hits", "latency_p50_s", "latency_p99_s",
                                                        "flips_total", "flips", "goodput_req_min")})
    write_jsonl(run_dir / "attempts.jsonl.gz", result["attempts"])
    write_jsonl(run_dir / "instances.jsonl.gz", result["instances"])
    write_json(run_dir / "flips.json", result["flips"])
    table = request_table(rows)
    with open(run_dir / "requests.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    if error is None:
        write_json(run_dir / "summary.json", summary)
    else:
        write_json(run_dir / "summary_failed.json", summary)
    return summary


def read_plan(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def cmd_matrix(a):
    rows = read_plan(Path(a.plan))
    cluster = json.loads(Path(a.cluster).read_text()) if a.cluster else None
    todo = [r for r in rows if (not a.pipelines or r["pipeline"] in a.pipelines) and (not a.policies or r["policy"] in a.policies)]
    print(f"{len(todo)} runs", flush=True)
    try:
        _matrix_loop(a, todo, cluster)
    finally:
        if a.backend == "real" and not a.keep_workers:
            shutdown_workers()


def _matrix_loop(a, todo, cluster):
    for r in todo:
        t0 = time.time()
        try:
            s = run_one(r["pipeline"], r["policy"], float(r["rate_frac_C0"]), int(r["seed"]), Path(a.out), a.backend, a.clock,
                        cluster, a.force, events=not a.no_events)
            print(f"{r['run_no']:>3} {r['pipeline']} {r['policy']:<10} {float(r['rate_frac_C0']):<5} attain@5x {s['attain_main']:.4f} "
                  f"(sim {s['sim']['attain_main']:.4f}) flips {s['flips_total']} wall {time.time() - t0:.0f}s", flush=True)
        except Exception as exc:
            print(f"{r['run_no']:>3} {r['pipeline']} {r['policy']} {r['rate_frac_C0']} FAILED: {exc}", flush=True)
            if a.stop_on_error:
                raise


def cmd_fill(a):
    rows = read_plan(Path(a.plan))
    for r in rows:
        d = Path(a.runs) / run_name(r["pipeline"], r["policy"], float(r["rate_frac_C0"]), int(r["seed"]))
        f = d / "summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text())
        r.update(real_scored_requests=s["scored_requests"], real_attain_m5=s["attain_main"], real_stop_s=s["stop_s"],
                 real_flips=s["flips_total"], real_latency_p50_s=s["latency_p50_s"], real_latency_p99_s=s["latency_p99_s"])
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.out)


def main(argv=None):
    s = settings_file()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("one")
    one.add_argument("--pipeline", required=True)
    one.add_argument("--policy", required=True, choices=POLICIES)
    one.add_argument("--rate", type=float, required=True, help="rate as a multiple of C0 (one of the listed fractions)")
    one.add_argument("--seed", type=int, default=s["seed"])
    for p in (one, sub.add_parser("matrix")):
        p.add_argument("--backend", default="profile", choices=("profile", "real"))
        p.add_argument("--clock", default=None, help="virtual | real | scaled:<speed>")
        p.add_argument("--cluster", default=None, help="cluster.json (real backend)")
        p.add_argument("--out", required=True)
        p.add_argument("--force", action="store_true")
        p.add_argument("--no-events", action="store_true")
        p.add_argument("--keep-workers", action="store_true", help="real backend: leave workers running at the end")
    mx = sub.choices["matrix"]
    mx.add_argument("--plan", required=True)
    mx.add_argument("--pipelines", nargs="*")
    mx.add_argument("--policies", nargs="*")
    mx.add_argument("--stop-on-error", action="store_true")
    fl = sub.add_parser("fill")
    fl.add_argument("--plan", required=True)
    fl.add_argument("--runs", required=True)
    fl.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "one":
        cluster = json.loads(Path(a.cluster).read_text()) if a.cluster else None
        try:
            summ = run_one(a.pipeline, a.policy, a.rate, a.seed, Path(a.out), a.backend, a.clock, cluster, a.force, events=not a.no_events)
        finally:
            if a.backend == "real" and not a.keep_workers:
                shutdown_workers()
        print(json.dumps({k: summ.get(k) for k in ("run", "attain_main", "scored_requests", "scored_unfinished_at_stop", "stop_reason",
                                                    "stop_s", "flips_total", "latency_p50_s", "latency_p99_s", "sim", "wall_s")}, indent=1))
    elif a.cmd == "matrix":
        cmd_matrix(a)
    else:
        cmd_fill(a)


if __name__ == "__main__":
    main()
