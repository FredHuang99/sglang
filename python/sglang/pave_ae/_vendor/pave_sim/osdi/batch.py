"""Resumable parallel batch of OSDI'27 runs.

usage: python -m pave_sim.osdi.batch --inputs <inputs> --jobs <jobs.jsonl> --out <raw/step dir> --workers N [--no-events] [--nice 19]
A job is skipped if <out>/<run_id>/summary.json exists. Progress goes to <out>/_progress.json, failures to <out>/_failures.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing import get_context
from pathlib import Path


def _init(nice: int):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    if nice:
        try:
            os.nice(nice)
        except OSError:
            pass


def _one(args):
    inputs, cfg, out, events = args
    from .run import simulate
    t = time.time()
    try:
        s = simulate(inputs, cfg, Path(out), events=events)
        import resource
        return {"ok": True, "run_id": s["run_id"], "wall_s": time.time() - t,
                "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    except Exception as e:
        return {"ok": False, "config": cfg, "error": repr(e), "traceback": traceback.format_exc(), "wall_s": time.time() - t}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--nice", type=int, default=19)
    ap.add_argument("--no-events", action="store_true")
    a = ap.parse_args(argv)
    from .run import code_commit, run_id_of
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [json.loads(l) for l in Path(a.jobs).read_text().splitlines() if l.strip()]
    commit = code_commit()
    todo = []
    for cfg in jobs:
        rid = run_id_of({**cfg, "code": commit})
        if not (out / rid / "summary.json").exists():
            todo.append(cfg)
    total, done, failed, t0 = len(jobs), len(jobs) - len(todo), 0, time.time()
    prog = out / "_progress.json"

    def write_progress(state="running"):
        el = time.time() - t0
        new = done - (total - len(todo))
        eta = (len(todo) - new - failed) * el / new if new else None
        prog.write_text(json.dumps({"state": state, "total": total, "done": done, "failed": failed, "remaining": total - done - failed,
                                    "elapsed_s": el, "eta_s": eta, "workers": a.workers, "commit": commit, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}))
    write_progress()
    print(f"{total} jobs, {len(todo)} to run, {a.workers} workers, commit {commit}", flush=True)
    # warm the shared caches once in the parent; forked workers inherit them (and never race on the trace cache)
    from . import run as runmod
    res = str(Path(a.inputs).resolve())
    runmod.azure(res)
    for p in runmod.PIPELINES:
        runmod.load_case(res, p, "hardware_matched", "interp")
        runmod.ilp_menu(res, p)
    print("caches warmed", flush=True)
    ctx = get_context("fork")
    with ctx.Pool(a.workers, initializer=_init, initargs=(a.nice,), maxtasksperchild=50) as pool:
        last = 0
        for r in pool.imap_unordered(_one, [(a.inputs, c, str(out), not a.no_events) for c in todo], chunksize=1):
            if r["ok"]:
                done += 1
                with open(out / "_timing.jsonl", "a") as f:
                    f.write(json.dumps({"run_id": r["run_id"], "wall_s": round(r["wall_s"], 3), "maxrss_mb": round(r["maxrss_mb"], 1)}) + "\n")
            else:
                failed += 1
                with open(out / "_failures.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
                print("FAILED", r["error"], flush=True)
            if time.time() - last > 5:
                write_progress(); last = time.time()
    write_progress("finished")
    print(f"finished: done {done}, failed {failed}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
