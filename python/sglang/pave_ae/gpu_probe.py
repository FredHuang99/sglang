"""GPU check before a timed run, done the way the workers use GPUs: one process per GPU with CUDA_VISIBLE_DEVICES=<n>.

For every nvidia-smi index n asked for, a child process with CUDA_VISIBLE_DEVICES=n reports which card it got (PCI
bus) and its bf16 matmul rate. That card must be nvidia-smi's GPU n: the workers select GPUs this way and the SGLang
diffusion runtime also asks NVML about GPU n. A failed card can break CUDA for processes that see it, or shift the
numbering of the cards after it; locked clocks or throttling show up as a lower rate than the other cards of the same
model. A GPU already holding more than --busy-mib of memory (someone else's job) is not benchmarked.

  python -m sglang.pave_ae.gpu_probe --gpus 0,1,2,3,4,5,7 [--seconds 3] [--size 8192]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time


def smi_rows() -> dict:
    """nvidia-smi index -> {bus, used_mib, max_sm_mhz, power_limit_w} (GPUs nvidia-smi can still read)."""
    q = "index,pci.bus_id,memory.used,clocks.max.sm,power.limit"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    rows = {}
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 5 and p[0].isdigit():
            try:
                used = float(p[2])
            except ValueError:
                used = 0.0
            rows[int(p[0])] = {"bus": p[1].lower()[-12:], "used_mib": used, "max_sm_mhz": p[3], "power_limit_w": p[4]}
    return rows


def smi_clock(index: int) -> str:
    try:
        return subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30).stdout.strip() or "?"
    except (OSError, subprocess.TimeoutExpired):
        return "?"


def child(index: int, size: int, seconds: float) -> dict:
    """Runs with CUDA_VISIBLE_DEVICES=index: which card is CUDA device 0, and how fast is it."""
    import torch
    if torch.cuda.device_count() < 1:
        return {"ok": False, "error": "CUDA sees no device"}
    p = torch.cuda.get_device_properties(0)
    bus = None
    if hasattr(p, "pci_bus_id"):
        bus = f"{getattr(p, 'pci_domain_id', 0):08x}:{p.pci_bus_id:02x}:{getattr(p, 'pci_device_id', 0):02x}.0"[-12:]
    a = torch.randn(size, size, device="cuda:0", dtype=torch.bfloat16)
    b = torch.randn(size, size, device="cuda:0", dtype=torch.bfloat16)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize(0)
    clock = {}
    timer = threading.Timer(seconds / 2, lambda: clock.setdefault("sm", smi_clock(index)))
    timer.start()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(10):
            a @ b
        torch.cuda.synchronize(0)
        n += 10
    dt = time.perf_counter() - t0
    timer.join()
    return {"ok": True, "name": p.name, "bus": bus, "tflops": 2 * size ** 3 * n / dt / 1e12, "sm": clock.get("sm", "?")}


def run_child(k: int, a) -> dict:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(k))
    cmd = [sys.executable, "-m", f"{__package__}.gpu_probe", "--child", str(k), "--size", str(a.size),
           "--seconds", str(a.seconds)]
    try:
        out = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120 + 2 * a.seconds)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timed out"}
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("PROBE_RESULT ")), None)
    if line:
        return json.loads(line[len("PROBE_RESULT "):])
    return {"ok": False, "error": (out.stderr.strip().splitlines() or ["no output"])[-1][:200]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default=None, help="nvidia-smi indices, e.g. 0,1,2,3,4,5,7 (default: all nvidia-smi lists)")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--busy-mib", type=float, default=1024.0)
    ap.add_argument("--child", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child is not None:
        try:
            res = child(a.child, a.size, a.seconds)
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"}
        print("PROBE_RESULT " + json.dumps(res), flush=True)
        return
    smi = smi_rows()
    wanted = [int(x) for x in a.gpus.split(",")] if a.gpus else sorted(smi)
    print(f"nvidia-smi reads {len(smi)} GPUs: {sorted(smi)}. One process per GPU with CUDA_VISIBLE_DEVICES=<n>, "
          f"bf16 {a.size}x{a.size} matmul for {a.seconds:g} s:")
    by_bus = {row["bus"]: j for j, row in smi.items()}
    for k in wanted:
        r = smi.get(k)
        if r is None:                   # a failed card: where does CUDA's number k land now?
            res = run_child(k, a)
            got = by_bus.get(res.get("bus")) if res.get("ok") else None
            where = (f"CUDA_VISIBLE_DEVICES={k} gives nvidia-smi's GPU {got} (bus {res['bus']})" if got is not None
                     else f"CUDA_VISIBLE_DEVICES={k} fails ({res.get('error')})" if not res.get("ok")
                     else f"CUDA_VISIBLE_DEVICES={k} gives a card on bus {res.get('bus')}")
            print(f"  GPU {k}: nvidia-smi cannot read it -> do not use; {where}", flush=True)
            continue
        if r["used_mib"] > a.busy_mib:
            print(f"  GPU {k}: busy ({r['used_mib']:.0f} MiB in use by someone) -> not benchmarked", flush=True)
            continue
        res = run_child(k, a)
        if not res.get("ok"):
            print(f"  GPU {k}: CUDA fails with CUDA_VISIBLE_DEVICES={k} ({res.get('error')}) -> do not use", flush=True)
        elif res.get("bus") and res["bus"] != r["bus"]:
            print(f"  GPU {k}: CUDA_VISIBLE_DEVICES={k} gives the card on bus {res['bus']}, nvidia-smi's GPU {k} is on "
                  f"bus {r['bus']} -> do not use (workers would pick the wrong card)", flush=True)
        else:
            same = "same card" if res.get("bus") else "card not checked (old torch)"
            print(f"  GPU {k}: {res['tflops']:6.1f} TFLOPS, SM clock under load {res['sm']} MHz (max {r['max_sm_mhz']} MHz, "
                  f"power limit {r['power_limit_w']} W), {same}", flush=True)


if __name__ == "__main__":
    main()
