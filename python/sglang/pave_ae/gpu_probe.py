"""GPU check before a timed run: how CUDA numbers the GPUs next to nvidia-smi, and bf16 matmul speed per GPU.

Why: the workers select a GPU with CUDA_VISIBLE_DEVICES=<n> and the SGLang diffusion runtime also asks NVML about
GPU <n>, so CUDA's device n and nvidia-smi's GPU n must be the same card. A GPU that failed (e.g. "Unable to
determine the device handle") can shift CUDA's numbering of the GPUs after it. Locked clocks or throttling show up
as a lower matmul rate than the other cards of the same model. A GPU already holding more than --busy-mib of
memory (someone else's job) is listed but not benchmarked.

  python -m sglang.pave_ae.gpu_probe --gpus 0,1,2,3,4,5,7 [--seconds 3] [--size 8192]
"""
from __future__ import annotations

import argparse
import subprocess
import threading
import time


def smi_rows() -> dict:
    """nvidia-smi index -> {bus, uuid, used_mib, max_sm_mhz, power_limit_w} (GPUs nvidia-smi can still read)."""
    q = "index,pci.bus_id,uuid,memory.used,clocks.max.sm,power.limit"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    rows = {}
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) == 6 and p[0].isdigit():
            rows[int(p[0])] = {"bus": p[1].lower()[-12:], "uuid": p[2].lower().removeprefix("gpu-"),
                               "used_mib": float(p[3]) if p[3].replace(".", "").isdigit() else 0.0,
                               "max_sm_mhz": p[4], "power_limit_w": p[5]}
    return rows


def smi_clock(index: int) -> str:
    try:
        return subprocess.run(["nvidia-smi", "-i", str(index), "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "?"


def cuda_devices(torch) -> list[dict]:
    """CUDA's numbering as a worker sees it (no CUDA_VISIBLE_DEVICES): uuid and PCI bus of every device."""
    devs = []
    for i in range(torch.cuda.device_count()):
        try:
            p = torch.cuda.get_device_properties(i)
            bus = None
            if hasattr(p, "pci_bus_id"):
                bus = f"{getattr(p, 'pci_domain_id', 0):08x}:{p.pci_bus_id:02x}:{getattr(p, 'pci_device_id', 0):02x}.0"[-12:]
            devs.append({"cuda": i, "name": p.name, "uuid": str(getattr(p, "uuid", "")).lower().removeprefix("gpu-"),
                         "bus": bus})
        except Exception as exc:  # a failed card may still be counted but not usable
            devs.append({"cuda": i, "error": repr(exc)})
    return devs


def bench(torch, cuda_index: int, smi_index: int | None, size: int, seconds: float) -> tuple[float, str]:
    dev = f"cuda:{cuda_index}"
    a = torch.randn(size, size, device=dev, dtype=torch.bfloat16)
    b = torch.randn(size, size, device=dev, dtype=torch.bfloat16)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize(dev)
    clock = {}
    if smi_index is not None:
        t = threading.Timer(seconds / 2, lambda: clock.setdefault("sm", smi_clock(smi_index)))
        t.start()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(10):
            a @ b
        torch.cuda.synchronize(dev)
        n += 10
    dt = time.perf_counter() - t0
    if smi_index is not None:
        t.join()
    del a, b
    torch.cuda.empty_cache()
    return 2 * size ** 3 * n / dt / 1e12, clock.get("sm", "?")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default=None, help="nvidia-smi indices to benchmark, e.g. 0,1,2,3,4,5,7 (default: all)")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--busy-mib", type=float, default=1024.0)
    a = ap.parse_args(argv)
    import torch
    smi = smi_rows()
    devs = cuda_devices(torch)
    print(f"nvidia-smi reads {len(smi)} GPUs: {sorted(smi)}; CUDA counts {len(devs)} devices")
    by_uuid = {r["uuid"]: k for k, r in smi.items()}
    by_bus = {r["bus"]: k for k, r in smi.items()}
    cuda_of = {}
    for d in devs:
        if "error" in d:
            print(f"  CUDA {d['cuda']}: cannot be read ({d['error'][:120]})")
            continue
        k = by_uuid.get(d["uuid"]) if d["uuid"] else None
        if k is None and d["bus"]:
            k = by_bus.get(d["bus"])
        cuda_of[k] = d["cuda"]
        same = "same number" if k == d["cuda"] else "DIFFERENT NUMBER"
        print(f"  CUDA {d['cuda']} = nvidia-smi GPU {k} (bus {smi.get(k, {}).get('bus', d['bus'])}): {same}")
    wanted = [int(x) for x in a.gpus.split(",")] if a.gpus else sorted(smi)
    print(f"bf16 {a.size}x{a.size} matmul, {a.seconds:g} s per GPU:")
    for k in wanted:
        r = smi.get(k)
        if r is None:
            print(f"  GPU {k}: nvidia-smi cannot read it -> do not use")
            continue
        if k not in cuda_of:
            print(f"  GPU {k}: CUDA does not see it -> do not use")
            continue
        if cuda_of[k] != k:
            print(f"  GPU {k}: CUDA calls it {cuda_of[k]} -> do not use (workers would pick the wrong card)")
            continue
        if r["used_mib"] > a.busy_mib:
            print(f"  GPU {k}: busy ({r['used_mib']:.0f} MiB in use by someone) -> not benchmarked")
            continue
        tf, sm = bench(torch, cuda_of[k], k, a.size, a.seconds)
        print(f"  GPU {k}: {tf:6.1f} TFLOPS, SM clock under load {sm} MHz (max {r['max_sm_mhz']} MHz, "
              f"power limit {r['power_limit_w']} W)", flush=True)


if __name__ == "__main__":
    main()
