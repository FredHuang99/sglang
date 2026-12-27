"""GPU check before a timed run, done the way the workers use GPUs: one process per GPU with CUDA_VISIBLE_DEVICES=<n>.

For every nvidia-smi index n asked for, a child process with CUDA_VISIBLE_DEVICES=n reports which card it got (PCI
bus) and its bf16 matmul rate. That card must be nvidia-smi's GPU n: the workers select GPUs this way and the SGLang
diffusion runtime also asks NVML about GPU n. A failed card can break CUDA for processes that see it, or shift the
numbering of the cards after it; locked clocks or throttling show up as a lower rate than the other cards of the same
model. A GPU already holding more than --busy-mib of memory (someone else's job) is not benchmarked.

--stack adds the start-up steps every worker goes through, on the first GPUs that passed: NVML's list of all GPUs
(NCCL and SGLang's diffusion runtime walk every GPU NVML lists, whatever CUDA_VISIBLE_DEVICES says, so a card that
fell off the bus and is still listed can break them on the node's good cards too), the import of SGLang's diffusion
platform, and an NCCL all-reduce on 1 and on 2 GPUs (diffusion workers start NCCL even on one GPU).

--parallel loads all the GPUs asked for at the same time instead of one after the other (a load test for the shared
power and PCIe path: run it for minutes with --seconds while hw_probe.sh -t logs power, clocks and kernel lines on the
host). A card that falls off the bus under it stops CUDA on the whole node until a reboot.

  python -m sglang.pave_ae.gpu_probe --gpus 0,1,2,3,4,5,7 [--seconds 3] [--size 8192] [--stack] [--parallel]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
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
        try:                            # why: CUDA's own error, if it gives one
            torch.cuda.init()
            why = ""
        except Exception as exc:
            why = f" ({str(exc).splitlines()[0][:160]})" if str(exc) else ""
        return {"ok": False, "error": "CUDA sees no device" + why}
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


def child_import() -> dict:
    """The import every SGLang diffusion process does first (it walks all GPUs NVML lists)."""
    import importlib
    m = importlib.import_module("sglang.multimodal_gen.runtime.platforms.cuda")
    return {"ok": True, "platform": m.CudaPlatform.__name__}


def child_nccl(rank: int, world: int, port: int) -> dict:
    """Rank `rank` of an NCCL group of `world` GPUs, started the way the diffusion workers start it (device_id given:
    the communicator is created at once), then one all-reduce."""
    import torch
    import torch.distributed as dist
    if torch.cuda.device_count() < world:
        return {"ok": False, "error": f"CUDA sees {torch.cuda.device_count()} device(s), {world} needed"}
    torch.cuda.set_device(rank)
    kw = dict(backend="nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    try:
        dist.init_process_group(**kw, device_id=torch.device(f"cuda:{rank}"))
    except TypeError:                   # torch without device_id
        dist.init_process_group(**kw)
    t = torch.ones(1, device=f"cuda:{rank}")
    dist.all_reduce(t)
    torch.cuda.synchronize()
    dist.destroy_process_group()
    return {"ok": t.item() == world, "sum": t.item()}


def _result(out: str, err: str) -> dict:
    line = next((ln for ln in out.splitlines() if ln.startswith("PROBE_RESULT ")), None)
    res = json.loads(line[len("PROBE_RESULT "):]) if line else \
        {"ok": False, "error": (err.strip().splitlines() or ["no output"])[-1][:200]}
    warn = [ln.strip() for ln in (out + "\n" + err).splitlines() if "NCCL WARN" in ln]
    if warn and not res.get("ok"):
        res["nccl_warn"] = warn[0].split("NCCL WARN", 1)[1].strip()[:200]
    return res


def _child_env(visible: str) -> dict:
    return dict(os.environ, CUDA_VISIBLE_DEVICES=visible, CUDA_DEVICE_ORDER="PCI_BUS_ID", NCCL_DEBUG="WARN")


def run_py(args: list, visible: str, timeout: float) -> dict:
    cmd = [sys.executable, "-m", f"{__package__}.gpu_probe", *args]
    try:
        out = subprocess.run(cmd, env=_child_env(visible), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timed out"}
    return _result(out.stdout, out.stderr)


def run_child(k: int, a) -> dict:
    return run_py(["--child", str(k), "--size", str(a.size), "--seconds", str(a.seconds)], str(k), 120 + 2 * a.seconds)


def free_port() -> int:
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        return sk.getsockname()[1]


def run_nccl(gpus: list, timeout: float = 180.0) -> dict:
    """One process per rank, each seeing all the group's GPUs (as a TP or SP group does)."""
    port, vis = free_port(), ",".join(str(g) for g in gpus)
    cmd = lambda r: [sys.executable, "-m", f"{__package__}.gpu_probe", "--child-nccl", str(r), str(len(gpus)), str(port)]
    procs = [subprocess.Popen(cmd(r), env=_child_env(vis), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for r in range(len(gpus))]
    res = []
    for p in procs:
        try:
            out, err = p.communicate(timeout=timeout)
            res.append(_result(out, err))
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            res.append({"ok": False, "error": "timed out"})
    bad = [r for r in res if not r.get("ok")]
    return bad[0] if bad else res[0]


def nvml_walk() -> dict:
    """Every GPU NVML lists, walked the way NCCL and SGLang's diffusion runtime walk them at start-up."""
    try:
        import pynvml
    except ImportError:
        return {"error": "pynvml is not installed"}
    try:
        pynvml.nvmlInit()
    except Exception as exc:
        return {"error": f"nvmlInit fails ({exc})"}
    try:
        n, gpus = pynvml.nvmlDeviceGetCount(), {}
        for i in range(n):
            try:
                bus = pynvml.nvmlDeviceGetPciInfo(pynvml.nvmlDeviceGetHandleByIndex(i)).busId
                gpus[i] = {"ok": True, "bus": (bus.decode() if isinstance(bus, bytes) else bus).lower()[-12:]}
            except Exception as exc:
                gpus[i] = {"ok": False, "error": str(exc) or type(exc).__name__}
        return {"count": n, "gpus": gpus}
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _why(res: dict) -> str:
    return res.get("nccl_warn") or res.get("error") or "failed"


def stack_checks(good: list) -> None:
    print("Start-up checks (one failed card can break these for every GPU of the node):", flush=True)
    w = nvml_walk()
    if "error" in w:
        print(f"  NVML: {w['error']}", flush=True)
    else:
        bad = {i: g for i, g in w["gpus"].items() if not g["ok"]}
        print(f"  NVML lists {w['count']} GPUs" + ("; all readable" if not bad else "; cannot read " + ", ".join(
            f"GPU {i} ({g['error']})" for i, g in bad.items())), flush=True)
    if not good:
        print("  no GPU passed the matmul test: SGLang and NCCL checks skipped", flush=True)
        return
    imp = run_py(["--child-import"], str(good[0]), 300)
    print(f"  SGLang diffusion import with CUDA_VISIBLE_DEVICES={good[0]}: "
          + (f"ok ({imp.get('platform')})" if imp.get("ok") else f"FAILS ({_why(imp)})"), flush=True)
    nccl_ok = []
    for group in ([good[0]], good[:2]) if len(good) > 1 else ([good[0]],):
        r = run_nccl(group)
        nccl_ok.append(bool(r.get("ok")))
        print(f"  NCCL all-reduce on GPU{'s' if len(group) > 1 else ''} {','.join(map(str, group))}: "
              + ("ok" if r.get("ok") else f"FAILS ({_why(r)})"), flush=True)
    print("stack ok" if imp.get("ok") and all(nccl_ok) else "stack FAILS", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default=None, help="nvidia-smi indices, e.g. 0,1,2,3,4,5,7 (default: all nvidia-smi lists)")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--busy-mib", type=float, default=1024.0)
    ap.add_argument("--stack", action="store_true", help="also check NVML's GPU list, the SGLang diffusion import and "
                    "NCCL on the first GPUs that pass")
    ap.add_argument("--parallel", action="store_true", help="load all the GPUs asked for at once (a load test)")
    ap.add_argument("--child", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child-import", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--child-nccl", type=int, nargs=3, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child is not None or a.child_import or a.child_nccl:
        try:
            res = (child(a.child, a.size, a.seconds) if a.child is not None else child_import() if a.child_import
                   else child_nccl(*a.child_nccl))
        except Exception as exc:
            res = {"ok": False, "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"}
        print("PROBE_RESULT " + json.dumps(res), flush=True)
        return
    smi = smi_rows()
    wanted = [int(x) for x in a.gpus.split(",")] if a.gpus else sorted(smi)
    print(f"nvidia-smi reads {len(smi)} GPUs: {sorted(smi)}. One process per GPU with CUDA_VISIBLE_DEVICES=<n>, "
          f"bf16 {a.size}x{a.size} matmul for {a.seconds:g} s" + (", all at the same time:" if a.parallel else ":"),
          flush=True)
    by_bus = {row["bus"]: j for j, row in smi.items()}
    done = {}
    if a.parallel:                      # start every readable, idle GPU at once; report below in GPU order
        todo = [k for k in wanted if k in smi and smi[k]["used_mib"] <= a.busy_mib]
        threads = [threading.Thread(target=lambda k=k: done.__setitem__(k, run_child(k, a))) for k in todo]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    good = []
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
        res = done[k] if k in done else run_child(k, a)
        if not res.get("ok"):
            print(f"  GPU {k}: CUDA fails with CUDA_VISIBLE_DEVICES={k} ({res.get('error')}) -> do not use", flush=True)
        elif res.get("bus") and res["bus"] != r["bus"]:
            print(f"  GPU {k}: CUDA_VISIBLE_DEVICES={k} gives the card on bus {res['bus']}, nvidia-smi's GPU {k} is on "
                  f"bus {r['bus']} -> do not use (workers would pick the wrong card)", flush=True)
        else:
            same = "same card" if res.get("bus") else "card not checked (old torch)"
            print(f"  GPU {k}: {res['tflops']:6.1f} TFLOPS, SM clock under load {res['sm']} MHz (max {r['max_sm_mhz']} MHz, "
                  f"power limit {r['power_limit_w']} W), {same}", flush=True)
            good.append(k)
    if wanted and not good:
        w = nvml_walk()
        lost = [i for i, g in w.get("gpus", {}).items() if not g["ok"]]
        if lost:
            print(f"  -> NVML cannot read GPU {', '.join(map(str, lost))}: a card that fell off the bus stops CUDA in every "
                  "process that can see it, whatever CUDA_VISIBLE_DEVICES says. Reboot, then give the container only the "
                  "good GPUs (docker --gpus device=<their UUIDs>).", flush=True)
    if a.stack:
        stack_checks(good)


if __name__ == "__main__":
    main()
