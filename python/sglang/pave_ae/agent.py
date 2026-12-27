"""Node agent: starts and stops worker processes on this node's GPUs for the orchestrator, and samples the GPUs.

python -m sglang.pave_ae.agent --port 7100 --log-dir /tmp/pave_ae/agent [--shm-dir /dev/shm/pave_weights]

Commands (ZMQ ROUTER, JSON): spawn, kill, status, free_port, gpu_sampler_start, gpu_sampler_stop, stage_weights,
shutdown. A spawn on GPUs that a live worker still holds waits until that worker has exited (a converted GPU is
started only after its previous worker released it). Every reply carries the agent's wall time.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time

import zmq
import zmq.asyncio


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _live_group_members(pgid: int) -> list[int]:
    """PIDs in process group pgid that are not zombies (from /proc)."""
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat", "rb") as f:
                st = f.read().decode(errors="replace")
        except OSError:
            continue
        rest = st[st.rfind(")") + 2:].split()          # fields after "pid (comm) "
        if len(rest) > 2 and rest[2] == str(pgid) and rest[0] not in ("Z", "X"):
            out.append(int(d))
    return out


def parse_cpulist(text: str) -> set[int]:
    out = set()
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def gpu_numa_map() -> dict[int, int]:
    """nvidia-smi index (PCI bus order) -> NUMA node of the GPU, from sysfs."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return {}
    m = {}
    for line in out.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) != 2 or not p[0].isdigit():
            continue                    # e.g. "Unable to determine the device handle for GPU6: ..." (a failed card)
        idx, bus = p
        dom, rest = bus.split(":", 1)
        try:
            m[int(idx)] = int(open(f"/sys/bus/pci/devices/{dom[-4:].lower()}:{rest.lower()}/numa_node").read())
        except Exception:
            m[int(idx)] = -1
    return m


def numa_cpus() -> dict[int, set[int]]:
    nodes = {}
    base = "/sys/devices/system/node"
    for d in os.listdir(base) if os.path.isdir(base) else []:
        if d.startswith("node") and d[4:].isdigit():
            nodes[int(d[4:])] = parse_cpulist(open(os.path.join(base, d, "cpulist")).read())
    return nodes


def run_text(cmd, timeout=30) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, shell=isinstance(cmd, str))
        return (r.stdout + r.stderr).strip()
    except Exception as exc:
        return f"error: {exc!r}"


class Agent:
    def __init__(self, a):
        self.a = a
        self.procs: dict[str, dict] = {}
        self.gpu_owner: dict[int, str] = {}
        self.gpu_released = asyncio.Event()
        self.sampler = None
        os.makedirs(a.log_dir, exist_ok=True)
        self.gpu_numa = gpu_numa_map()
        self.numa_cpus = numa_cpus()
        self.reserved: set[int] = set()

    def binding(self, gpus: list[int], cpus: str | None, exclude: str | None) -> set[int] | None:
        """CPU set for a worker: explicit `cpus` (CPU TE), else the CPUs of its GPUs' NUMA nodes minus reserved ones."""
        if cpus:
            chosen = parse_cpulist(cpus)
            self.reserved |= chosen
            return chosen
        excl = self.reserved | (parse_cpulist(exclude) if exclude else set())
        nodes = {self.gpu_numa.get(g, -1) for g in gpus}
        if not gpus or -1 in nodes or not self.numa_cpus:
            allowed = set().union(*self.numa_cpus.values()) if self.numa_cpus else None
        else:
            allowed = set().union(*(self.numa_cpus[n] for n in nodes))
        if allowed is None:
            return None
        allowed -= excl
        return allowed or None

    # ------------------------------------------------------------------ commands
    async def spawn(self, m):
        gpus = [int(g) for g in m.get("gpus", [])]
        t_req = time.time()
        while any(g in self.gpu_owner for g in gpus):
            self.gpu_released.clear()
            await self.gpu_released.wait()
        env = dict(os.environ)
        env.update({k: str(v) for k, v in m.get("env", {}).items()})
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"          # CUDA indices = nvidia-smi indices
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
        cpuset = self.binding(gpus, m.get("cpus"), m.get("exclude_cpus")) if m.get("numa") or m.get("cpus") else None
        log_path = os.path.join(self.a.log_dir, m.get("log") or f"{m['id']}.log")
        fh = open(log_path, "ab")
        fh.write(f"\n==== spawn {time.strftime('%Y-%m-%d %H:%M:%S')} gpus={gpus} cpus={len(cpuset) if cpuset else 'all'} argv={m['argv']}\n".encode())
        fh.flush()
        t0 = time.time()
        pre = (lambda: os.sched_setaffinity(0, cpuset)) if cpuset else None
        p = subprocess.Popen(m["argv"], env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=m.get("cwd"), start_new_session=True,
                             preexec_fn=pre)
        self.procs[m["id"]] = {"popen": p, "gpus": gpus, "log": log_path, "spawn_t": t0, "fh": fh, "argv": m["argv"]}
        for g in gpus:
            self.gpu_owner[g] = m["id"]
        asyncio.ensure_future(self._reap(m["id"]))
        binding = {"cpus": len(cpuset) if cpuset else None, "numa": sorted({self.gpu_numa.get(g, -1) for g in gpus})}
        return {"pid": p.pid, "spawn_t": t0, "waited_for_gpus_s": t0 - t_req, "log": log_path, "binding": binding}

    async def _reap(self, wid):
        info = self.procs.get(wid)
        if info is None:
            return
        p = info["popen"]
        while p.poll() is None:
            await asyncio.sleep(0.2)
        # The worker is a session leader (start_new_session): its children (an SGLang server's scheduler and
        # detokenizer, which hold the GPU) are in its process group. Do not free the GPU until all of them are gone.
        # (Zombies do not count: they hold no GPU memory, and with `sleep` as the container's PID 1 nobody reaps them.)
        info["group_left"] = 0
        for i in range(200):
            left = _live_group_members(p.pid)
            if not left:
                break
            info["group_left"] = len(left)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.05)
        info["exit_code"] = p.returncode
        info["exit_t"] = time.time()
        info["fh"].close()
        info["shm_removed"] = self._remove_shm(wid)
        for g in info["gpus"]:
            if self.gpu_owner.get(g) == wid:
                del self.gpu_owner[g]
        self.gpu_released.set()

    @staticmethod
    def _remove_shm(wid: str) -> int:
        """A killed worker cannot unlink its data-plane pool; remove it so pinned host memory is not leaked."""
        import glob
        n = 0
        for path in glob.glob(f"/dev/shm/sgl_diff_pave-{glob.escape(wid)}_*"):
            try:
                os.unlink(path)
                n += 1
            except OSError:
                pass
        return n

    async def kill(self, m):
        wid = m["id"]
        info = self.procs.get(wid)
        if info is None:
            return {"missing": True}
        p = info["popen"]
        t0 = time.time()
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = t0 + float(m.get("grace", 2))       # a drained worker holds nothing: short grace, then SIGKILL
            while p.poll() is None and time.time() < deadline:
                await asyncio.sleep(0.05)
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        t_end = time.time() + 60
        while "exit_t" not in info and time.time() < t_end:   # _reap: leader and its whole process group gone
            await asyncio.sleep(0.05)
        if "exit_t" not in info:
            return {"exit_code": None, "kill_s": time.time() - t0, "stuck": True}
        return {"exit_code": info["exit_code"], "kill_s": time.time() - t0, "lived_s": info["exit_t"] - info["spawn_t"],
                "shm_removed": info.get("shm_removed"), "group_left": info.get("group_left")}

    async def status(self, m):
        return {"procs": {k: {"pid": v["popen"].pid, "gpus": v["gpus"], "alive": v["popen"].poll() is None,
                              "exit_code": v.get("exit_code"), "log": v["log"]} for k, v in self.procs.items()},
                "gpu_owner": self.gpu_owner}

    async def tail(self, m):
        """Last bytes of a worker's log (to put the cause of a failed start into the orchestrator's error)."""
        info = self.procs.get(m["id"])
        path = info["log"] if info else os.path.join(self.a.log_dir, f"{m['id']}.log")
        try:
            with open(path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - int(m.get("bytes", 6000))))
                text = f.read().decode(errors="replace")
        except OSError as exc:
            text = f"<cannot read {path}: {exc}>"
        return {"text": text, "log": path}

    async def gpu_sampler_start(self, m):
        await self.gpu_sampler_stop({})
        path = m["path"]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fh = open(path, "w")
        cmd = ["nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw,clocks.sm",
               "--format=csv,noheader,nounits", f"-lms={int(m.get('interval_ms', 1000))}"]
        try:
            self.sampler = (subprocess.Popen(cmd, stdout=fh, stderr=subprocess.DEVNULL, start_new_session=True), fh, path)
        except FileNotFoundError:
            fh.close()
            return {"error": "nvidia-smi not found"}
        return {"path": path}

    async def gpu_sampler_stop(self, m):
        if self.sampler is None:
            return {}
        p, fh, path = self.sampler
        p.terminate()
        try:
            p.wait(5)
        except subprocess.TimeoutExpired:
            p.kill()
        fh.close()
        self.sampler = None
        return {"path": path}

    async def stage_weights(self, m):
        """Unified weight manager (functional): keep a model directory in host shared memory across worker restarts."""
        src, name = m["src"], m["name"]
        dst = os.path.join(self.a.shm_dir, name)
        t0 = time.time()
        if not os.path.exists(os.path.join(dst, ".complete")):
            tmp = dst + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            await asyncio.get_running_loop().run_in_executor(None, lambda: shutil.copytree(src, tmp, symlinks=False))
            open(os.path.join(tmp, ".complete"), "w").close()
            shutil.rmtree(dst, ignore_errors=True)
            os.replace(tmp, dst)
            copied = True
        else:
            copied = False
        size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(dst) for f in fs)
        return {"path": dst, "copied": copied, "bytes": size, "seconds": time.time() - t0}

    async def free_port(self, m):
        return {"port": free_port()}

    async def preflight(self, m):
        """Node check before experiments: GPUs (and other users' processes on them), memory, shm, RDMA, Python env."""
        py = m.get("python", sys.executable)
        loop = asyncio.get_running_loop()
        run = lambda c, t=60: loop.run_in_executor(None, run_text, c, t)
        checks = {
            "gpus": run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.used,memory.total,utilization.gpu",
                         "--format=csv,noheader"]),
            "gpu_processes": run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"]),
            "mem": run(["free", "-g"]),
            "disks": run("df -h -x tmpfs -x devtmpfs -x overlay 2>/dev/null | sort -k4 -h | tail -6; df -h /dev/shm"),
            "rdma": run("ls /sys/class/infiniband 2>&1; for d in /sys/class/infiniband/*; do cat $d/ports/1/state 2>/dev/null; done"),
            "peermem": run("lsmod | grep -E 'nvidia_peermem|nv_peer_mem' || echo none"),
            "python": run([py, "-c", "import torch, sglang, zmq, aiohttp; print(torch.__version__, torch.version.cuda, "
                                     "torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_arch_list())"], 300),
            "mooncake": run([py, "-c", "import mooncake.engine; print('ok')"], 120),
            "clock": run("timedatectl 2>/dev/null | grep -E 'synchronized|NTP' || date"),
        }
        out = {k: await v for k, v in checks.items()}
        out["gpu_numa"] = self.gpu_numa
        out["numa_cpus"] = {k: len(v) for k, v in self.numa_cpus.items()}
        out["foreign_gpu_processes"] = len([l for l in out["gpu_processes"].splitlines() if l.strip()]) - \
            sum(1 for v in self.procs.values() if v["popen"].poll() is None)
        for path in m.get("paths", []):
            out[f"path:{path}"] = await run(["du", "-sh", path], 600)
        return out

    # ------------------------------------------------------------------ loop
    async def serve(self):
        ctx = zmq.asyncio.Context()
        sock = ctx.socket(zmq.ROUTER)
        sock.bind(f"tcp://*:{self.a.port}")
        print(f"pave agent on :{self.a.port} host={socket.gethostname()} log_dir={self.a.log_dir}", flush=True)
        stop = asyncio.Event()

        async def handle(ident, m):
            t_recv = time.time()
            try:
                if m["op"] == "shutdown":
                    for wid in list(self.procs):
                        await self.kill({"id": wid, "grace": 10})
                    await self.gpu_sampler_stop({})
                    out, stop_after = {}, True
                else:
                    out, stop_after = await getattr(self, m["op"])(m), False
                reply = {"ok": True, **out}
            except Exception as exc:
                reply, stop_after = {"ok": False, "error": repr(exc)}, False
            reply.update(msg_id=m.get("msg_id"), t_recv=t_recv, t_reply=time.time())
            await sock.send_multipart([ident, json.dumps(reply).encode()])
            if stop_after:
                stop.set()

        async def recv_loop():
            while not stop.is_set():
                ident, raw = await sock.recv_multipart()
                asyncio.ensure_future(handle(ident, json.loads(raw)))

        async def stop_on_signal(signum):
            # Workers run in their own sessions, so they would outlive the agent and keep their GPUs: stop them first.
            print(f"pave agent: signal {signum}, stopping {len(self.procs)} worker process groups", flush=True)
            for wid in list(self.procs):
                try:
                    await self.kill({"id": wid, "grace": 2})
                except Exception as exc:
                    print(f"pave agent: stopping {wid} failed: {exc!r}", flush=True)
            try:
                await self.gpu_sampler_stop({})
            except Exception:
                pass
            stop.set()

        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            loop.add_signal_handler(sig, lambda s=sig: asyncio.ensure_future(stop_on_signal(s)))
        task = asyncio.ensure_future(recv_loop())
        await stop.wait()
        await asyncio.sleep(0.2)
        task.cancel()
        sock.close(linger=500)
        ctx.term()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7100)
    ap.add_argument("--log-dir", default="/tmp/pave_ae/agent")
    ap.add_argument("--shm-dir", default="/dev/shm/pave_weights")
    a = ap.parse_args(argv)
    asyncio.run(Agent(a).serve())


if __name__ == "__main__":
    sys.exit(main())
