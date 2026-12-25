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


class Agent:
    def __init__(self, a):
        self.a = a
        self.procs: dict[str, dict] = {}
        self.gpu_owner: dict[int, str] = {}
        self.gpu_released = asyncio.Event()
        self.sampler = None
        os.makedirs(a.log_dir, exist_ok=True)

    # ------------------------------------------------------------------ commands
    async def spawn(self, m):
        gpus = [int(g) for g in m.get("gpus", [])]
        t_req = time.time()
        while any(g in self.gpu_owner for g in gpus):
            self.gpu_released.clear()
            await self.gpu_released.wait()
        env = dict(os.environ)
        env.update({k: str(v) for k, v in m.get("env", {}).items()})
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
        log_path = os.path.join(self.a.log_dir, m.get("log") or f"{m['id']}.log")
        fh = open(log_path, "ab")
        fh.write(f"\n==== spawn {time.strftime('%Y-%m-%d %H:%M:%S')} gpus={gpus} argv={m['argv']}\n".encode())
        fh.flush()
        t0 = time.time()
        p = subprocess.Popen(m["argv"], env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=m.get("cwd"), start_new_session=True)
        self.procs[m["id"]] = {"popen": p, "gpus": gpus, "log": log_path, "spawn_t": t0, "fh": fh, "argv": m["argv"]}
        for g in gpus:
            self.gpu_owner[g] = m["id"]
        asyncio.ensure_future(self._reap(m["id"]))
        return {"pid": p.pid, "spawn_t": t0, "waited_for_gpus_s": t0 - t_req, "log": log_path}

    async def _reap(self, wid):
        info = self.procs.get(wid)
        if info is None:
            return
        p = info["popen"]
        while p.poll() is None:
            await asyncio.sleep(0.2)
        info["exit_code"] = p.returncode
        info["exit_t"] = time.time()
        info["fh"].close()
        for g in info["gpus"]:
            if self.gpu_owner.get(g) == wid:
                del self.gpu_owner[g]
        self.gpu_released.set()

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
            deadline = t0 + float(m.get("timeout", 15))
            while p.poll() is None and time.time() < deadline:
                await asyncio.sleep(0.05)
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        while "exit_t" not in info:
            await asyncio.sleep(0.05)
        return {"exit_code": info["exit_code"], "kill_s": time.time() - t0, "lived_s": info["exit_t"] - info["spawn_t"]}

    async def status(self, m):
        return {"procs": {k: {"pid": v["popen"].pid, "gpus": v["gpus"], "alive": v["popen"].poll() is None,
                              "exit_code": v.get("exit_code"), "log": v["log"]} for k, v in self.procs.items()},
                "gpu_owner": self.gpu_owner}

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
                        await self.kill({"id": wid, "timeout": 10})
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
