# SPDX-License-Identifier: Apache-2.0
"""Unified Weight Manager (UWM): one process per node that keeps PE weights in GPU memory across PE workers.

    python -m sglang.pave_ae.uwm --port 7150          # sees every GPU of the node (the backend starts it via the agent)
    PE server: --load-format pave_uwm, with PAVE_UWM_ADDR=tcp://127.0.0.1:7150 in its environment (uwm_loader.py)

A *layout* is the parameters of the SGLang PE model for one (model, TP size, TP rank) as SGLang lays them out after
loading (fused QKV and gate/up projections, this rank's shard). The daemon holds a layout as one flat buffer per GPU.
A PE worker asks for its layout on its GPU:

  local  the layout is on that GPU already: the worker maps the buffer with CUDA IPC (one mapping, no copy) and binds
         its parameters to it; nothing is loaded
  peer   it is on another GPU of the node: the daemon copies it GPU to GPU first, then as local
  host   it is nowhere yet: the daemon allocates the buffer, the worker binds its parameters to it and loads the weights
         into it from the model files (in /dev/shm when the backend staged them), then marks the layout complete

The buffer outlives the PE worker: when the GPU serves DiT again the layout stays there unused, and the next PE worker on
that GPU maps it. `prefetch` copies a layout onto other GPUs ahead of time (e.g. DiT GPUs that a flip may convert to PE).
A GPU keeps one layout per model: opening a layout drops the unmapped layouts of other keys on that GPU.
DiT weights are not cached in GPU memory: a new DiT worker loads them from host memory (an n-GPU one reads them on one
rank and broadcasts them, `dit_weight_load` in the cluster file).

`--device cpu --fake-gpus N` runs the daemon without CUDA (N fake GPUs in shared memory) for the CPU tests.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import json
import logging
import os
import pickle
import time

logger = logging.getLogger("sglang.pave_ae.uwm")
ALIGN = 256                     # byte alignment of each parameter in a layout buffer


# ---------------------------------------------------------------------------------------------------------- helpers
def layout_of(specs):
    """specs [[name, shape, dtype name]] -> ([[name, offset, nbytes, shape, dtype name]], buffer bytes)."""
    import torch
    out, off = [], 0
    for name, shape, dt in specs:
        n = 1
        for s in shape:
            n *= int(s)
        nb = n * torch.empty((), dtype=getattr(torch, dt)).element_size()
        out.append([name, off, nb, [int(s) for s in shape], dt])
        off += (nb + ALIGN - 1) // ALIGN * ALIGN
    return out, max(off, ALIGN)


def physical_gpu(local_index: int):
    """Physical (nvidia-smi, PCI-bus-ordered) number of this process's CUDA device `local_index`."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is None or vis.strip() == "":
        return local_index
    items = [x.strip() for x in vis.split(",") if x.strip()]
    try:
        return int(items[local_index])
    except (IndexError, ValueError):
        return None


def gpu_uuid(local_index: int):
    import torch
    try:
        return str(torch.cuda.get_device_properties(local_index).uuid)
    except Exception:
        return None


def export_tensor(t) -> str:
    """Handle of a tensor for another process: CUDA IPC (cuda) or a shared-memory file name (cpu tests)."""
    from multiprocessing.reduction import ForkingPickler
    from torch.multiprocessing.reductions import reduce_tensor   # importing torch.multiprocessing registers its reducers
    if t.is_cuda:
        _, args = reduce_tensor(t)
        payload = ("cuda", args)
    else:
        payload = ("cpu", bytes(ForkingPickler.dumps(t)))
    return base64.b64encode(pickle.dumps(payload)).decode()


def import_tensor(blob: str, device_index: int | None = None):
    """Open a handle from export_tensor. CUDA: `device_index` is this process's number of the same GPU (the processes
    see different CUDA_VISIBLE_DEVICES, so the sender's number does not apply here)."""
    from torch.multiprocessing import reductions
    kind, args = pickle.loads(base64.b64decode(blob))
    if kind == "cuda":
        args = list(args)
        args[6] = device_index            # storage_device
        return reductions.rebuild_cuda_tensor(*args)
    return pickle.loads(args)


def _path(p):
    """Model paths are compared as real paths (a staged copy and its link name are the same model)."""
    return os.path.realpath(p) if p else p


def _alive(pid: int) -> bool:
    """A process that exists and is not a zombie (exited PE processes can stay zombies in a container)."""
    try:
        with open(f"/proc/{int(pid)}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError, ValueError):
        return False


class UwmClient:
    def __init__(self, addr: str, timeout_s: float = 600.0):
        import zmq
        self.ctx = zmq.Context.instance()
        self.addr, self.timeout_ms = addr, int(timeout_s * 1000)

    def call(self, op: str, **kw) -> dict:
        import zmq
        s = self.ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        s.setsockopt(zmq.SNDTIMEO, 10000)
        s.connect(self.addr)
        try:
            s.send(json.dumps({"op": op, **kw}).encode())
            rep = json.loads(s.recv())
        finally:
            s.close()
        if not rep.get("ok"):
            raise RuntimeError(f"UWM {op} at {self.addr} failed: {rep.get('error')}")
        return rep


# ---------------------------------------------------------------------------------------------------------- binding
def _swap_data(param, data):
    """Make `param` hold `data` while staying the same Python object with its class and attributes (SGLang's weight
    loaders hang on them; tied weights keep sharing it). `param.data = data` cannot cross meta and real devices."""
    import torch
    cls, attrs = type(param), dict(param.__dict__)
    other = torch.nn.Parameter(data, requires_grad=param.requires_grad)
    torch.utils.swap_tensors(param, other)
    param.__class__ = cls
    param.__dict__.clear()
    param.__dict__.update(attrs)


@contextlib.contextmanager
def params_on_meta(keep_bytes: int = 1 << 22):
    """While building a model: every parameter moves to the meta device as soon as it is registered (its GPU memory
    goes back at once, so the model never takes its full size here); buffers stay real. Yields {id(param): initial
    value} of the parameters of at most keep_bytes (e.g. norms initialised to ones): a host load restores them before
    reading the checkpoint, as a normal load would have them."""
    import torch
    orig = torch.nn.Module.register_parameter
    small = {}

    def register(module, name, param):
        if param is not None and param.device.type != "meta":
            if param.numel() * param.element_size() <= keep_bytes:
                small[id(param)] = param.detach().to("cpu", copy=True)
            _swap_data(param, torch.empty(param.shape, dtype=param.dtype, device="meta"))
        return orig(module, name, param)

    torch.nn.Module.register_parameter = register
    try:
        yield small
    finally:
        torch.nn.Module.register_parameter = orig


def bind_params(model, flat, layout):
    """Point every parameter of `model` at its slice of the layout buffer `flat`."""
    import torch
    params = list(model.named_parameters())
    if [n for n, _ in params] != [x[0] for x in layout]:
        raise RuntimeError("model parameters do not match the layout")
    for (name, p), (_, off, nb, shape, dt) in zip(params, layout):
        _swap_data(p, flat[off:off + nb].view(getattr(torch, dt)).view(shape))
    left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if left:
        raise RuntimeError(f"parameters not bound: {left[:5]}")
    return params


def inside(model, flat) -> bool:
    lo, hi = flat.data_ptr(), flat.data_ptr() + flat.numel()
    return all(lo <= p.data_ptr() < hi or p.numel() == 0 for _, p in model.named_parameters())


# ---------------------------------------------------------------------------------------------------------- daemon
class Daemon:
    def __init__(self, device: str = "cuda", fake_gpus: int = 0):
        import torch
        self.device = device
        self.entries: dict = {}          # (key, dev) -> entry
        if device == "cuda":
            n = torch.cuda.device_count()
            self.phys = [physical_gpu(i) for i in range(n)]
            self.uuids = {u: i for i in range(n) if (u := gpu_uuid(i))}
        else:
            torch.multiprocessing.set_sharing_strategy("file_system")
            self.phys = list(range(fake_gpus))
            self.uuids = {}

    # -- GPUs and buffers
    def _dev(self, uuid=None, phys=None) -> int:
        if uuid and uuid in self.uuids:
            return self.uuids[uuid]
        if phys is not None and int(phys) in self.phys:
            return self.phys.index(int(phys))
        raise RuntimeError(f"GPU uuid={uuid} phys={phys} is not visible to the UWM (it sees {self.phys})")

    def _alloc(self, dev: int, nbytes: int):
        import torch
        if self.device == "cuda":
            return torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{dev}")
        return torch.empty(nbytes, dtype=torch.uint8).share_memory_()

    def _sync(self, *devs):
        if self.device == "cuda":
            import torch
            for d in devs:
                torch.cuda.synchronize(d)

    def _users(self, ent) -> set:
        ent["users"] = {p for p in ent["users"] if _alive(p)}
        return ent["users"]

    def _evict(self, dev: int, keep: str, model: str | None = None):
        """Free unmapped layouts of other keys on GPU dev (one layout per model and GPU)."""
        freed = 0
        for (k, d), ent in list(self.entries.items()):
            if d == dev and k != keep and (model is None or ent["model"] == model) and not self._users(ent):
                freed += ent["nbytes"]
                del self.entries[(k, d)]
        if freed and self.device == "cuda":
            import torch
            torch.cuda.empty_cache()
        return freed

    def _source(self, key: str, not_dev: int):
        """(GPU, entry) of a complete copy of layout `key` on another GPU, or (None, None)."""
        return next(((d, e) for (k, d), e in self.entries.items() if k == key and d != not_dev and e["valid"]),
                    (None, None))

    def _copy_in(self, key: str, dev: int, src_dev, src, meta: dict) -> dict:
        ent = dict(meta, flat=self._alloc(dev, meta["nbytes"]), valid=False, users=set(), t_made=time.time())
        self.entries[(key, dev)] = ent
        if src is not None:
            ent["flat"].copy_(src["flat"])            # GPU to GPU (the driver stages it if peer access is off)
            self._sync(dev, src_dev)
            ent["valid"] = True
        return ent

    # -- operations
    def op_open(self, m):
        t0 = time.time()
        dev = self._dev(m.get("uuid"), m.get("phys"))
        key, nbytes = m["key"], int(m["nbytes"])
        ent = self.entries.get((key, dev))
        if ent is not None and ent["valid"]:
            path = "local"
        elif ent is not None and self._users(ent):
            raise RuntimeError(f"layout {key} on GPU {self.phys[dev]} is being loaded by process {sorted(ent['users'])}")
        else:
            if ent is not None:                       # an incomplete layout left by a worker that died while loading
                del self.entries[(key, dev)]
            freed = self._evict(dev, keep=key, model=_path(m.get("model")))
            src_dev, src = self._source(key, dev)
            meta = {"model": _path(m.get("model")), "tp": m.get("tp"), "rank": m.get("rank"), "nbytes": nbytes,
                    "layout": m.get("layout")}
            try:
                ent = self._copy_in(key, dev, src_dev, src, meta)
            except Exception:
                self.entries.pop((key, dev), None)
                raise
            path = "peer" if src is not None else "host"
            if freed:
                logger.warning("UWM: freed %.2f GB of other layouts on GPU %s", freed / 1e9, self.phys[dev])
        if ent["nbytes"] != nbytes:
            raise RuntimeError(f"layout {key}: {ent['nbytes']} bytes cached, {nbytes} asked")
        ent["users"].add(int(m["pid"]))
        ent["t_used"] = time.time()
        handle = export_tensor(ent["flat"])
        logger.warning("UWM: open %s rank %s/%s on GPU %s by pid %s: %s (%.2f GB, %.3f s)", m.get("model"), m.get("rank"),
                       m.get("tp"), self.phys[dev], m["pid"], path, nbytes / 1e9, time.time() - t0)
        return {"path": path, "handle": handle, "dev_phys": self.phys[dev], "seconds": time.time() - t0}

    def op_commit(self, m):
        dev = self._dev(m.get("uuid"), m.get("phys"))
        ent = self.entries.get((m["key"], dev))
        if ent is None:
            raise RuntimeError(f"commit of unknown layout {m['key']} on GPU {self.phys[dev]}")
        ent["valid"] = True
        return {}

    def op_release(self, m):
        """A worker that opened a layout and then did not use it: forget it as a user (an incomplete layout goes)."""
        dev = self._dev(m.get("uuid"), m.get("phys"))
        ent = self.entries.get((m["key"], dev))
        if ent is not None:
            ent["users"].discard(int(m["pid"]))
            if not ent["valid"] and not self._users(ent):
                del self.entries[(m["key"], dev)]
        return {}

    def op_prefetch(self, m):
        """Copy the cached layouts of `model` (optionally only TP size `tp`) onto GPUs `targets` (physical numbers)."""
        done = []
        keys = sorted({k for (k, d), e in self.entries.items() if e["valid"] and e["model"] == _path(m["model"])
                       and (m.get("tp") is None or e["tp"] == m["tp"]) and (m.get("rank") is None or e["rank"] == m["rank"])})
        for phys in m.get("targets", []):
            dev = self._dev(None, phys)
            for key in keys:
                if (key, dev) in self.entries and self.entries[(key, dev)]["valid"]:
                    done.append({"phys": phys, "key": key, "path": "already"})
                    continue
                t0 = time.time()
                src_dev, src = self._source(key, dev)
                try:
                    self._evict(dev, keep=key, model=src["model"])
                    meta = {k: src[k] for k in ("model", "tp", "rank", "nbytes", "layout")}
                    self._copy_in(key, dev, src_dev, src, meta)
                    done.append({"phys": phys, "key": key, "path": "peer", "seconds": time.time() - t0,
                                 "bytes": src["nbytes"]})
                except Exception as exc:           # e.g. no room on a busy GPU: skip it, the worker loads later
                    self.entries.pop((key, dev), None)
                    done.append({"phys": phys, "key": key, "error": repr(exc)})
        return {"done": done}

    def op_drop(self, m):
        freed, kept = 0, 0
        for (k, d), ent in list(self.entries.items()):
            if m.get("phys") is not None and self.phys[d] != int(m["phys"]):
                continue
            if m.get("key") is not None and k != m["key"]:
                continue
            if self._users(ent) and not m.get("force"):
                kept += 1
                continue
            freed += ent["nbytes"]
            del self.entries[(k, d)]
        if self.device == "cuda":
            import torch
            torch.cuda.empty_cache()
        return {"freed_bytes": freed, "kept_in_use": kept}

    def op_status(self, m):
        return {"gpus": self.phys, "entries": [
            {"key": k, "phys": self.phys[d], "model": e["model"], "tp": e["tp"], "rank": e["rank"], "bytes": e["nbytes"],
             "valid": e["valid"], "users": sorted(self._users(e))} for (k, d), e in sorted(self.entries.items())]}

    def op_ping(self, m):
        return {"pid": os.getpid()}

    def serve(self, host: str, port: int):
        import zmq
        ctx = zmq.Context()
        sock = ctx.socket(zmq.REP)
        sock.bind(f"tcp://{host}:{port}")
        print(f"pave UWM on {host}:{port} pid={os.getpid()} device={self.device} gpus={self.phys}", flush=True)
        while True:
            m = json.loads(sock.recv())
            try:
                if m.get("op") == "shutdown":
                    sock.send(json.dumps({"ok": True}).encode())
                    break
                rep = {"ok": True, **getattr(self, "op_" + m["op"])(m)}
            except Exception as exc:
                rep = {"ok": False, "error": repr(exc)}
            sock.send(json.dumps(rep).encode())
        sock.close(linger=500)
        ctx.term()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7150)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--fake-gpus", type=int, default=0, help="--device cpu: number of fake GPUs (CPU tests)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    Daemon(a.device, a.fake_gpus).serve(a.host, a.port)


if __name__ == "__main__":
    main()
