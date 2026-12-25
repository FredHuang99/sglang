"""Worker-side data plane: request tensors move worker -> worker, never through the orchestrator.

Every worker owns one pinned, shared-memory host pool (the disaggregation runtime's TransferTensorBuffer):
  stage(key, tensors)   GPU -> pinned pool slot, async on a side stream (one D2H copy)
  alloc(key, size)      reserve a slot that a producer will fill
  push(key, dest, off)  copy this worker's slot into another worker's slot:
                          same machine  memmove into the destination's shared-memory pool
                          other machine Mooncake RDMA write (registered pools), or TCP straight into the
                                        destination's pinned pool (recv_into) when Mooncake is unavailable
  load(key, manifest)   pinned slot -> GPU, async (one H2D copy)
Outputs consumed by the same worker (DiT -> VAE on one GPU) also stay in a small GPU cache and are used from
there without any copy. The orchestrator only sends small control messages (who holds what, where to push).
"""
from __future__ import annotations

import collections
import ctypes
import json
import os
import socket
import struct
import threading
import time

_HDR = struct.Struct("<IQQ")      # key length, destination offset, payload size


def transfer_buffer_cls():
    """The disaggregation runtime's pinned shared-memory pool. If the full sglang package cannot be imported (an
    orchestrator-only or test machine), load just its transport files, which need only torch, numpy and zmq."""
    try:
        from sglang.multimodal_gen.runtime.disaggregation.transport.buffer import TransferTensorBuffer
        return TransferTensorBuffer
    except ImportError:
        import importlib
        import pathlib
        import sys
        import types
        root = pathlib.Path(__file__).resolve().parents[2]          # .../python/sglang
        chain = ["sglang", "multimodal_gen", "runtime", "disaggregation", "transport"]
        for i in range(1, len(chain) + 1):
            name = ".".join(chain[:i])
            mod = sys.modules.get(name)
            if mod is None or not getattr(mod, "__path__", None):
                mod = types.ModuleType(name)
                mod.__path__ = [str(root.joinpath(*chain[1:i]))]
                sys.modules[name] = mod
        return importlib.import_module("sglang.multimodal_gen.runtime.disaggregation.transport.buffer").TransferTensorBuffer


def _attach_shm(name: str):
    """Attach to another worker's shared-memory pool without letting this process unlink it at exit."""
    from multiprocessing import resource_tracker, shared_memory
    shm = shared_memory.SharedMemory(name=name)
    try:
        resource_tracker.unregister(shm._name, "shared_memory")   # Python < 3.13 registers attachments too
    except Exception:
        pass
    return shm


class DataPlane:
    def __init__(self, worker_id: str, host_id: str, pool_mb: int, transport: str = "auto", data_host: str = "",
                 ib_device: str | None = None, gpu_cache_items: int = 8, log=print, pin: bool | None = None):
        import torch
        if pin is None:
            pin = torch.cuda.is_available()
        TransferTensorBuffer = transfer_buffer_cls()
        self.worker_id, self.host_id, self.log = worker_id, host_id, log
        self.buf = TransferTensorBuffer(int(pool_mb) << 20, min_block_size=1 << 20, role_name=f"pave-{worker_id}", device="cpu",
                                        shared_memory_backing=True, pin_memory=pin, pin_memory_strict=False)
        self.pool_np = self.buf._pool.numpy()
        self.items: dict[str, dict] = {}           # key -> {"slot", "manifest", "size", "staged_event"}
        self.gpu_cache: collections.OrderedDict = collections.OrderedDict()
        self.gpu_cache_items = gpu_cache_items
        self.lock = threading.Lock()
        self.attached: dict[str, tuple] = {}
        self.stats = collections.Counter()
        self.engine, self.session, self.transport = None, None, "local"
        self.rdma_broken: dict[str, int] = {}
        self.data_host = data_host
        if transport in ("auto", "rdma"):
            try:
                from mooncake.engine import TransferEngine
                eng = TransferEngine()
                if eng.initialize(data_host, "P2PHANDSHAKE", "rdma", ib_device or "") != 0:
                    raise RuntimeError("mooncake initialize failed")
                if eng.register_memory(self.buf.pool_data_ptr, self.buf.pool_size) != 0:
                    raise RuntimeError("mooncake register_memory failed")
                self.engine, self.session, self.transport = eng, f"{data_host}:{eng.get_rpc_port()}", "rdma"
            except Exception as exc:
                if transport == "rdma":
                    raise
                log(f"RDMA unavailable ({exc!r}); using TCP for cross-machine pushes")
        if self.engine is None:
            self.transport = "tcp"
        # The TCP receiver always runs: it is the transport without RDMA, and the fallback if an RDMA write fails.
        self._start_tcp_receiver()

    # ------------------------------------------------------------------ description for peers
    def descriptor(self) -> dict:
        return {"worker": self.worker_id, "host_id": self.host_id, "shm": self.buf.shared_memory_name,
                "pool_ptr": self.buf.pool_data_ptr, "pool_size": self.buf.pool_size, "transport": self.transport,
                "session": self.session, "tcp": getattr(self, "tcp_addr", None),
                "pinned": self.buf.pin_memory_status}

    # ------------------------------------------------------------------ produce / consume
    def stage(self, key: str, tensors: dict, stream=None, keep_on_gpu: bool = False) -> dict:
        """Copy tensors into a pool slot (async on `stream`). Returns {"key","size","manifest"}; call wait_staged()
        before the slot is pushed."""
        import torch
        tensors, zero_dim = self._lift_0d(tensors)
        size = self._size(tensors)
        slot = self.buf.allocate(max(size, 1), key)
        if slot is None:
            raise MemoryError(f"data pool full staging {key} ({size} bytes): {self.buf._allocator.get_stats()}")
        manifest = self.buf.write_tensors_from_gpu(slot, tensors, stream)
        for name, idx in zero_dim:                    # read back as 0-dim (read_tensor reshapes to the stored shape)
            for entry in manifest.get(name, []):
                if entry.get("list_index") == idx:
                    entry["shape"] = []
        event = None
        if any(self._is_cuda(v) for v in tensors.values()):
            event = torch.cuda.Event()
            event.record(stream if stream is not None else torch.cuda.current_stream())
        with self.lock:
            self.items[key] = {"slot": slot, "manifest": manifest, "size": size, "event": event}
        if keep_on_gpu:
            self.gpu_cache[key] = tensors
            while len(self.gpu_cache) > self.gpu_cache_items:
                self.gpu_cache.popitem(last=False)
        self.stats["staged_bytes"] += size
        return {"key": key, "size": size, "manifest": manifest}

    def wait_staged(self, key: str) -> None:
        item = self.items.get(key)
        if item is not None and item.get("event") is not None:
            item["event"].synchronize()
            item["event"] = None

    def alloc(self, key: str, size: int) -> int:
        slot = self.buf.allocate(max(int(size), 1), key)
        if slot is None:
            raise MemoryError(f"data pool full receiving {key} ({size} bytes)")
        with self.lock:
            self.items[key] = {"slot": slot, "manifest": None, "size": int(size), "event": None}
        return slot.offset

    def load(self, key: str, manifest: dict, device, stream=None, from_gpu_cache: bool = True) -> dict:
        if from_gpu_cache and key in self.gpu_cache:
            self.stats["gpu_cache_hits"] += 1
            return dict(self.gpu_cache[key])
        item = self.items.get(key)
        if item is None:
            raise KeyError(f"no data for {key} on {self.worker_id}")
        self.wait_staged(key)
        self.stats["loads"] += 1
        return self.buf.read_tensors_from_manifest(item["slot"], manifest or item["manifest"], device=device, stream=stream)

    def free(self, key: str) -> None:
        self.gpu_cache.pop(key, None)
        with self.lock:
            item = self.items.pop(key, None)
        if item is not None:
            self.buf.free(item["slot"])

    def holds(self) -> list[str]:
        return list(self.items)

    # ------------------------------------------------------------------ push to another worker
    def push(self, key: str, dest: dict, dest_offset: int) -> dict:
        item = self.items.get(key)
        if item is None:
            raise KeyError(f"push of unknown key {key}")
        self.wait_staged(key)
        size = item["size"]
        src_off = item["slot"].offset
        t0 = time.perf_counter()
        if dest["worker"] == self.worker_id:
            ctypes.memmove(self.buf.pool_data_ptr + dest_offset, self.buf.pool_data_ptr + src_off, size)
            how = "self"
        elif dest["host_id"] == self.host_id and dest.get("shm"):
            shm, base = self._attached(dest["shm"])
            ctypes.memmove(base + dest_offset, self.buf.pool_data_ptr + src_off, size)
            how = "shm"
        elif self.transport == "rdma" and dest.get("transport") == "rdma" and not self.rdma_broken.get(dest["worker"]):
            ret = self.engine.transfer_sync_write(dest["session"], self.buf.pool_data_ptr + src_off, dest["pool_ptr"] + dest_offset, size)
            if ret < 0:
                # do not lose the run over one peer's RDMA path: send over TCP from now on to that peer, and count it
                self.rdma_broken[dest["worker"]] = ret
                self.stats["rdma_failures"] += 1
                self.log(f"RDMA write of {key} to {dest['worker']} failed ({ret}); using TCP to that worker from now on")
                self._tcp_send(dest["tcp"], key, dest_offset, memoryview(self.pool_np)[src_off:src_off + size])
                how = "tcp_after_rdma_failure"
            else:
                how = "rdma"
        else:
            self._tcp_send(dest["tcp"], key, dest_offset, memoryview(self.pool_np)[src_off:src_off + size])
            how = "tcp"
        dt = time.perf_counter() - t0
        self.stats[f"push_{how}"] += 1
        self.stats[f"push_{how}_bytes"] += size
        return {"key": key, "bytes": size, "seconds": dt, "how": how}

    def _attached(self, name: str):
        if name not in self.attached:
            import numpy as np
            shm = _attach_shm(name)
            arr = np.ndarray((shm.size,), dtype=np.uint8, buffer=shm.buf)
            self.attached[name] = (shm, int(arr.ctypes.data), arr)
        shm, base, _ = self.attached[name]
        return shm, base

    # ------------------------------------------------------------------ TCP fallback (zero-copy into the pinned pool)
    def _start_tcp_receiver(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.data_host or "0.0.0.0", 0))
        srv.listen(64)
        self.tcp_addr = [self.data_host or socket.gethostbyname(socket.gethostname()), srv.getsockname()[1]]
        self._tcp_conns: dict[tuple, socket.socket] = {}
        self._tcp_locks: dict[tuple, threading.Lock] = {}

        def serve_conn(conn):
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 << 20)
            view = memoryview(self.pool_np)
            try:
                while True:
                    hdr = _recv_exact(conn, _HDR.size)
                    if hdr is None:
                        return
                    klen, off, size = _HDR.unpack(hdr)
                    _recv_exact(conn, klen)
                    got = 0
                    while got < size:
                        n = conn.recv_into(view[off + got:off + size], size - got)
                        if n == 0:
                            return
                        got += n
                    conn.sendall(b"\x01")
            finally:
                conn.close()

        def accept_loop():
            while True:
                conn, _ = srv.accept()
                threading.Thread(target=serve_conn, args=(conn,), daemon=True).start()
        threading.Thread(target=accept_loop, daemon=True, name="dataplane-tcp").start()

    def _tcp_send(self, addr, key: str, off: int, payload: memoryview):
        addr = tuple(addr)
        with self.lock:
            lock = self._tcp_locks.setdefault(addr, threading.Lock())
        with lock:                                   # one push at a time per connection
            conn = self._tcp_conns.get(addr)
            if conn is None:
                conn = socket.create_connection(addr, timeout=60)
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 << 20)
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._tcp_conns[addr] = conn
            k = key.encode()
            conn.sendall(_HDR.pack(len(k), off, len(payload)) + k)
            conn.sendall(payload)
            if _recv_exact(conn, 1) != b"\x01":
                raise RuntimeError(f"TCP push of {key} to {addr} not acknowledged")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _is_cuda(v) -> bool:
        if isinstance(v, (list, tuple)):
            return any(getattr(x, "is_cuda", False) for x in v)
        return getattr(v, "is_cuda", False)

    @staticmethod
    def _lift_0d(tensors: dict):
        """The pool writes a tensor by viewing it as bytes, which a 0-dim tensor (e.g. a scheduler timestep) does not
        allow: store those as shape (1,) and mark them so the manifest restores shape ()."""
        import torch
        out, zero_dim = {}, []
        for name, v in tensors.items():
            if torch.is_tensor(v) and v.dim() == 0:
                out[name] = v.reshape(1)
                zero_dim.append((name, None))
            elif isinstance(v, (list, tuple)):
                items = []
                for i, t in enumerate(v):
                    if torch.is_tensor(t) and t.dim() == 0:
                        items.append(t.reshape(1))
                        zero_dim.append((name, i))
                    else:
                        items.append(t)
                out[name] = items
            else:
                out[name] = v
        return out, zero_dim

    @staticmethod
    def _size(tensors: dict) -> int:
        total = 0
        for v in tensors.values():
            for t in (v if isinstance(v, (list, tuple)) else [v]):
                if t is not None:
                    total = ((total + t.numel() * t.element_size()) + 511) // 512 * 512
        return total

    def close(self):
        for shm, _, _ in self.attached.values():
            try:
                shm.close()
            except Exception:
                pass
        try:
            self.buf.cleanup()
        except Exception:
            pass


def _recv_exact(conn, n: int):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = conn.recv_into(view[got:], n - got)
        if k == 0:
            return None
        got += k
    return bytes(buf)
