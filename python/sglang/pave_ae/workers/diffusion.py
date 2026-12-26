"""Diffusion worker process for PAVE_AE: one per placement.

  role encoder  : CPU text encoder (TE lane): input validation, text encoding, latent preparation, timesteps.
  role denoiser : DiT lane only (DiT_SP<n>_Only).
  role dit_vae  : DiT and VAE lanes (DiT_VAE_Comb_SP<n>_Only).

DiT and VAE take turns on a DiT+VAE worker: one job at a time, a VAE job first; a VAE job that arrives during a DiT
job runs at that DiT's next denoising step boundary (it waits at most one step; the DiT waits for it). Running them
concurrently on two CUDA streams of one GPU saves nothing: measured on an RTX 5090 (HY-W21, 480x832x81), a VAE during a
DiT hid 5.5% of its time, ran 2.5x slower than alone, and the DiT still lost about the VAE's time alone.

n GPUs (--sp n, the SP2/SP4 templates): one process per GPU. This process is rank 0, the leader (control socket, data
plane); it starts ranks 1..n-1, the followers, with the same arguments. Every rank runs every job, through SGLang's
sequence parallelism: the DiT's attention is split over the n GPUs (Ulysses), the VAE decode by height (parallel
decode). The leader announces each job to the followers (a small pickled header over the group's CPU/gloo group, the
input tensors over its GPU/NCCL group) and, at every denoising step boundary, tells them whether to stop there (pause)
and whether to run a VAE job first. So all ranks issue the same collectives in the same order on one communicator.
An error inside that lockstep, or a rank that exits, ends the whole worker (the backend sees the error or the exit).

Control: a DEALER socket (identity = worker id) to the orchestrator's ROUTER; small JSON messages only.
Data: workers/dataplane.py — inputs are read from this worker's pinned pool (or its GPU cache), outputs are staged
into it; the orchestrator tells workers to alloc / push / free. A lane reports "done" as soon as its compute has
finished (the copy-out continues in the background), so transfers never add to a lane's busy time.

Progress: after each denoising step the worker records a CUDA event; a watcher thread reports the step when the
GPU has finished it. The loop runs at most one step ahead of the GPU, so a pause request stops the request at the
boundary of the step the GPU is executing (the simulator's "next step boundary").

Messages in : run, pause, alloc, push, free, ping, shutdown
Messages out: ready, step, done, paused, video, error, alloc_ok, pushed, pong
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import zmq

BIG_ENCODER_FIELDS = ("prompt_embeds", "negative_prompt_embeds", "prompt_attention_mask", "negative_attention_mask",
                      "clip_embedding_pos", "clip_embedding_neg")
CONST_FIELDS = ("negative_prompt_embeds", "negative_attention_mask")   # identical for every request (default negative prompt)
SCHED_PREFIX = "__sched__."
SP_HEARTBEAT_S = 30.0       # an idle n-GPU leader tells its followers so this often (their wait never times out)
SP_CHECKS = 3               # n-GPU worker: the ranks compare their results of the first jobs (every job in fake mode)
_EXIT = object()
_RANK = 0


def log(msg: str) -> None:
    who = "pave-worker" if _RANK == 0 else f"pave-worker r{_RANK}"
    print(f"[{who} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def shapes(tensors: dict) -> str:
    """Compact field -> shape listing for the worker log (one line per job)."""
    out = []
    for k, v in tensors.items():
        if hasattr(v, "shape"):
            out.append(f"{k}{list(v.shape)}")
        elif isinstance(v, (list, tuple)) and v and hasattr(v[0], "shape"):
            out.append(f"{k}[{len(v)}x{list(v[0].shape)}]")
    return " ".join(out)


def free_tcp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def build_server_args(a):
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    kw = dict(model_path=a.model_path, num_gpus=a.sp, disagg_role=a.role, disagg_role_device=a.device,
              dit_cpu_offload=False, vae_cpu_offload=False, text_encoder_cpu_offload=False,
              image_encoder_cpu_offload=False, dit_layerwise_offload=False, warmup=False,
              output_path=a.out_dir, master_port=a.sp_port or free_tcp_port())
    if a.sp > 1:                 # all GPUs of the worker in one Ulysses group (no ring, TP or CFG parallelism)
        kw.update(sp_degree=a.sp, ulysses_degree=a.sp, ring_degree=1, tp_size=1)
    if a.weight_load_mode:
        kw["diffusion_weight_load_mode"] = a.weight_load_mode
        if a.weight_load_mode == "rank0-broadcast":      # rank 0 reads; the others receive over the SP group
            kw["diffusion_weight_broadcast_components"] = ["transformer", "vae"]
    if a.attention_backend:
        kw["attention_backend"] = a.attention_backend
    kw.update(json.loads(a.server_args_json or "{}"))
    return ServerArgs.from_kwargs(**kw)


def build_req(scalars: dict, tensors: dict):
    """Rebuild a Req from transferred fields (same as the disaggregation scheduler's _build_disagg_req)."""
    import torch
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    scalars = dict(scalars)
    req = object.__new__(Req)
    for f in dataclasses.fields(Req):
        if f.default is not dataclasses.MISSING:
            object.__setattr__(req, f.name, f.default)
        elif f.default_factory is not dataclasses.MISSING:
            object.__setattr__(req, f.name, f.default_factory())
    object.__setattr__(req, "sampling_params", SamplingParams())
    for key in [k for k in scalars if k.startswith("_extra_")]:
        req.extra[key[len("_extra_"):]] = scalars.pop(key)
    for key, value in scalars.items():
        setattr(req, key, value)
    for key, value in tensors.items():
        setattr(req, key, value)
    seed = scalars.get("seed")
    if seed is not None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        req.generator = gen
    return req


def tensor_hash(tensors: dict) -> str:
    import torch
    h = hashlib.sha256()
    for name in sorted(tensors):
        v = tensors[name]
        for t in (v if isinstance(v, (list, tuple)) else [v]):
            if t is not None:
                h.update(name.encode())
                h.update(t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


class Job:
    def __init__(self, header: dict):
        self.header = header
        self.id = header["job"]
        self.lane = header["lane"]
        self.pause = threading.Event()


class SpGroup:
    """Leader -> follower channel of an n-GPU worker. obj(): a pickled object over the group's CPU (gloo) group.
    tensors(): a dict of tensors / lists of tensors (None entries allowed), sent as bytes (any dtype) over its device
    group (NCCL; in fake mode gloo, where every tensor is on the CPU). Rank 0 sends, the others receive."""

    def __init__(self, rank: int, world: int, cpu_group, dev_group, src: int, device):
        self.rank, self.world, self.cpu_group, self.dev_group, self.src, self.device = \
            rank, world, cpu_group, dev_group, src, device

    def obj(self, obj=None):
        import pickle

        import torch
        import torch.distributed as dist
        if self.rank == 0:
            data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
            dist.broadcast(torch.tensor([len(data)], dtype=torch.int64), src=self.src, group=self.cpu_group)
            dist.broadcast(torch.frombuffer(bytearray(data), dtype=torch.uint8), src=self.src, group=self.cpu_group)
            return obj
        size = torch.zeros(1, dtype=torch.int64)
        dist.broadcast(size, src=self.src, group=self.cpu_group)
        buf = torch.empty(int(size.item()), dtype=torch.uint8)
        dist.broadcast(buf, src=self.src, group=self.cpu_group)
        return pickle.loads(buf.numpy().tobytes())

    def _bcast(self, flat_u8, device_type: str) -> None:
        import torch.distributed as dist
        dist.broadcast(flat_u8, src=self.src, group=self.cpu_group if device_type == "cpu" else self.dev_group)

    def tensors(self, tensors: dict | None = None) -> dict | None:
        """Leader: send `tensors`; None tells the followers that the job is dropped (they get None). Followers:
        receive; tensors that were on a GPU at the leader land on this rank's GPU."""
        import torch
        if self.rank == 0:
            if tensors is None:
                self.obj(None)
                return None
            spec, flat = [], []
            for name, value in tensors.items():
                if value is None:
                    spec.append((name, None))
                    continue
                many = isinstance(value, (list, tuple))
                metas = []
                for t in (list(value) if many else [value]):
                    if t is None:
                        metas.append(None)
                        continue
                    if not torch.is_tensor(t):
                        raise TypeError(f"{name}: {type(t).__name__} is not a tensor")
                    metas.append((tuple(t.shape), str(t.dtype).replace("torch.", ""), t.device.type))
                    flat.append(t)
                spec.append((name, (many, metas)))
            self.obj(spec)
            for t in flat:
                if t.numel():
                    self._bcast(t.detach().contiguous().reshape(-1).view(torch.uint8), t.device.type)
            return tensors
        spec = self.obj()
        if spec is None:
            return None
        out = {}
        for name, entry in spec:
            if entry is None:
                out[name] = None
                continue
            many, metas = entry
            vals = []
            for m in metas:
                if m is None:
                    vals.append(None)
                    continue
                shape, dtype, device_type = m
                t = torch.empty(shape, dtype=getattr(torch, dtype),
                                device=torch.device("cpu") if device_type == "cpu" else self.device)
                if t.numel():
                    self._bcast(t.reshape(-1).view(torch.uint8), device_type)
                vals.append(t)
            out[name] = vals if many else vals[0]
        return out

    def agree(self, value: int, what: str) -> None:
        """Every rank holds the same value (else every rank raises)."""
        import torch
        import torch.distributed as dist
        t = torch.tensor([value, -value], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.cpu_group)
        hi, lo = int(t[0]), -int(t[1])
        if hi != value or lo != value:
            raise RuntimeError(f"rank {self.rank}: the ranks disagree on {what} (mine {value}, range {lo}..{hi})")

    def barrier(self) -> None:
        import torch.distributed as dist
        dist.barrier(group=self.cpu_group)


class StepReporter:
    """Leader: report each denoising step once the GPU has finished it, and keep the host at most one step ahead of
    the GPU (so a pause takes effect at the boundary of the step the GPU is executing). Without a CUDA stream (CPU,
    fake mode) a step is reported when the loop reaches its boundary."""

    def __init__(self, worker, job: Job, stream):
        self.w, self.job, self.stream = worker, job, stream
        self.prev = None
        self.events: "queue.Queue" = queue.Queue()
        self.thread = None
        if stream is not None:
            self.thread = threading.Thread(target=self._watch, daemon=True)
            self.thread.start()

    def _watch(self):
        while True:
            item = self.events.get()
            if item is None:
                return
            step, ev = item
            ev.synchronize()
            self.w.stats["steps"] += 1
            self.w.send({"op": "step", "job": self.job.id, "step": step, "t": time.time()})

    def __call__(self, i: int) -> None:
        if self.stream is None:
            self.w.stats["steps"] += 1
            self.w.send({"op": "step", "job": self.job.id, "step": i + 1, "t": time.time()})
            return
        import torch
        ev = torch.cuda.Event()
        ev.record(self.stream)
        self.events.put((i + 1, ev))
        if self.prev is not None:
            self.prev.synchronize()          # stay at most one step ahead of the GPU
        self.prev = ev

    def stop(self):
        self.events.put(None)

    def join(self):
        if self.thread is not None:
            self.thread.join()


def _follower_guard(leader_pid: int) -> None:
    """A follower must not outlive its leader (which may be killed with SIGKILL)."""
    import ctypes
    import signal
    try:
        ctypes.CDLL(None, use_errno=True).prctl(1, int(signal.SIGKILL), 0, 0, 0)     # PR_SET_PDEATHSIG
    except Exception:
        pass

    def watch():
        while True:
            if os.getppid() != leader_pid:
                os._exit(1)
            time.sleep(1.0)
    if os.getppid() != leader_pid:
        os._exit(1)
    threading.Thread(target=watch, name="leader-watch", daemon=True).start()


class DiffusionWorker:
    def __init__(self, a):
        self.a = a
        self.rank = int(a.rank)
        self.sp = int(a.sp)
        self.leader = self.rank == 0
        self.turns = self.sp > 1 or a.role == "dit_vae"      # one job loop (_job_loop) instead of a thread per lane
        self.outbox: "queue.Queue[dict]" = queue.Queue()
        self.lanes: dict[str, "queue.Queue[Job]"] = {}
        self.jobs: dict[str, Job] = {}
        self.stats = {"jobs": 0, "steps": 0, "errors": 0}
        self.io = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dataplane")
        self.const_staged: dict[str, dict] = {}
        # n-GPU worker
        self.group: SpGroup | None = None
        self.followers: dict[int, subprocess.Popen] = {}
        self.inbox: "queue.Queue | None" = None
        self.pending = {"DiT": deque(), "VAE": deque()}
        self.jobs_end = False
        self.job_thread = None
        self.sp_checks_left = SP_CHECKS
        self.vae_thread: ThreadPoolExecutor | None = None
        self._vae_stream = None

    # ------------------------------------------------------------------ start-up
    def load(self):
        import torch
        t0 = time.time()
        if self.a.device == "cpu" or self.a.fake:
            torch.set_num_threads(self.a.cpu_threads or (1 if self.a.fake else os.cpu_count()))
        if self.sp > 1 and self.leader:
            self._start_followers()
        from .dataplane import DataPlane
        if self.a.fake:            # protocol / data-plane test without a model (tests/fake_e2e.py)
            self.device = torch.device("cpu")
            if self.sp > 1:
                import datetime
                import torch.distributed as dist
                dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{self.a.sp_port}", rank=self.rank,
                                        world_size=self.sp, timeout=datetime.timedelta(seconds=600))
                self.group = SpGroup(self.rank, self.sp, dist.group.WORLD, dist.group.WORLD, 0, self.device)
        else:
            # Same per-process set-up as SGLang's own scheduler process (run_scheduler_process + Scheduler.__init__):
            # logger, CUDA arch, and the global server args that pipeline stages and loaders read.
            from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
            from sglang.multimodal_gen.runtime.server_args import set_global_server_args
            from sglang.multimodal_gen.runtime.utils.logging_utils import configure_logger, globally_suppress_loggers
            self.server_args = build_server_args(self.a)
            configure_logger(self.server_args)
            globally_suppress_loggers()
            if self.a.device == "cuda":
                from sglang.multimodal_gen.runtime.utils.common import set_cuda_arch
                set_cuda_arch()
            set_global_server_args(self.server_args)
            if self.sp > 1:          # all ranks meet at the leader's rendezvous port (TCP store on 127.0.0.1)
                self.gpu = GPUWorker(local_rank=self.rank, rank=self.rank, master_port=self.a.sp_port,
                                     server_args=self.server_args)
            else:
                self.gpu = self._start_gpu_worker(GPUWorker)
            self.pipeline = self.gpu.pipeline
            self.device = torch.device("cuda", self.rank) if self.a.device == "cuda" else torch.device("cpu")
            if self.sp > 1:
                g = self.gpu.sp_group
                if g.world_size != self.sp:
                    raise RuntimeError(f"sequence-parallel group has {g.world_size} ranks, expected {self.sp}")
                self.group = SpGroup(self.rank, self.sp, g.cpu_group, g.device_group, g.ranks[0], self.device)
        self.lane_names = {"encoder": ["TE"], "denoiser": ["DiT"], "dit_vae": ["DiT", "VAE"]}[self.a.role]
        if self.turns:
            self.vae_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lane-VAE")
        if self.sp > 1:
            self.group.barrier()     # every rank has its model
        self.load_s = time.time() - t0
        if not self.leader:
            log(f"loaded {self.a.model_path} role={self.a.role} rank {self.rank}/{self.sp} device={self.device} "
                f"fake={self.a.fake} in {self.load_s:.1f}s")
            return
        # A CPU worker does not pin its pool: pinning would open a CUDA context on GPU 0 of its machine.
        self.data = DataPlane(self.a.worker_id, self.a.host_id or socket.gethostname(), self.a.pool_mb, self.a.transport,
                              self.a.data_host, self.a.ib_device, log=log, pin=(self.device.type == "cuda"))
        self.load_s = time.time() - t0
        log(f"loaded {self.a.model_path} role={self.a.role} device={self.device} fake={self.a.fake} "
            f"{'gpus=' + str(self.sp) + ' (sequence parallel) ' if self.sp > 1 else ''}in {self.load_s:.1f}s; "
            f"data plane {self.data.transport} pinned={self.data.buf.pin_memory_status}")
        if self.turns:
            self.inbox = queue.Queue()
            for lane in self.lane_names:
                self.lanes[lane] = self.inbox
            self.job_thread = threading.Thread(target=self._job_loop, name="jobs", daemon=True)
            self.job_thread.start()
            return
        for lane in self.lane_names:
            q: "queue.Queue[Job]" = queue.Queue()
            self.lanes[lane] = q
            threading.Thread(target=self._lane_loop, args=(lane, q), name=f"lane-{lane}", daemon=True).start()

    def _start_gpu_worker(self, GPUWorker):
        """GPUWorker with a rendezvous port chosen here, at the moment of use (single-rank process group on
        127.0.0.1). A port picked elsewhere can be taken by the time it is bound; on EADDRINUSE pick another."""
        last = None
        for _ in range(5):
            port = free_tcp_port()
            self.server_args.master_port = port          # the value GPUWorker and ServerArgs consumers both see
            try:
                return GPUWorker(local_rank=0, rank=0, master_port=port, server_args=self.server_args)
            except Exception as exc:                     # torch.distributed.DistNetworkError on a taken port
                if "EADDRINUSE" not in str(exc) and "address already in use" not in str(exc).lower():
                    raise
                last = exc
                log(f"rendezvous port {port} was taken; retrying with another")
        raise last

    def _start_followers(self):
        """Leader of an n-GPU worker: start ranks 1..n-1 (same module and arguments; they share this process group,
        so the agent's kill reaches them) and watch them. A taken rendezvous port makes the start-up fail with
        EADDRINUSE in the log, which the backend answers with a fresh launch."""
        spec = getattr(sys.modules.get("__main__"), "__spec__", None)
        if spec is None or not spec.name:
            raise RuntimeError("an n-GPU worker must be started as python -m <package>.workers.diffusion")
        self.a.sp_port = free_tcp_port()
        base = [sys.executable, "-m", spec.name] + list(self.a.argv)
        for r in range(1, self.sp):
            self.followers[r] = subprocess.Popen(base + ["--rank", str(r), "--sp-port", str(self.a.sp_port),
                                                         "--leader-pid", str(os.getpid())], stdin=subprocess.DEVNULL)
        log(f"started ranks 1..{self.sp - 1} (pids {[p.pid for p in self.followers.values()]}); "
            f"rendezvous port {self.a.sp_port}")
        threading.Thread(target=self._watch_followers, name="sp-monitor", daemon=True).start()

    def _watch_followers(self):
        while True:
            for r, p in self.followers.items():
                code = p.poll()
                if code is not None:
                    msg = f"rank {r} of this {self.sp}-GPU worker exited with code {code}"
                    log(msg + "; stopping the worker")
                    for jid, job in list(self.jobs.items()):
                        self.send({"op": "error", "job": jid, "lane": job.lane, "error": msg, "trace": "",
                                   "t_start": time.time(), "t_end": time.time()})
                    time.sleep(1.0)              # the I/O thread sends the errors
                    os._exit(1)
            time.sleep(0.5)

    def _fatal(self, job: Job | None, exc: BaseException):
        """An error inside the ranks' lockstep: they may no longer agree on what comes next, so the worker stops (the
        leader reports the job's error first; the agent then reaps every rank)."""
        tb = traceback.format_exc()
        log(f"fatal ({'leader' if self.leader else 'rank ' + str(self.rank)}): {exc!r}\n{tb}")
        if self.leader and job is not None:
            self.send({"op": "error", "job": job.id, "lane": job.lane, "error": f"{self.sp}-GPU worker stopped: {exc!r}",
                       "trace": tb, "t_start": time.time(), "t_end": time.time()})
            time.sleep(1.0)
        os._exit(1)

    def send(self, header: dict):
        self.outbox.put(header)

    def _job_error(self, job: Job, exc: BaseException, t0: float):
        self.stats["errors"] += 1
        self.send({"op": "error", "job": job.id, "lane": job.lane, "error": repr(exc), "trace": traceback.format_exc(),
                   "t_start": t0, "t_end": time.time()})

    # ------------------------------------------------------------------ one-GPU lanes
    def _lane_loop(self, lane: str, q: "queue.Queue[Job]"):
        import torch
        stream = torch.cuda.Stream() if self.device.type == "cuda" else None
        if self.a.fake and lane == "TE":
            fn = self.fake_te
        else:
            fn = {"TE": self.run_te, "DiT": self.run_dit}[lane]
        while True:
            job = q.get()
            if job is None:
                return
            t0 = time.time()
            try:
                if stream is not None:
                    with torch.cuda.stream(stream):
                        fn(job, stream)
                else:
                    fn(job, None)
                self.stats["jobs"] += 1
            except Exception as exc:
                self._job_error(job, exc, t0)
            finally:
                self.jobs.pop(job.id, None)

    def _inputs(self, h: dict, stream) -> dict:
        tensors = {}
        for inp in h.get("inputs", []):
            t = self.data.load(inp["key"], inp.get("manifest"), self.device, stream)
            for old, new in (inp.get("rename") or {}).items():
                if old in t:
                    t[new] = t.pop(old)
            if inp.get("only"):
                t = {k: v for k, v in t.items() if k in inp["only"]}
            tensors.update(t)
        return tensors

    def _free_inputs(self, h: dict, outcome: str) -> list[str]:
        """Free inputs consumed by this job. inp["free"]: "done" (only if the job finished, e.g. TE output for a
        DiT that may still pause), "always" (resume state, DiT output for VAE), "never" (shared constants)."""
        freed = []
        for inp in h.get("inputs", []):
            mode = inp.get("free", "never")
            if mode == "always" or (mode == "done" and outcome == "done"):
                self.data.free(inp["key"])
                freed.append(inp["key"])
        return freed

    def sampling_request(self, h: dict):
        from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
        from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
        kw = dict(prompt=h["prompt"], seed=int(h["seed"]), height=int(h["height"]), width=int(h["width"]),
                  num_frames=int(h["num_frames"]), num_inference_steps=int(h["num_inference_steps"]),
                  request_id=str(h["request_id"]), save_output=False)
        if h.get("guidance_scale") is not None:
            kw["guidance_scale"] = float(h["guidance_scale"])
        sp = SamplingParams.from_user_sampling_params_args(self.server_args.model_path, server_args=self.server_args, **kw)
        req = prepare_request(server_args=self.server_args, sampling_params=sp)
        req.suppress_logs = True
        return req

    def run_te(self, job: Job, stream):
        from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import extract_transfer_fields
        h = job.header
        t0 = time.time()
        req = self.sampling_request(h)
        out = self.gpu.execute_forward([req], return_req=True)
        if not hasattr(out, "latents"):
            raise RuntimeError(f"text encoding failed: {getattr(out, 'error', out)}")
        tensors, scalars = extract_transfer_fields(out)
        t1 = time.time()
        if h.get("regen_noise"):
            tensors.pop("latents", None)
        const = {k: tensors.pop(k) for k in CONST_FIELDS if k in tensors} if h.get("cache_const") else {}
        reply = {"op": "done", "job": job.id, "lane": "TE", "request_id": h["request_id"], "fields": scalars,
                 "t_start": t0, "t_end": t1}
        if const:
            ckey = "const:" + tensor_hash(const)
            if ckey not in self.const_staged:
                self.const_staged[ckey] = self.data.stage(ckey, const)
            reply["const"] = self.const_staged[ckey]
        if self.stats["jobs"] < 3:
            log(f"TE {h['request_id']}: out {shapes(tensors)} const {shapes(const)}")
        reply["out"] = self.data.stage(h["out_key"], tensors)
        if h.get("return_latents_hash") and "latents" in tensors:
            reply["latents_sha"] = tensor_hash({"latents": tensors["latents"]})
        self.send(reply)

    def run_dit(self, job: Job, stream):
        """DiT-only worker on one GPU: the whole DiT job on this lane."""
        h = job.header
        t0 = time.time()
        tensors = self._inputs(h, stream)
        rep = StepReporter(self, job, stream)
        start, stop_after = int(h.get("start_step", 0)), h.get("stop_after_steps")

        def decide(i: int) -> bool:
            rep(i)
            return job.pause.is_set() or (stop_after is not None and i + 1 - start >= stop_after)
        try:
            outcome = self._dit_compute(h, tensors, decide)
        finally:
            rep.stop()
        if stream is not None:
            stream.synchronize()
        rep.join()
        self._dit_report(job, h, t0, time.time(), outcome, stream)

    # ------------------------------------------------------------------ DiT and VAE compute (every rank) and reports (leader)
    def _dit_compute(self, h: dict, tensors: dict, decide) -> dict:
        """Denoise; decide(i) is called at every step boundary (True: stop there). Returns the outcome: paused_at
        (step) with sched_scalars and the state tensors, or the output tensors and fields."""
        if self.a.fake:
            return self._fake_dit_compute(h, tensors, decide)
        import torch
        from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import extract_transfer_fields
        sched_tensors = {k[len(SCHED_PREFIX):]: tensors.pop(k) for k in list(tensors) if k.startswith(SCHED_PREFIX)}
        resume_latents = tensors.pop("__resume_latents__", None)
        req = build_req(h["fields"], tensors)
        req.suppress_logs = True
        start = int(h.get("start_step", 0))
        regenerated = False
        if start == 0 and getattr(req, "latents", None) is None:
            from sglang.multimodal_gen.runtime.pipelines_core.stages.latent_preparation import LatentPreparationStage
            stage = LatentPreparationStage(self.pipeline.get_module("scheduler"), self.pipeline.get_module("transformer"))
            req = stage.forward(req, self.server_args)       # same seeded CPU generator as the encoder: identical noise
            regenerated = True
        latents_sha = tensor_hash({"latents": req.latents}) if (self.leader and h.get("return_latents_hash") and start == 0) else None
        if self.leader and self.stats["jobs"] < 3:
            log(f"DiT {h['request_id']}: start {start} latents {list(req.latents.shape) if req.latents is not None else None} "
                f"regenerated {regenerated}")
        scheduler = self.pipeline.get_module("scheduler")
        scheduler.set_timesteps(int(req.num_inference_steps), device=self.device)
        state = None
        if start:
            if resume_latents is None:
                raise RuntimeError("resume without latents")
            req.latents = resume_latents
            state = dict(h["sched_scalars"])
            state.update(sched_tensors)
        pave = {"start_step": start, "scheduler_state": state, "on_step": decide}
        req.extra["pave"] = pave
        result = self.gpu.execute_stage_forward([req], ["denoising_stage"], return_req=True)
        req.extra.pop("pave", None)
        if not hasattr(result, "latents"):
            raise RuntimeError(f"denoising failed: {getattr(result, 'error', result)}")
        if pave.get("paused_at") is not None:
            sched = pave["scheduler_state_out"]
            scal = {k: v for k, v in sched.items() if not (torch.is_tensor(v) or isinstance(v, list))}
            tens = {SCHED_PREFIX + k: v for k, v in sched.items() if torch.is_tensor(v) or isinstance(v, list)}
            tens = {k: ([x if (x is None or torch.is_tensor(x)) else torch.tensor(x) for x in v] if isinstance(v, list) else v)
                    for k, v in tens.items()}
            tens["__resume_latents__"] = pave["latents"]
            return {"paused_at": pave["paused_at"], "sched_scalars": scal, "state": tens, "regenerated": regenerated,
                    "latents_sha": latents_sha}
        out_t, scalars = extract_transfer_fields(result)
        for k in BIG_ENCODER_FIELDS:
            out_t.pop(k, None)
        if self.leader and self.stats["jobs"] < 3:
            log(f"DiT {h['request_id']}: done, result.latents {list(result.latents.shape)} out {shapes(out_t)}")
        return {"paused_at": None, "out": out_t, "fields": scalars, "regenerated": regenerated, "latents_sha": latents_sha}

    def _dit_report(self, job: Job, h: dict, t0: float, t1: float, outcome: dict, stream):
        if outcome["paused_at"] is not None:
            out = self.data.stage(h["state_key"], outcome["state"], stream)
            freed = self._free_inputs(h, "paused")
            self.send({"op": "paused", "job": job.id, "lane": "DiT", "request_id": h["request_id"],
                       "step": outcome["paused_at"], "sched_scalars": outcome["sched_scalars"], "out": out, "freed": freed,
                       "t_start": t0, "t_end": t1, "noise_regenerated": outcome["regenerated"],
                       "latents_sha": outcome["latents_sha"]})
            return
        out = self.data.stage(h["out_key"], outcome["out"], stream, keep_on_gpu=True)
        freed = self._free_inputs(h, "done")
        self.send({"op": "done", "job": job.id, "lane": "DiT", "request_id": h["request_id"], "fields": outcome["fields"],
                   "out": out, "freed": freed, "t_start": t0, "t_end": t1, "noise_regenerated": outcome["regenerated"],
                   "latents_sha": outcome["latents_sha"]})

    def _vae_compute(self, h: dict, tensors: dict):
        if self.a.fake:
            return self._fake_vae_compute(h, tensors)
        req = build_req(h["fields"], tensors)
        if self.leader and self.stats["jobs"] < 3:
            log(f"VAE {h['request_id']}: in {shapes(tensors)}")
        req.suppress_logs = True
        req.save_output = False
        req.return_file_paths_only = False
        ob = self.gpu.execute_stage_forward([req], ["decoding_stage"])
        if getattr(ob, "error", None) or ob.output is None:
            raise RuntimeError(f"decoding failed: {getattr(ob, 'error', None)}")
        return ob.output

    def _gpu_peak(self) -> dict:
        """Peak GPU memory of this process so far (PyTorch's allocator), for sizing checks such as W22 on 32 GB cards."""
        import torch
        dev = getattr(self, "device", None)
        if self.a.fake or dev is None or getattr(dev, "type", "cpu") != "cuda":
            return {}
        free, total = torch.cuda.mem_get_info(dev)
        return {"gpu_peak_alloc_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2),
                "gpu_peak_reserved_gb": round(torch.cuda.max_memory_reserved(dev) / 2**30, 2),
                "gpu_free_gb": round(free / 2**30, 2), "gpu_total_gb": round(total / 2**30, 2)}

    def _vae_report(self, job: Job, h: dict, t0: float, t1: float, out):
        digest = None
        if self.a.fake:      # before the input is freed: the fake "video" is the input latents (maybe a view of the pool)
            digest = hashlib.sha256(out.contiguous().numpy().tobytes()).hexdigest()
        freed = self._free_inputs(h, "done")
        self.send({"op": "done", "job": job.id, "lane": "VAE", "request_id": h["request_id"], "shape": list(out.shape),
                   "freed": freed, "t_start": t0, "t_end": t1, **self._gpu_peak()})
        if digest is not None:
            self.send({"op": "video", "job": job.id, "request_id": h["request_id"], "sha256": digest, "sample": None})
        else:
            self.io.submit(self._digest_and_save, out, h, job.id)

    def _digest_and_save(self, out, h, job_id):
        """Off the lane: SHA-256 of the decoded uint8 frames, and an mp4 for the first few requests."""
        import torch
        frames_u8 = (out.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu()
        digest = hashlib.sha256(frames_u8.numpy().tobytes()).hexdigest()
        saved = None
        if h.get("save_sample") and self.a.out_dir:
            try:
                import imageio
                os.makedirs(self.a.out_dir, exist_ok=True)
                saved = os.path.join(self.a.out_dir, f"req{h['request_id']}.mp4")
                v = frames_u8[0] if frames_u8.dim() == 5 else frames_u8
                imageio.mimsave(saved, list(v.permute(1, 2, 3, 0).numpy()), fps=int(h.get("fps", 16)))
            except Exception as exc:
                log(f"sample save failed: {exc!r}")
                saved = None
        self.send({"op": "video", "job": job_id, "request_id": h["request_id"], "sha256": digest, "sample": saved})

    # ------------------------------------------------------------------ DiT+VAE workers and n-GPU workers: the job loop (leader)
    def _next_job(self, wait_s: float | None = None, vae_only: bool = False):
        """Move arrived jobs to the pending lists and return the next one: a VAE job first (it is short, and its
        request is otherwise finished), else a DiT job (not with vae_only: at a DiT step boundary). None: nothing
        within wait_s (None: no waiting); _EXIT after a shutdown once nothing is pending."""
        deadline = None if wait_s is None else time.time() + wait_s

        def accept(j):
            if j is None:
                self.jobs_end = True
            else:
                self.pending[j.lane].append(j)
        while True:
            while True:
                try:
                    accept(self.inbox.get_nowait())
                except queue.Empty:
                    break
            if self.pending["VAE"]:
                return self.pending["VAE"].popleft()
            if vae_only:
                return None
            if self.pending["DiT"]:
                return self.pending["DiT"].popleft()
            if self.jobs_end:
                return _EXIT
            left = None if deadline is None else deadline - time.time()
            if left is None or left <= 0:
                return None
            try:
                accept(self.inbox.get(timeout=left))
            except queue.Empty:
                return None

    def _job_loop(self):
        """One job at a time, a VAE job first; a VAE job that arrives during a DiT job runs at its next step boundary.
        n GPUs: each job is announced to the followers and run with them; a failure of that lockstep (a broadcast, a
        collective inside the model) stops the worker. A job whose inputs cannot be read, or whose result cannot be
        staged, fails alone; on one GPU so does a job whose compute fails."""
        import torch
        stream = None
        job = None
        try:
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)
                stream = torch.cuda.Stream(self.device)
            while True:
                job = self._next_job(wait_s=SP_HEARTBEAT_S)
                if job is _EXIT:
                    if self.group is not None:
                        self.group.obj({"op": "exit"})
                    return
                if job is None:
                    if self.group is not None:
                        self.group.obj({"op": "noop"})
                    continue
                try:
                    if job.lane == "VAE":
                        if self.group is not None:
                            self.group.obj({"op": "job", "lane": "VAE", "h": job.header})
                        self._on_vae_thread(self._vae_lead, job)
                    else:
                        with (torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()):
                            self._dit_turn(job, stream)
                finally:
                    self.jobs.pop(job.id, None)
                job = None
        except BaseException as exc:
            self._fatal(job if isinstance(job, Job) else None, exc)

    def _dit_turn(self, job: Job, stream):
        h = job.header
        t0 = time.time()
        try:
            tensors = self._inputs(h, stream)
        except Exception as exc:                           # the job's own error: nothing announced yet
            self._job_error(job, exc, t0)
            return
        rep = StepReporter(self, job, stream)
        start, stop_after = int(h.get("start_step", 0)), h.get("stop_after_steps")

        def decide(i: int) -> bool:
            rep(i)
            stop = job.pause.is_set() or (stop_after is not None and i + 1 - start >= stop_after)
            vae = self._next_job(vae_only=True)
            if self.group is not None:
                self.group.obj({"op": "step", "i": i, "stop": stop, "vae": vae.header if vae is not None else None})
            if vae is not None:
                if stream is not None:
                    stream.synchronize()     # this step's kernels (and collectives) are done before the VAE's start
                self._vae_turn(vae)
            return stop
        try:
            if self.group is not None:
                self.group.obj({"op": "job", "lane": "DiT", "h": h})
                self.group.tensors(tensors)
            outcome = self._dit_compute(h, tensors, decide)
            if stream is not None:
                stream.synchronize()
            self._sp_check(outcome, "the denoised latents")
        except Exception as exc:
            if self.group is not None:
                self._fatal(job, exc)
            rep.stop()
            self._job_error(job, exc, t0)
            return
        rep.stop()
        rep.join()
        try:
            self._dit_report(job, h, t0, time.time(), outcome, stream)
            self.stats["jobs"] += 1
        except Exception as exc:
            self._job_error(job, exc, t0)

    def _vae_turn(self, job: Job):
        """At a DiT step boundary (n GPUs: announced in the step message): run the VAE job now."""
        try:
            self._on_vae_thread(self._vae_lead, job)
        finally:
            self.jobs.pop(job.id, None)

    def _vae_lead(self, job: Job):
        h = job.header
        t0 = time.time()
        stream = self._vae_stream
        try:
            tensors = self._inputs(h, stream)
        except Exception as exc:
            if self.group is not None:
                self.group.tensors(None)                # the followers drop the job too
            self._job_error(job, exc, t0)
            return
        try:
            if self.group is not None:
                self.group.tensors(tensors)
            out = self._vae_compute(h, tensors)
            if stream is not None:
                stream.synchronize()
            self._sp_check(out, "the decoded video")
        except Exception as exc:
            if self.group is not None:
                self._fatal(job, exc)
            self._job_error(job, exc, t0)
            return
        try:
            self._vae_report(job, h, t0, time.time(), out)
            self.stats["jobs"] += 1
        except Exception as exc:
            self._job_error(job, exc, t0)

    # ------------------------------------------------------------------ n-GPU worker: followers
    def follow(self):
        import torch
        stream = None
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
            stream = torch.cuda.Stream(self.device)
        try:
            while True:
                msg = self.group.obj()
                op = msg.get("op")
                if op == "noop":
                    continue
                if op == "exit":
                    log(f"rank {self.rank}: exit")
                    return
                if op != "job":
                    raise RuntimeError(f"rank {self.rank}: unexpected message from the leader: {msg!r}")
                if msg["lane"] == "DiT":
                    with (torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()):
                        self._dit_follow(msg["h"], stream)
                else:
                    self._on_vae_thread(self._vae_follow, msg["h"])
                self.stats["jobs"] += 1
        except BaseException as exc:
            self._fatal(None, exc)

    def _dit_follow(self, h: dict, stream):
        tensors = self.group.tensors()
        if tensors is None:
            return

        def decide(i: int) -> bool:
            msg = self.group.obj()
            if msg.get("op") != "step" or msg.get("i") != i:
                raise RuntimeError(f"rank {self.rank} at step boundary {i} got {msg!r} from the leader")
            if msg["vae"] is not None:
                if stream is not None:
                    stream.synchronize()
                self._on_vae_thread(self._vae_follow, msg["vae"])
            return bool(msg["stop"])
        outcome = self._dit_compute(h, tensors, decide)
        if stream is not None:
            stream.synchronize()
        self._sp_check(outcome, "the denoised latents")

    def _vae_follow(self, h: dict):
        tensors = self.group.tensors()
        if tensors is None:
            return
        out = self._vae_compute(h, tensors)
        if self._vae_stream is not None:
            self._vae_stream.synchronize()
        self._sp_check(out, "the decoded video")

    # ------------------------------------------------------------------ the VAE thread; n-GPU result checks
    def _on_vae_thread(self, fn, *args):
        """Run fn on this rank's VAE thread (own CUDA stream and thread-local state: autocast, grad mode) and wait for
        it. VAE jobs run there, also at a DiT step boundary, while the DiT's thread waits."""
        return self.vae_thread.submit(self._in_vae_context, fn, *args).result()

    def _in_vae_context(self, fn, *args):
        import torch
        if self.device.type != "cuda":
            return fn(*args)
        if self._vae_stream is None:
            torch.cuda.set_device(self.device)
            self._vae_stream = torch.cuda.Stream(self.device)
        with torch.cuda.stream(self._vae_stream):
            return fn(*args)

    def _sp_check(self, result, what: str) -> None:
        """The ranks computed the same result (every job in fake mode; the first SP_CHECKS jobs on GPUs)."""
        if self.group is None:
            return
        if not self.a.fake:
            if self.sp_checks_left <= 0:
                return
            self.sp_checks_left -= 1
        if isinstance(result, dict):            # a DiT outcome
            t = result["state"]["__resume_latents__"] if result["paused_at"] is not None else result["out"]["latents"]
        else:
            t = result
        digest = hashlib.sha256(t.detach().float().contiguous().cpu().numpy().tobytes()).hexdigest()
        self.group.agree(int(digest[:15], 16), what)

    # ------------------------------------------------------------------ fake model (same protocol, data path and pause logic)
    @staticmethod
    def fake_noise(seed: int):
        import torch
        g = torch.Generator().manual_seed(int(seed))
        return torch.randn([1, 16, 4, 8, 8], generator=g)

    def fake_te(self, job: Job, stream):
        import torch
        h = job.header
        t0 = time.time()
        time.sleep(float(h.get("fake_s", 0.01)))
        seed = int(h["seed"])
        g = torch.Generator().manual_seed(seed + 1)
        tensors = {"prompt_embeds": [torch.randn([1, 64, 32], generator=g).to(torch.bfloat16)],
                   "negative_prompt_embeds": [torch.ones([1, 64, 32], dtype=torch.bfloat16)],
                   "latents": self.fake_noise(seed), "timesteps": torch.arange(50, dtype=torch.float32)}
        scalars = {"seed": seed, "num_inference_steps": 50, "height": int(h["height"]), "width": int(h["width"]),
                   "num_frames": int(h["num_frames"]), "prompt_chars": len(h.get("prompt", ""))}
        if h.get("regen_noise"):
            tensors.pop("latents")
        const = {k: tensors.pop(k) for k in CONST_FIELDS if k in tensors} if h.get("cache_const") else {}
        reply = {"op": "done", "job": job.id, "lane": "TE", "request_id": h["request_id"], "fields": scalars,
                 "t_start": t0, "t_end": time.time()}
        if const:
            ckey = "const:" + tensor_hash(const)
            if ckey not in self.const_staged:
                self.const_staged[ckey] = self.data.stage(ckey, const)
            reply["const"] = self.const_staged[ckey]
        reply["out"] = self.data.stage(h["out_key"], tensors)
        self.send(reply)

    def _fake_dit_compute(self, h: dict, tensors: dict, decide) -> dict:
        import torch
        start = int(h.get("start_step", 0))
        if "prompt_embeds" not in tensors or "negative_prompt_embeds" not in tensors:
            raise RuntimeError(f"fake DiT is missing prompt embeddings: {sorted(tensors)}")
        if start:
            latents = tensors["__resume_latents__"]
            if int(h["sched_scalars"]["_step_index"]) != start:
                raise RuntimeError("resume state is at another step")
            if not torch.equal(tensors[SCHED_PREFIX + "last_sample"], latents):
                raise RuntimeError("resume solver state does not match the latents")
        else:
            latents = tensors.get("latents")
            if latents is None:
                latents = self.fake_noise(int(h["fields"]["seed"]))
        step_s = float(h.get("fake_step_s", 0.002))
        for i in range(start, 50):
            time.sleep(step_s)
            latents = latents + (i + 1) * 1e-3
            if decide(i) and i + 1 < 50:
                state = {"__resume_latents__": latents, SCHED_PREFIX + "model_outputs": [None, latents * 0.5],
                         SCHED_PREFIX + "last_sample": latents.clone()}
                return {"paused_at": i + 1, "sched_scalars": {"_step_index": i + 1, "lower_order_nums": 2}, "state": state,
                        "regenerated": False, "latents_sha": None}
        return {"paused_at": None, "out": {"latents": latents}, "fields": h["fields"], "regenerated": False,
                "latents_sha": None}

    def _fake_vae_compute(self, h: dict, tensors: dict):
        time.sleep(float(h.get("fake_s", 0.005)))
        return tensors["latents"]

    # ------------------------------------------------------------------ data-plane commands (off the I/O thread)
    def _alloc(self, h):
        try:
            off = self.data.alloc(h["key"], h["size"])
            self.send({"op": "alloc_ok", "msg": h["msg"], "key": h["key"], "offset": off})
        except Exception as exc:
            self.send({"op": "alloc_ok", "msg": h["msg"], "key": h["key"], "error": repr(exc)})

    def _push(self, h):
        try:
            res = self.data.push(h["key"], h["dest"], int(h["dest_offset"]))
            if h.get("free_after"):
                self.data.free(h["key"])
            self.send({"op": "pushed", "msg": h["msg"], **res})
        except Exception as exc:
            self.send({"op": "pushed", "msg": h["msg"], "key": h["key"], "error": repr(exc), "trace": traceback.format_exc()})

    # ------------------------------------------------------------------ I/O loop (main thread owns the socket)
    def serve(self):
        ctx = zmq.Context()
        sock = ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, self.a.worker_id.encode())
        sock.setsockopt(zmq.LINGER, 1000)
        sock.connect(self.a.orchestrator)
        sock.send(json.dumps({"op": "ready", "worker": self.a.worker_id, "role": self.a.role, "pid": os.getpid(),
                              "load_s": self.load_s, "lanes": self.lane_names, "data": self.data.descriptor(),
                              "gpus": self.sp, "t": time.time()}).encode())
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        running = True
        while running:
            if poller.poll(1):
                while True:
                    try:
                        raw = sock.recv(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    h = json.loads(raw)
                    op = h.get("op")
                    if op == "run":
                        job = Job(h)
                        self.jobs[job.id] = job
                        self.lanes[job.lane].put(job)
                    elif op == "pause":
                        job = self.jobs.get(h["job"])
                        if job is not None:
                            job.pause.set()
                    elif op == "alloc":
                        self.io.submit(self._alloc, h)
                    elif op == "push":
                        self.io.submit(self._push, h)
                    elif op == "free":
                        keys = h["keys"]
                        if keys == ["*"]:      # start of a run: drop the previous run's request data, keep constants
                            keys = [k for k in self.data.holds() if not k.startswith("const:")]
                            self.data.gpu_cache.clear()
                        for k in keys:
                            self.data.free(k)
                    elif op == "ping":
                        self.send({"op": "pong", "t": time.time(), "stats": self.stats, "inflight": len(self.jobs),
                                   "holds": len(self.data.items), "data_stats": dict(self.data.stats)})
                    elif op == "shutdown":
                        running = False
            while True:
                try:
                    msg = self.outbox.get_nowait()
                except queue.Empty:
                    break
                sock.send(json.dumps(msg).encode())
        if self.job_thread is not None:          # the followers leave with the leader
            self.inbox.put(None)
            self.job_thread.join(timeout=10.0)
        sock.close()
        ctx.term()
        self.data.close()


def main(argv=None):
    global _RANK
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--orchestrator", required=True, help="tcp://host:port of the orchestrator ROUTER")
    ap.add_argument("--role", required=True, choices=("encoder", "denoiser", "dit_vae"))
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--device", default=None, choices=("cuda", "cpu"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--master-port", type=int, default=0, help="ignored: the worker picks its own rendezvous port")
    ap.add_argument("--cpu-threads", type=int, default=None)
    ap.add_argument("--weight-load-mode", default=None)
    ap.add_argument("--attention-backend", default=None)
    ap.add_argument("--server-args-json", default=None, help="extra ServerArgs fields as JSON")
    ap.add_argument("--host-id", default=None, help="same value on workers of one machine (shared-memory pushes)")
    ap.add_argument("--data-host", default="", help="this machine's address on the data network (RDMA/TCP)")
    ap.add_argument("--ib-device", default=None)
    ap.add_argument("--transport", default="auto", choices=("auto", "rdma", "tcp"))
    ap.add_argument("--pool-mb", type=int, default=2048)
    ap.add_argument("--fake", action="store_true", help="no model: tiny tensors and timed sleeps (protocol test)")
    ap.add_argument("--sp", type=int, default=1, help="GPUs of this worker (sequence parallelism over all of them); "
                                                      "this process is rank 0 and starts the other ranks")
    ap.add_argument("--rank", type=int, default=0, help=argparse.SUPPRESS)         # set by the leader for its followers
    ap.add_argument("--sp-port", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--leader-pid", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.argv = argv
    if a.device is None:
        a.device = "cpu" if a.role == "encoder" else "cuda"
    if a.sp < 1 or not 0 <= a.rank < a.sp:
        ap.error(f"--sp {a.sp} / --rank {a.rank}")
    if a.sp > 1 and a.role == "encoder":
        ap.error("--sp applies to the DiT roles")
    _RANK = a.rank
    if a.rank:
        _follower_guard(a.leader_pid)
    if not a.fake:
        # SGLang diffusion picks its platform when its modules are first imported; a CPU encoder must say so before
        # that (its launcher sets the same variable before spawning a role process).
        os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = "cpu" if a.device == "cpu" else "cuda"
    w = DiffusionWorker(a)
    w.load()
    if a.rank:
        w.follow()
    else:
        w.serve()


if __name__ == "__main__":
    main()
