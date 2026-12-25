"""Diffusion worker process for PAVE_AE: one per placement.

  role encoder  : CPU text encoder (TE lane): input validation, text encoding, latent preparation, timesteps.
  role denoiser : one GPU, DiT lane only (DiT_SP1_Only).
  role dit_vae  : one GPU, DiT and VAE lanes on their own CUDA streams (DiT_VAE_Comb_SP1), concurrent like the
                  simulator's two lanes of one placement.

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
import dataclasses
import hashlib
import json
import os
import queue
import socket
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import zmq

BIG_ENCODER_FIELDS = ("prompt_embeds", "negative_prompt_embeds", "prompt_attention_mask", "negative_attention_mask",
                      "clip_embedding_pos", "clip_embedding_neg")
CONST_FIELDS = ("negative_prompt_embeds", "negative_attention_mask")   # identical for every request (default negative prompt)
SCHED_PREFIX = "__sched__."


def log(msg: str) -> None:
    print(f"[pave-worker {time.strftime('%H:%M:%S')}] {msg}", flush=True)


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
    kw = dict(model_path=a.model_path, num_gpus=1, disagg_role=a.role, disagg_role_device=a.device,
              dit_cpu_offload=False, vae_cpu_offload=False, text_encoder_cpu_offload=False,
              image_encoder_cpu_offload=False, dit_layerwise_offload=False, warmup=False,
              output_path=a.out_dir, master_port=free_tcp_port())
    if a.weight_load_mode:
        kw["diffusion_weight_load_mode"] = a.weight_load_mode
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


class DiffusionWorker:
    def __init__(self, a):
        self.a = a
        self.outbox: "queue.Queue[dict]" = queue.Queue()
        self.lanes: dict[str, "queue.Queue[Job]"] = {}
        self.jobs: dict[str, Job] = {}
        self.stats = {"jobs": 0, "steps": 0, "errors": 0}
        self.io = ThreadPoolExecutor(max_workers=4, thread_name_prefix="dataplane")
        self.const_staged: dict[str, dict] = {}

    # ------------------------------------------------------------------ start-up
    def load(self):
        import torch
        t0 = time.time()
        if self.a.device == "cpu" or self.a.fake:
            torch.set_num_threads(self.a.cpu_threads or (1 if self.a.fake else os.cpu_count()))
        from .dataplane import DataPlane
        if self.a.fake:            # protocol / data-plane test without a model (tests/fake_e2e.py)
            self.device = torch.device("cpu")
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
            self.gpu = self._start_gpu_worker(GPUWorker)
            self.pipeline = self.gpu.pipeline
            self.device = torch.device("cuda", 0) if self.a.device == "cuda" else torch.device("cpu")
        # A CPU worker does not pin its pool: pinning would open a CUDA context on GPU 0 of its machine.
        self.data = DataPlane(self.a.worker_id, self.a.host_id or socket.gethostname(), self.a.pool_mb, self.a.transport,
                              self.a.data_host, self.a.ib_device, log=log, pin=(self.device.type == "cuda"))
        self.load_s = time.time() - t0
        self.lane_names = {"encoder": ["TE"], "denoiser": ["DiT"], "dit_vae": ["DiT", "VAE"]}[self.a.role]
        log(f"loaded {self.a.model_path} role={self.a.role} device={self.device} fake={self.a.fake} in {self.load_s:.1f}s; "
            f"data plane {self.data.transport} pinned={self.data.buf.pin_memory_status}")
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

    def send(self, header: dict):
        self.outbox.put(header)

    # ------------------------------------------------------------------ lanes
    def _lane_loop(self, lane: str, q: "queue.Queue[Job]"):
        import torch
        stream = torch.cuda.Stream() if self.device.type == "cuda" else None
        if self.a.fake:
            fn = {"TE": self.fake_te, "DiT": self.fake_dit, "VAE": self.fake_vae}[lane]
        else:
            fn = {"TE": self.run_te, "DiT": self.run_dit, "VAE": self.run_vae}[lane]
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
                self.stats["errors"] += 1
                self.send({"op": "error", "job": job.id, "lane": lane, "error": repr(exc), "trace": traceback.format_exc(),
                           "t_start": t0, "t_end": time.time()})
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
        import torch
        from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import extract_transfer_fields
        h = job.header
        t0 = time.time()
        tensors = self._inputs(h, stream)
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
        latents_sha = tensor_hash({"latents": req.latents}) if (h.get("return_latents_hash") and start == 0) else None
        if self.stats["jobs"] < 3:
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
        stop_after = h.get("stop_after_steps")
        events: "queue.Queue" = queue.Queue()
        prev = {"ev": None}

        def watcher():
            while True:
                item = events.get()
                if item is None:
                    return
                step, ev = item
                ev.synchronize()
                self.stats["steps"] += 1
                self.send({"op": "step", "job": job.id, "step": step, "t": time.time()})
        wt = threading.Thread(target=watcher, daemon=True)
        wt.start()

        def on_step(i: int) -> bool:
            if stream is not None:
                ev = torch.cuda.Event()
                ev.record(stream)
                events.put((i + 1, ev))
                if prev["ev"] is not None:
                    prev["ev"].synchronize()          # stay at most one step ahead of the GPU
                prev["ev"] = ev
            else:
                self.send({"op": "step", "job": job.id, "step": i + 1, "t": time.time()})
            return job.pause.is_set() or (stop_after is not None and i + 1 - start >= stop_after)

        pave = {"start_step": start, "scheduler_state": state, "on_step": on_step}
        req.extra["pave"] = pave
        try:
            result = self.gpu.execute_stage_forward([req], ["denoising_stage"], return_req=True)
        finally:
            events.put(None)
        if not hasattr(result, "latents"):
            raise RuntimeError(f"denoising failed: {getattr(result, 'error', result)}")
        if stream is not None:
            stream.synchronize()
        wt.join()
        t1 = time.time()
        req.extra.pop("pave", None)
        if pave.get("paused_at") is not None:
            sched = pave["scheduler_state_out"]
            scal = {k: v for k, v in sched.items() if not (torch.is_tensor(v) or isinstance(v, list))}
            tens = {SCHED_PREFIX + k: v for k, v in sched.items() if torch.is_tensor(v) or isinstance(v, list)}
            tens = {k: ([x if (x is None or torch.is_tensor(x)) else torch.tensor(x) for x in v] if isinstance(v, list) else v)
                    for k, v in tens.items()}
            tens["__resume_latents__"] = pave["latents"]
            out = self.data.stage(h["state_key"], tens, stream)
            freed = self._free_inputs(h, "paused")
            self.send({"op": "paused", "job": job.id, "lane": "DiT", "request_id": h["request_id"], "step": pave["paused_at"],
                       "sched_scalars": scal, "out": out, "freed": freed, "t_start": t0, "t_end": t1,
                       "noise_regenerated": regenerated, "latents_sha": latents_sha})
            return
        out_t, scalars = extract_transfer_fields(result)
        for k in BIG_ENCODER_FIELDS:
            out_t.pop(k, None)
        if self.stats["jobs"] < 3:
            log(f"DiT {h['request_id']}: done, result.latents {list(result.latents.shape)} out {shapes(out_t)}")
        out = self.data.stage(h["out_key"], out_t, stream, keep_on_gpu=True)
        freed = self._free_inputs(h, "done")
        self.send({"op": "done", "job": job.id, "lane": "DiT", "request_id": h["request_id"], "fields": scalars, "out": out,
                   "freed": freed, "t_start": t0, "t_end": t1, "noise_regenerated": regenerated, "latents_sha": latents_sha})

    def run_vae(self, job: Job, stream):
        h = job.header
        t0 = time.time()
        tensors = self._inputs(h, stream)
        req = build_req(h["fields"], tensors)
        if self.stats["jobs"] < 3:
            log(f"VAE {h['request_id']}: in {shapes(tensors)}")
        req.suppress_logs = True
        req.save_output = False
        req.return_file_paths_only = False
        ob = self.gpu.execute_stage_forward([req], ["decoding_stage"])
        if getattr(ob, "error", None) or ob.output is None:
            raise RuntimeError(f"decoding failed: {getattr(ob, 'error', None)}")
        out = ob.output
        if stream is not None:
            stream.synchronize()
        t1 = time.time()
        freed = self._free_inputs(h, "done")
        self.send({"op": "done", "job": job.id, "lane": "VAE", "request_id": h["request_id"], "shape": list(out.shape),
                   "freed": freed, "t_start": t0, "t_end": t1})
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

    def fake_dit(self, job: Job, stream):
        import torch
        h = job.header
        t0 = time.time()
        tensors = self._inputs(h, stream)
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
        stop_after = h.get("stop_after_steps")
        for i in range(start, 50):
            time.sleep(step_s)
            latents = latents + (i + 1) * 1e-3
            self.stats["steps"] += 1
            self.send({"op": "step", "job": job.id, "step": i + 1, "t": time.time()})
            if i + 1 < 50 and (job.pause.is_set() or (stop_after is not None and i + 1 - start >= stop_after)):
                tens = {"__resume_latents__": latents, SCHED_PREFIX + "model_outputs": [None, latents * 0.5],
                        SCHED_PREFIX + "last_sample": latents.clone()}
                out = self.data.stage(h["state_key"], tens)
                freed = self._free_inputs(h, "paused")
                self.send({"op": "paused", "job": job.id, "lane": "DiT", "request_id": h["request_id"], "step": i + 1,
                           "sched_scalars": {"_step_index": i + 1, "lower_order_nums": 2}, "out": out, "freed": freed,
                           "t_start": t0, "t_end": time.time()})
                return
        out = self.data.stage(h["out_key"], {"latents": latents}, keep_on_gpu=True)
        freed = self._free_inputs(h, "done")
        self.send({"op": "done", "job": job.id, "lane": "DiT", "request_id": h["request_id"], "fields": h["fields"],
                   "out": out, "freed": freed, "t_start": t0, "t_end": time.time()})

    def fake_vae(self, job: Job, stream):
        h = job.header
        t0 = time.time()
        tensors = self._inputs(h, stream)
        time.sleep(float(h.get("fake_s", 0.005)))
        lat = tensors["latents"].contiguous()
        digest = hashlib.sha256(lat.numpy().tobytes()).hexdigest()
        freed = self._free_inputs(h, "done")
        self.send({"op": "done", "job": job.id, "lane": "VAE", "request_id": h["request_id"], "shape": list(lat.shape),
                   "freed": freed, "t_start": t0, "t_end": time.time()})
        self.send({"op": "video", "job": job.id, "request_id": h["request_id"], "sha256": digest, "sample": None})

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
                              "t": time.time()}).encode())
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
        sock.close()
        ctx.term()
        self.data.close()


def main(argv=None):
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
    a = ap.parse_args(argv)
    if a.device is None:
        a.device = "cpu" if a.role == "encoder" else "cuda"
    if not a.fake:
        # SGLang diffusion picks its platform when its modules are first imported; a CPU encoder must say so before
        # that (its launcher sets the same variable before spawning a role process).
        os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = "cpu" if a.device == "cpu" else "cuda"
    w = DiffusionWorker(a)
    w.load()
    w.serve()


if __name__ == "__main__":
    main()
