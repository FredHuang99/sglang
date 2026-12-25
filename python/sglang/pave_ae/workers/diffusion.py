"""Diffusion worker process for PAVE_AE: one per placement.

  role encoder  : CPU text encoder (TE lane). Runs the encoder-affinity stages (input validation, text encoding,
                  latent preparation, timestep preparation) and returns the request's tensors.
  role denoiser : one GPU, DiT lane only (DiT_SP1_Only).
  role dit_vae  : one GPU, DiT lane and VAE lane (DiT_VAE_Comb_SP1); the two lanes run concurrently on their own
                  CUDA streams, as the simulator's two lanes of one placement do.

The worker connects a DEALER socket (identity = worker id) to the orchestrator's ROUTER and announces "ready" after
loading. Jobs: {"op": "run", "job", "lane", ...} + tensor frames. Replies: "step" (DiT progress after each
denoising step, after a stream sync so the time is when the GPU finished it), "done", "paused" (DiT stopped at a
step boundary; latents + multistep solver state attached) and "error".

python -m sglang.pave_ae.workers.diffusion --worker-id ID --orchestrator tcp://host:port --role dit_vae \
    --model-path PATH [--device cuda|cpu] [--out-dir DIR] [--master-port P]
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import queue
import threading
import time
import traceback

import zmq

from .codec import pack, unpack

BIG_ENCODER_FIELDS = ("prompt_embeds", "negative_prompt_embeds", "prompt_attention_mask", "negative_attention_mask",
                      "clip_embedding_pos", "clip_embedding_neg")
SCHED_PREFIX = "__sched__."


def log(msg: str) -> None:
    print(f"[pave-worker {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------------------------- model set-up
def build_server_args(a):
    from sglang.multimodal_gen.runtime.server_args import ServerArgs
    kw = dict(model_path=a.model_path, num_gpus=1, disagg_role=a.role, disagg_role_device=a.device,
              dit_cpu_offload=False, vae_cpu_offload=False, text_encoder_cpu_offload=False,
              image_encoder_cpu_offload=False, dit_layerwise_offload=False, warmup=False,
              output_path=a.out_dir, master_port=a.master_port)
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


class Job:
    def __init__(self, header: dict, frames: list):
        self.header, self.frames = header, frames
        self.id = header["job"]
        self.lane = header["lane"]
        self.pause = threading.Event()
        self.received = time.time()


class DiffusionWorker:
    def __init__(self, a):
        self.a = a
        self.outbox: "queue.Queue[list]" = queue.Queue()
        self.lanes: dict[str, "queue.Queue[Job]"] = {}
        self.jobs: dict[str, Job] = {}
        self.samples_saved = 0
        self.stats = {"jobs": 0, "steps": 0, "errors": 0}

    # ------------------------------------------------------------------ start-up
    def load(self):
        import torch
        t0 = time.time()
        if self.a.device == "cpu":
            torch.set_num_threads(self.a.cpu_threads or os.cpu_count())
        from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
        self.server_args = build_server_args(self.a)
        self.gpu = GPUWorker(local_rank=0, rank=0, master_port=self.a.master_port, server_args=self.server_args)
        self.pipeline = self.gpu.pipeline
        self.device = torch.device("cuda", 0) if self.a.device == "cuda" else torch.device("cpu")
        self.load_s = time.time() - t0
        stages = list(self.pipeline._stage_name_mapping)
        self.lane_names = {"encoder": ["TE"], "denoiser": ["DiT"], "dit_vae": ["DiT", "VAE"]}[self.a.role]
        log(f"loaded {self.a.model_path} role={self.a.role} device={self.device} stages={stages} in {self.load_s:.1f}s")
        for lane in self.lane_names:
            q: "queue.Queue[Job]" = queue.Queue()
            self.lanes[lane] = q
            threading.Thread(target=self._lane_loop, args=(lane, q), name=f"lane-{lane}", daemon=True).start()

    # ------------------------------------------------------------------ lanes
    def _lane_loop(self, lane: str, q: "queue.Queue[Job]"):
        import torch
        stream = torch.cuda.Stream() if self.device.type == "cuda" else None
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
                    stream.synchronize()
                else:
                    fn(job, None)
                self.stats["jobs"] += 1
            except Exception as exc:  # report, keep serving
                self.stats["errors"] += 1
                self.send({"op": "error", "job": job.id, "lane": lane, "error": repr(exc), "trace": traceback.format_exc(),
                           "t_start": t0, "t_end": time.time()})
            finally:
                self.jobs.pop(job.id, None)

    def send(self, header: dict, tensors: dict | None = None, frames: list | None = None):
        msg = pack(header, tensors) if frames is None else [json.dumps(header).encode()] + frames
        self.outbox.put(msg)

    def sampling_request(self, h: dict):
        from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
        from sglang.multimodal_gen.runtime.entrypoints.utils import prepare_request
        kw = dict(prompt=h["prompt"], seed=int(h["seed"]), height=int(h["height"]), width=int(h["width"]),
                  num_frames=int(h["num_frames"]), num_inference_steps=int(h["num_inference_steps"]),
                  request_id=str(h["request_id"]), save_output=False)
        if h.get("guidance_scale") is not None:
            kw["guidance_scale"] = float(h["guidance_scale"])
        if h.get("negative_prompt") is not None:
            kw["negative_prompt"] = h["negative_prompt"]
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
        self.send({"op": "done", "job": job.id, "lane": "TE", "request_id": h["request_id"], "fields": scalars,
                   "t_start": t0, "t_end": time.time()}, tensors)

    def run_dit(self, job: Job, stream):
        import torch
        from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import extract_transfer_fields
        h = job.header
        t0 = time.time()
        _, tensors = unpack(job.frames, device=self.device)
        sched_tensors = {k[len(SCHED_PREFIX):]: tensors.pop(k) for k in list(tensors) if k.startswith(SCHED_PREFIX)}
        resume_latents = tensors.pop("__resume_latents__", None)
        req = build_req(h["fields"], tensors)
        req.suppress_logs = True
        scheduler = self.pipeline.get_module("scheduler")
        scheduler.set_timesteps(int(req.num_inference_steps), device=self.device)
        start = int(h.get("start_step", 0))
        state = None
        if start:
            if resume_latents is None:
                raise RuntimeError("resume without latents")
            req.latents = resume_latents
            state = dict(h["sched_scalars"])
            state.update(sched_tensors)
        stop_after = h.get("stop_after_steps")   # warm-up: run a few steps then stop

        def on_step(i: int) -> bool:
            if stream is not None:
                stream.synchronize()
            self.stats["steps"] += 1
            self.send({"op": "step", "job": job.id, "step": i + 1, "t": time.time()})
            return job.pause.is_set() or (stop_after is not None and i + 1 - start >= stop_after)

        pave = {"start_step": start, "scheduler_state": state, "on_step": on_step}
        req.extra["pave"] = pave
        result = self.gpu.execute_stage_forward([req], ["denoising_stage"], return_req=True)
        if not hasattr(result, "latents"):
            raise RuntimeError(f"denoising failed: {getattr(result, 'error', result)}")
        req.extra.pop("pave", None)
        if pave.get("paused_at") is not None:
            sched = pave["scheduler_state_out"]
            scal = {k: v for k, v in sched.items() if not (torch.is_tensor(v) or isinstance(v, list))}
            tens = {SCHED_PREFIX + k: v for k, v in sched.items() if torch.is_tensor(v) or isinstance(v, list)}
            tens = {k: ([x if torch.is_tensor(x) else (torch.tensor(x) if x is not None else None) for x in v] if isinstance(v, list) else v)
                    for k, v in tens.items()}
            tens["__resume_latents__"] = pave["latents"]
            self.send({"op": "paused", "job": job.id, "lane": "DiT", "request_id": h["request_id"], "step": pave["paused_at"],
                       "sched_scalars": scal, "t_start": t0, "t_end": time.time()}, tens)
            return
        tensors, scalars = extract_transfer_fields(result)
        for k in BIG_ENCODER_FIELDS:
            tensors.pop(k, None)
        self.send({"op": "done", "job": job.id, "lane": "DiT", "request_id": h["request_id"], "fields": scalars,
                   "t_start": t0, "t_end": time.time()}, tensors)

    def run_vae(self, job: Job, stream):
        import torch
        h = job.header
        t0 = time.time()
        _, tensors = unpack(job.frames, device=self.device)
        req = build_req(h["fields"], tensors)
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
        frames_u8 = (out.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu()
        digest = hashlib.sha256(frames_u8.numpy().tobytes()).hexdigest()
        saved = None
        if h.get("save_sample") and self.a.out_dir:
            saved = self.save_sample(out, h)
        self.send({"op": "done", "job": job.id, "lane": "VAE", "request_id": h["request_id"], "sha256": digest,
                   "shape": list(out.shape), "sample": saved, "t_start": t0, "t_end": t1})

    def save_sample(self, out, h):
        try:
            from sglang.multimodal_gen.configs.pipeline_configs.base import DataType  # noqa: F401
        except Exception:
            DataType = None
        os.makedirs(self.a.out_dir, exist_ok=True)
        path = os.path.join(self.a.out_dir, f"req{h['request_id']}.mp4")
        try:
            import imageio
            v = out[0] if out.dim() == 5 else out
            v = (v.float().clamp(0, 1) * 255).round().to("cpu").byte()   # C, T, H, W
            frames = v.permute(1, 2, 3, 0).numpy()
            imageio.mimsave(path, list(frames), fps=int(h.get("fps", 16)))
            return path
        except Exception as exc:
            log(f"sample save failed: {exc!r}")
            return None

    # ------------------------------------------------------------------ I/O loop (main thread owns the socket)
    def serve(self):
        ctx = zmq.Context()
        sock = ctx.socket(zmq.DEALER)
        sock.setsockopt(zmq.IDENTITY, self.a.worker_id.encode())
        sock.setsockopt(zmq.LINGER, 1000)
        sock.connect(self.a.orchestrator)
        sock.send_multipart([json.dumps({"op": "ready", "worker": self.a.worker_id, "role": self.a.role, "pid": os.getpid(),
                                         "load_s": self.load_s, "lanes": self.lane_names, "t": time.time()}).encode()])
        poller = zmq.Poller()
        poller.register(sock, zmq.POLLIN)
        running = True
        while running:
            for s, _ in poller.poll(2):
                frames = sock.recv_multipart(copy=False)
                header = json.loads(bytes(frames[0].buffer))
                op = header.get("op")
                if op == "run":
                    job = Job(header, frames)
                    self.jobs[job.id] = job
                    self.lanes[job.lane].put(job)
                elif op == "pause":
                    job = self.jobs.get(header["job"])
                    if job is not None:
                        job.pause.set()
                elif op == "ping":
                    self.send({"op": "pong", "t": time.time(), "stats": self.stats, "inflight": len(self.jobs)})
                elif op == "shutdown":
                    running = False
            while True:
                try:
                    msg = self.outbox.get_nowait()
                except queue.Empty:
                    break
                sock.send_multipart(msg, copy=False)
        sock.close()
        ctx.term()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--orchestrator", required=True, help="tcp://host:port of the orchestrator ROUTER")
    ap.add_argument("--role", required=True, choices=("encoder", "denoiser", "dit_vae"))
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--device", default=None, choices=("cuda", "cpu"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--master-port", type=int, default=29600)
    ap.add_argument("--cpu-threads", type=int, default=None)
    ap.add_argument("--weight-load-mode", default=None)
    ap.add_argument("--attention-backend", default=None)
    ap.add_argument("--server-args-json", default=None, help="extra ServerArgs fields as JSON")
    a = ap.parse_args(argv)
    if a.device is None:
        a.device = "cpu" if a.role == "encoder" else "cuda"
    w = DiffusionWorker(a)
    w.load()
    w.serve()


if __name__ == "__main__":
    main()
