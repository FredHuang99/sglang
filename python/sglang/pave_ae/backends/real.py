"""RealBackend: workers on GPUs.

Placement -> worker process (started through the node agent):
  PE_TP1_Only / PE_TP2_Only      SGLang server (cuda graphs for batch size 1, one running request, no prefix cache)
  DiT_VAE_Comb_SP1_Only          diffusion worker, role dit_vae (DiT and VAE lanes on one GPU)
  DiT_SP1_Only                   diffusion worker, role denoiser
  TE_CPU                         diffusion worker, role encoder, on the CPU of cluster["cpu_te_node"]

Request data path, all through the orchestrator (tensors forwarded as raw frames, no pickling):
  PE  : random input token ids (seeded by request id) of the listed length; greedy decoding; exactly the listed
        rewrite length (min = max new tokens, EOS ignored); streamed token counts are the progress. A migrated
        request is aborted and re-prefilled elsewhere with its prompt plus the tokens it already produced.
  TE  : encodes the rewritten prompt -> prompt embeddings, initial latents, timesteps.
  DiT : denoises; reports each finished step; on pause returns latents + multistep solver state at the step boundary.
  VAE : decodes; returns the SHA-256 of the video's uint8 frames; the first few requests also save an mp4.

Every job is logged with orchestrator and worker wall times (backend/jobs.jsonl) next to the engine journal.
"""
from __future__ import annotations

import asyncio
import itertools
import json
import os
import random
import time
from pathlib import Path

import zmq
import zmq.asyncio

from pave_sim.osdi.run import PIPELINES

from ..workers.codec import header_of
from .base import Backend

TEMPLATE_ROLE = {"DiT_VAE_Comb_SP1_Only": "dit_vae", "DiT_SP1_Only": "denoiser", "TE_CPU": "encoder"}
PE_TEMPLATES = {"PE_TP1_Only": 1, "PE_TP2_Only": 2}
GENERATOR_KEY = {"wan2.1-t2v-1.3b": "W21", "wan2.2-ti2v-5b": "W22"}


def merge_frames(*messages: list, header: dict) -> list:
    """Concatenate the tensor frames of several packed messages under one new header."""
    specs, lens, payload = [], {}, []
    for frames in messages:
        if not frames:
            continue
        h = header_of(frames)
        specs += h.get("tensors", [])
        lens.update(h.get("list_lengths", {}))
        payload += list(frames[1:])
    return [json.dumps(dict(header, tensors=specs, list_lengths=lens)).encode()] + payload


def input_ids(seed: int, request_id: int, n: int) -> list[int]:
    rng = random.Random(f"pave-ae-{seed}-{request_id}")
    return [rng.randrange(1000, 30000) for _ in range(n)]


class AgentClient:
    def __init__(self, ctx, host: str, port: int):
        self.addr = f"tcp://{host}:{port}"
        self.sock = ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(self.addr)
        self.pending: dict[int, asyncio.Future] = {}
        self.ids = itertools.count()
        self.reader = None

    def start(self):
        self.reader = asyncio.ensure_future(self._read())

    async def _read(self):
        while True:
            raw = await self.sock.recv()
            m = json.loads(raw)
            fut = self.pending.pop(m.get("msg_id"), None)
            if fut is not None and not fut.done():
                fut.set_result(m)

    async def call(self, op: str, timeout: float = 600.0, **kw) -> dict:
        mid = next(self.ids)
        fut = asyncio.get_running_loop().create_future()
        self.pending[mid] = fut
        await self.sock.send(json.dumps({"op": op, "msg_id": mid, **kw}).encode())
        m = await asyncio.wait_for(fut, timeout)
        if not m.get("ok"):
            raise RuntimeError(f"agent {self.addr} {op} failed: {m.get('error')}")
        return m


class WorkerHandle:
    def __init__(self, key, raw, node, kind, wid):
        self.key, self.raw, self.node, self.kind, self.id = key, raw, node, kind, wid
        self.port = None
        self.url = None
        self.ready = asyncio.get_event_loop().create_future()
        self.spawn_reply = None
        self.ready_info = None
        self.active_jobs: set[str] = set()
        self.alive = True
        self.physical_uid = None


class RealBackend(Backend):
    name = "real"
    pool: dict = {}            # placement key -> WorkerHandle, reused across runs in one process
    shared: dict = {}          # ctx, router, agents (process-wide)

    def __init__(self, clock, cluster: dict, out_dir: Path, pipeline: str):
        super().__init__(clock)
        self.cfg = cluster
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = pipeline
        self.P = PIPELINES[pipeline]
        from ..experiment import settings_file
        st = settings_file()
        self.seed = int(cluster.get("prompt_seed", 0))
        video = dict(cluster.get("video", {}).get(GENERATOR_KEY[self.P["generator"]], {}))
        self.video = {"height": 480, "width": 832, "num_frames": 81, "num_inference_steps": 50, **video}
        self.models = cluster["models"]
        self.by_physical: dict[str, WorkerHandle] = {}
        self.tasks: set[asyncio.Task] = set()
        self.data: dict[int, dict] = {}            # per request: pe_ids, pe_text, te, dit, resume
        self.jobs: dict[str, dict] = {}            # job id -> state
        self.joblog = open(self.out_dir / "jobs.jsonl", "a")
        self.samples_left = int(cluster.get("save_samples", 3))
        self.hashes: dict[int, str] = {}
        self.errors: list[dict] = []
        self.launch_log: list[dict] = []
        self.wall_t0 = None
        self.http = None
        self.counts = {"pe": 0, "te": 0, "dit": 0, "vae": 0, "pause": 0, "launch": 0, "retire": 0, "reused": 0}
        self.settings = st

    # ------------------------------------------------------------------ infrastructure
    async def _infra(self):
        sh = RealBackend.shared
        if "ctx" not in sh:
            sh["ctx"] = zmq.asyncio.Context()
            sh["router"] = sh["ctx"].socket(zmq.ROUTER)
            sh["router"].setsockopt(zmq.ROUTER_MANDATORY, 1)
            port = int(self.cfg.get("orchestrator_port", 7200))
            sh["router"].bind(f"tcp://*:{port}")
            sh["agents"] = {}
            for node, n in self.cfg["nodes"].items():
                ac = AgentClient(sh["ctx"], n["host"], int(n.get("agent_port", 7100)))
                ac.start()
                sh["agents"][node] = ac
            sh["inbox_task"] = None
        if sh.get("inbox_task") is None or sh["inbox_task"].done():
            sh["inbox_task"] = asyncio.ensure_future(self._router_loop())
        sh["backend"] = self
        if self.http is None:
            import aiohttp
            self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=30))

    def node_of(self, raw) -> str:
        node = raw["node"]
        if node == "CPU":
            return self.cfg["cpu_te_node"]
        return self.cfg.get("node_alias", {}).get(node, node)

    def agent(self, node) -> AgentClient:
        return RealBackend.shared["agents"][node]

    def key_of(self, raw) -> tuple:
        model = self.P["pe_model"] if raw["template"] in PE_TEMPLATES else self.P["generator"]
        return (self.node_of(raw), tuple(raw["gpu_ids"]), raw["template"], model, json.dumps(self.video, sort_keys=True))

    def _log(self, **rec):
        rec["wall"] = time.time()
        rec["tick"] = self.clock.now_tick() if self.wall_t0 is not None else None
        self.joblog.write(json.dumps(rec) + "\n")

    def _spawn(self, coro):
        task = asyncio.ensure_future(coro)
        self.tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task):
        self.tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            exc = task.exception()
            self.errors.append({"error": repr(exc), "wall": time.time()})
            self.fail(exc)

    def check(self) -> None:
        exc = getattr(self, "pending_error", None)
        if exc is not None:
            raise RuntimeError(f"real backend failed: {exc!r}") from exc

    def fail(self, exc):
        """A worker or job failed: the run cannot be trusted; stop the engine loop with the error."""
        eng = self.engine
        if eng is not None and getattr(eng, "_waiter", None) is not None and not eng._waiter.done():
            eng._waiter.set_exception(exc if isinstance(exc, BaseException) else RuntimeError(str(exc)))
        self.pending_error = exc

    # ------------------------------------------------------------------ worker launch / retire
    def _command(self, w: WorkerHandle, port: int) -> list[str]:
        py = self.cfg.get("python", "python3")
        raw = w.raw
        if raw["template"] in PE_TEMPLATES:
            m = self.models[self.P["pe_model"]]
            tp = PE_TEMPLATES[raw["template"]]
            argv = [py, "-m", "sglang.launch_server", "--model-path", m["path"], "--tp-size", str(tp), "--host", "0.0.0.0",
                    "--port", str(port), "--cuda-graph-max-bs", "1", "--max-running-requests", "1", "--disable-radix-cache",
                    "--stream-interval", "1", "--context-length", str(m.get("context_length", 4096)),
                    "--mem-fraction-static", str(m.get("mem_fraction_static", 0.85)), "--log-level", "warning"]
            return argv + [str(x) for x in m.get("extra_args", [])]
        role = TEMPLATE_ROLE.get(raw["template"])
        if role is None:
            raise NotImplementedError(f"template {raw['template']} (multi-GPU DiT) is not supported by the real backend yet")
        m = self.models[self.P["generator"]]
        orch = f"tcp://{self.cfg['orchestrator_host']}:{int(self.cfg.get('orchestrator_port', 7200))}"
        argv = [py, "-m", "sglang.pave_ae.workers.diffusion", "--worker-id", w.id, "--orchestrator", orch, "--role", role,
                "--model-path", m["path"], "--out-dir", str(self.cfg.get("sample_dir", "/tmp/pave_ae/samples")),
                "--master-port", str(port + 1)]
        if role == "encoder" and self.cfg.get("te_cpu_threads"):
            argv += ["--cpu-threads", str(self.cfg["te_cpu_threads"])]
        if m.get("server_args"):
            argv += ["--server-args-json", json.dumps(m["server_args"])]
        return argv + [str(x) for x in m.get("extra_args", [])]

    async def _launch(self, w: WorkerHandle) -> dict:
        ag = self.agent(w.node)
        port = (await ag.call("free_port"))["port"]
        w.port = port
        argv = self._command(w, port)
        env = dict(self.cfg.get("env", {}))
        t_req = time.time()
        rep = await ag.call("spawn", id=w.id, argv=argv, gpus=list(w.raw["gpu_ids"]), env=env, log=f"{w.id}.log")
        w.spawn_reply = rep
        if w.kind == "pe":
            w.url = f"http://{self.cfg['nodes'][w.node]['host']}:{port}"
            await self._wait_http(w)
            w.ready_info = {"t": time.time()}
        else:
            w.ready_info = await asyncio.wait_for(asyncio.shield(w.ready), float(self.cfg.get("ready_timeout_s", 1800)))
        rec = {"worker": w.id, "node": w.node, "template": w.raw["template"], "gpus": w.raw["gpu_ids"], "t_request": t_req,
               "t_spawn": rep["spawn_t"], "waited_for_gpus_s": rep.get("waited_for_gpus_s"), "t_ready": time.time(),
               "startup_s": time.time() - rep["spawn_t"], "worker_load_s": (w.ready_info or {}).get("load_s")}
        self.launch_log.append(rec)
        self._log(kind="worker_ready", **rec)
        return rec

    async def _wait_http(self, w: WorkerHandle):
        deadline = time.time() + float(self.cfg.get("ready_timeout_s", 1800))
        while time.time() < deadline:
            st = await self.agent(w.node).call("status")
            info = st["procs"].get(w.id)
            if info is not None and not info["alive"]:
                raise RuntimeError(f"PE server {w.id} exited with {info['exit_code']}; log {info['log']}")
            try:
                async with self.http.get(w.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        payload = {"input_ids": [1000, 1001, 1002, 1003], "stream": False,
                                   "sampling_params": {"temperature": 0.0, "max_new_tokens": 4, "ignore_eos": True}}
                        async with self.http.post(w.url + "/generate", json=payload, timeout=600) as g:
                            if g.status == 200:
                                return
            except Exception:
                pass
            await asyncio.sleep(0.25)
        raise TimeoutError(f"PE server {w.id} not ready")

    async def _retire_worker(self, w: WorkerHandle):
        w.alive = False
        for k, v in list(RealBackend.pool.items()):
            if v is w:
                del RealBackend.pool[k]
        rep = await self.agent(w.node).call("kill", id=w.id, timeout=15)
        self._log(kind="worker_retired", worker=w.id, **{k: rep.get(k) for k in ("exit_code", "kill_s", "lived_s")})

    def _new_handle(self, raw) -> WorkerHandle:
        kind = "pe" if raw["template"] in PE_TEMPLATES else TEMPLATE_ROLE.get(raw["template"], "unsupported")
        node = self.node_of(raw)
        gid = "cpu" if not raw["gpu_ids"] else "g" + "_".join(str(g) for g in raw["gpu_ids"])
        wid = f"{node}.{gid}.{raw['template']}.{int(time.time() * 1000) % 10**9}"
        w = WorkerHandle(self.key_of(raw), raw, node, kind, wid)
        RealBackend.shared.setdefault("handles", {})[wid] = w
        return w

    async def start(self, physicals) -> None:
        await self._infra()
        want = {}
        for p in physicals:
            want[self.key_of(p.raw)] = p
        stale = [w for k, w in RealBackend.pool.items() if k not in want]
        await asyncio.gather(*(self._retire_worker(w) for w in stale))
        launches = []
        for key, p in want.items():
            w = RealBackend.pool.get(key)
            if w is not None and w.alive and w.ready_info is not None:
                self.counts["reused"] += 1
            else:
                if w is not None:
                    await self._retire_worker(w)
                w = self._new_handle(p.raw)
                RealBackend.pool[key] = w
                launches.append(self._launch(w))
            w.physical_uid = p.uid
            self.by_physical[p.uid] = w
        await asyncio.gather(*launches)
        await self._warmup(physicals)
        for node in self.cfg["nodes"]:
            await self.agent(node).call("gpu_sampler_start", path=os.path.join(self.cfg.get("agent_log_dir", "/tmp/pave_ae/agent"),
                                                                              f"gpu_{self.out_dir.parent.name}.csv"),
                                        interval_ms=int(self.cfg.get("gpu_sample_ms", 1000)))

    async def _warmup(self, physicals):
        """One short request through every lane (not timed): catches broken workers before time zero."""
        ws = [self.by_physical[p.uid] for p in physicals]
        te = next(w for w in ws if w.kind == "encoder")
        te_out = await self._job(te, "TE", {"request_id": "warmup", "prompt": "a cat walks on the grass", "seed": 0, **self.video})
        for w in ws:
            if w.kind == "pe":
                continue
            if w.kind in ("denoiser", "dit_vae"):
                paused = await self._job(w, "DiT", {"request_id": "warmup", "fields": te_out["header"]["fields"], "start_step": 0,
                                                    "stop_after_steps": 2}, base=te_out["frames"])
                if w.kind == "dit_vae":
                    lat = [f for f in paused["frames"]]
                    await self._job(w, "VAE", {"request_id": "warmup", "fields": te_out["header"]["fields"]},
                                    base=self._as_latents(lat))
        self._log(kind="warmup_done")

    def _as_latents(self, paused_frames: list) -> list:
        """Paused DiT message -> message holding only its latents, renamed to `latents`."""
        h = header_of(paused_frames)
        specs, frames = [], []
        for spec, f in zip(h["tensors"], paused_frames[1:]):
            if spec["name"] == "__resume_latents__":
                specs.append(dict(spec, name="latents"))
                frames.append(f)
        return [json.dumps({"tensors": specs, "list_lengths": {}}).encode()] + frames

    def mark_run_start(self) -> None:
        super().mark_run_start()
        self.wall_t0 = time.time()
        self._log(kind="run_start")

    # ------------------------------------------------------------------ diffusion job plumbing
    async def _router_loop(self):
        router = RealBackend.shared["router"]
        while True:
            frames = await router.recv_multipart(copy=False)
            ident = bytes(frames[0].buffer).decode()
            body = frames[1:]
            h = json.loads(bytes(body[0].buffer))
            be = RealBackend.shared.get("backend")
            w = RealBackend.shared.get("handles", {}).get(ident)
            if h["op"] == "ready":
                if w is not None and not w.ready.done():
                    w.ready.set_result(h)
                continue
            if h["op"] == "pong":
                fut = RealBackend.shared.setdefault("pongs", {}).pop(ident, None)
                if fut is not None and not fut.done():
                    fut.set_result(h)
                continue
            if be is not None:
                be._on_worker_message(w, h, [body[0]] + list(body[1:]))

    def _send(self, w: WorkerHandle, frames: list):
        router = RealBackend.shared["router"]
        asyncio.ensure_future(router.send_multipart([w.id.encode()] + frames, copy=False))

    def _start_job(self, w: WorkerHandle, lane: str, header: dict, base: list | None = None, extra: list | None = None,
                   job_id: str | None = None, on_step=None) -> asyncio.Future:
        """Send a job now; the returned future resolves with the worker's done/paused message."""
        jid = job_id or f"{header['request_id']}.{lane}.{next(_job_ids)}"
        fut = asyncio.get_running_loop().create_future()
        self.jobs[jid] = {"future": fut, "worker": w, "lane": lane, "on_step": on_step, "t_send": time.time()}
        w.active_jobs.add(jid)

        def cleanup(_):
            w.active_jobs.discard(jid)
            self.jobs.pop(jid, None)
        fut.add_done_callback(cleanup)
        msg = merge_frames(base or [], extra or [], header=dict(header, op="run", job=jid, lane=lane))
        self._send(w, msg)
        return fut

    async def _job(self, w: WorkerHandle, lane: str, header: dict, base: list | None = None, extra: list | None = None,
                   job_id: str | None = None, on_step=None) -> dict:
        return await self._start_job(w, lane, header, base, extra, job_id, on_step)

    def _on_worker_message(self, w, h, frames):
        job = self.jobs.get(h.get("job"))
        if job is None:
            return
        if h["op"] == "step":
            if job["on_step"] is not None:
                job["on_step"](h)
            return
        if h["op"] == "error":
            job["future"].set_exception(RuntimeError(f"worker {w.id if w else '?'} {h.get('lane')}: {h.get('error')}\n{h.get('trace')}"))
            return
        if not job["future"].done():
            job["future"].set_result({"header": h, "frames": frames, "t_recv": time.time()})

    # ------------------------------------------------------------------ engine interface
    def dispatch(self, lane, run, payload, seq):
        w = self.by_physical[lane.physical_uid]
        stage = lane.stage
        coro = {"PE": self._run_pe, "TE": self._run_te, "DiT": self._run_dit, "VAE": self._run_vae}[stage]
        run.worker = {"worker": w.id, "pause": False, "pause_seq": None, "pause_payload": None}
        self._spawn(coro(w, lane, run, payload, seq))

    def request_pause(self, lane, run, payload, seq, hint_tick):
        if not isinstance(run.worker, dict) or run.worker.get("done"):
            return
        self.counts["pause"] += 1
        run.worker.update(pause=True, pause_seq=seq, pause_payload=dict(payload), pause_wall=time.time())
        w = self.by_physical[lane.physical_uid]
        if lane.stage == "PE" and run.worker.get("rid"):
            self._spawn(self._abort_pe(w, run.worker["rid"]))
        elif lane.stage == "DiT" and run.worker.get("job"):
            self._send(w, [json.dumps({"op": "pause", "job": run.worker["job"]}).encode()])

    def retire(self, physicals):
        for p in physicals:
            w = self.by_physical.pop(p.uid, None)
            if w is not None:
                self.counts["retire"] += 1
                self._spawn(self._retire_worker(w))

    def launch(self, physical, payload, seq, planned_delay_ticks):
        self.counts["launch"] += 1
        w = self._new_handle(physical.raw)
        w.physical_uid = physical.uid
        self.by_physical[physical.uid] = w
        RealBackend.pool[w.key] = w

        async def go():
            t_plan = self.clock.now_tick()
            rec = await self._launch(w)
            rec.update(planned_startup_s=planned_delay_ticks / 1e9, physical=physical.uid)
            self.engine.post(self.clock.now_tick(), "ready", payload, seq)
            self._log(kind="launch_ready", tick_launch=t_plan, **rec)
        self._spawn(go())

    def busy(self) -> bool:
        return bool(self.tasks)

    # ------------------------------------------------------------------ stages
    def _req(self, run):
        return self.engine.requests[run.request_id]

    async def _run_pe(self, w, lane, run, payload, seq):
        rid = run.request_id
        req = self._req(run)
        d = self.data.setdefault(rid, {"pe_ids": [], "pe_text": []})
        if len(d["pe_ids"]) != run.initial_progress:
            raise RuntimeError(f"request {rid}: {len(d['pe_ids'])} tokens kept but engine says {run.initial_progress}")
        n = run.target_progress - run.initial_progress
        ids = input_ids(self.seed, rid, req.input_tokens) + d["pe_ids"]
        srv_rid = f"pave-{rid}-a{run.attempt_id}"
        run.worker["rid"] = srv_rid
        if run.worker.get("pause"):          # migrated before it was sent: nothing generated here
            run.worker["done"] = True
            self.engine.post(self.clock.now_tick(), "boundary", {**run.worker["pause_payload"], "progress": run.initial_progress},
                             run.worker["pause_seq"])
            return
        self.counts["pe"] += 1
        body = {"input_ids": ids, "rid": srv_rid, "stream": True,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": n, "min_new_tokens": n, "ignore_eos": True}}
        t_send = time.time()
        got, out_ids, text, meta, first_tok = 0, [], "", {}, None
        async with self.http.post(w.url + "/generate", json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"PE {w.id} HTTP {r.status}: {await r.text()}")
            async for line in r.content:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                chunk = json.loads(data)
                meta = chunk.get("meta_info", {})
                c = int(meta.get("completion_tokens", got))
                if c > got:
                    got = c
                    if first_tok is None:
                        first_tok = time.time()
                    run.record(self.clock.now_tick(), run.initial_progress + got)
                if run.worker.get("pause") and not run.worker.get("abort_resent"):
                    run.worker["abort_resent"] = True     # the first abort may have reached the server before the request
                    self._spawn(self._abort_pe(w, srv_rid))
                out_ids = chunk.get("output_ids", out_ids)
                text = chunk.get("text", text)
        d["pe_ids"] += list(out_ids)[:got]
        d["pe_text"].append(text)
        fr = (meta.get("finish_reason") or {})
        self._log(kind="job", stage="PE", request=rid, attempt=run.attempt_id, worker=w.id, tokens=got, target=n,
                  input_len=len(ids), t_send=t_send, t_first_token=first_tok, t_end=time.time(), finish=fr,
                  paused=run.worker["pause"])
        run.worker["done"] = True
        if got >= n:
            self.engine.post(self.clock.now_tick(), "completion", {**payload, "progress": run.target_progress}, seq)
        elif run.worker["pause"]:
            self.engine.post(self.clock.now_tick(), "boundary", {**run.worker["pause_payload"], "progress": run.initial_progress + got},
                             run.worker["pause_seq"])
        else:
            raise RuntimeError(f"PE request {rid} ended after {got}/{n} tokens: {fr}")

    async def _abort_pe(self, w, srv_rid):
        async with self.http.post(w.url + "/abort_request", json={"rid": srv_rid}) as r:
            await r.read()

    async def _run_te(self, w, lane, run, payload, seq):
        rid = run.request_id
        d = self.data.setdefault(rid, {"pe_ids": [], "pe_text": []})
        prompt = "".join(d["pe_text"]) or " "
        self.counts["te"] += 1
        res = await self._job(w, "TE", {"request_id": rid, "prompt": prompt, "seed": rid, **self.video})
        d["te"] = res
        h = res["header"]
        self._log(kind="job", stage="TE", request=rid, attempt=run.attempt_id, worker=w.id, t_send=None,
                  w_start=h.get("t_start"), w_end=h.get("t_end"), t_recv=res["t_recv"], prompt_chars=len(prompt))
        run.worker["done"] = True
        self.engine.post(self.clock.now_tick(), "completion", {**payload, "progress": 1}, seq)

    async def _run_dit(self, w, lane, run, payload, seq):
        rid = run.request_id
        d = self.data[rid]
        te = d["te"]
        start = run.initial_progress
        extra = None
        hdr = {"request_id": rid, "fields": te["header"]["fields"], "start_step": start}
        if start:
            resume = d.get("resume")
            if resume is None or resume["header"]["step"] != start:
                raise RuntimeError(f"request {rid}: no resume state for step {start}")
            hdr["sched_scalars"] = resume["header"]["sched_scalars"]
            extra = resume["frames"]
        jid = f"{rid}.DiT.a{run.attempt_id}"

        def on_step(h):
            run.record(self.clock.now_tick(), int(h["step"]))
        self.counts["dit"] += 1
        t_send = time.time()
        fut = self._start_job(w, "DiT", hdr, base=te["frames"], extra=extra, job_id=jid, on_step=on_step)
        run.worker["job"] = jid
        if run.worker.get("pause"):          # pause requested between dispatch and this send
            self._send(w, [json.dumps({"op": "pause", "job": jid}).encode()])
        res = await fut
        h = res["header"]
        run.worker["done"] = True
        self._log(kind="job", stage="DiT", request=rid, attempt=run.attempt_id, worker=w.id, start_step=start, op=h["op"],
                  step=h.get("step"), t_send=t_send, w_start=h.get("t_start"), w_end=h.get("t_end"), t_recv=res["t_recv"])
        if h["op"] == "paused":
            d["resume"] = res
            run.record(self.clock.now_tick(), int(h["step"]))
            self.engine.post(self.clock.now_tick(), "boundary", {**run.worker["pause_payload"], "progress": int(h["step"])},
                             run.worker["pause_seq"])
        else:
            d["dit"] = res
            d.pop("resume", None)
            self.engine.post(self.clock.now_tick(), "completion", {**payload, "progress": run.target_progress}, seq)

    async def _run_vae(self, w, lane, run, payload, seq):
        rid = run.request_id
        d = self.data[rid]
        dit = d["dit"]
        save = self.samples_left > 0
        self.samples_left -= int(save)
        self.counts["vae"] += 1
        t_send = time.time()
        res = await self._job(w, "VAE", {"request_id": rid, "fields": dit["header"]["fields"], "save_sample": save,
                                         "fps": self.video.get("fps", 16)}, base=dit["frames"])
        h = res["header"]
        self.hashes[rid] = h["sha256"]
        self._log(kind="job", stage="VAE", request=rid, attempt=run.attempt_id, worker=w.id, sha256=h["sha256"],
                  shape=h.get("shape"), sample=h.get("sample"), t_send=t_send, w_start=h.get("t_start"), w_end=h.get("t_end"),
                  t_recv=res["t_recv"])
        self.data.pop(rid, None)
        run.worker["done"] = True
        self.engine.post(self.clock.now_tick(), "completion", {**payload, "progress": 1}, seq)

    # ------------------------------------------------------------------ end of run
    async def stop_all(self):
        """Stop in-flight work at the end of a run; keep the workers for the next run's start-up."""
        for task in list(self.tasks):
            task.cancel()
        for jid, job in list(self.jobs.items()):
            if job["lane"] == "DiT":
                self._send(job["worker"], [json.dumps({"op": "pause", "job": jid}).encode()])
        for w in set(self.by_physical.values()):
            if w.kind == "pe":
                try:
                    async with self.http.post(w.url + "/abort_request", json={"rid": "", "abort_all": True}) as r:
                        await r.read()
                except Exception:
                    pass
        deadline = time.time() + 300
        for w in set(self.by_physical.values()):
            if w.kind == "pe" or w.ready_info is None:
                continue
            while time.time() < deadline:
                fut = asyncio.get_running_loop().create_future()
                RealBackend.shared.setdefault("pongs", {})[w.id] = fut
                self._send(w, [json.dumps({"op": "ping"}).encode()])
                try:
                    pong = await asyncio.wait_for(fut, 10)
                except asyncio.TimeoutError:
                    break
                if not pong.get("inflight"):
                    break
                await asyncio.sleep(0.5)
        await asyncio.sleep(2.0)            # aborted PE requests drain
        for node in self.cfg["nodes"]:
            try:
                await self.agent(node).call("gpu_sampler_stop")
            except Exception:
                pass
        self._log(kind="run_end", counts=self.counts)
        self.joblog.close()
        if self.http is not None:
            await self.http.close()
            self.http = None

    @classmethod
    async def shutdown_all(cls):
        sh = cls.shared
        for node, ag in sh.get("agents", {}).items():
            try:
                st = await ag.call("status", timeout=30)
                for wid, info in st["procs"].items():
                    if info["alive"]:
                        await ag.call("kill", id=wid, timeout=60)
            except Exception as exc:
                print(f"shutdown on {node} failed: {exc!r}", flush=True)
        cls.pool.clear()

    def manifest(self) -> dict:
        return {"backend": self.name, "counts": dict(self.counts), "video": self.video, "models": self.models,
                "pe_model": self.P["pe_model"], "generator": self.P["generator"], "launches": self.launch_log,
                "errors": self.errors, "hashes": len(self.hashes), "wall_t0": self.wall_t0,
                "workers": {uid: w.id for uid, w in self.by_physical.items()}}


_job_ids = itertools.count()
