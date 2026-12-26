"""RealBackend: workers on GPUs.

Placement -> worker process (started through the node agent, bound to its GPU's NUMA node):
  PE_TP1_Only / PE_TP2_Only      SGLang server (cuda graphs for batch size 1, one running request, no prefix cache)
  DiT_VAE_Comb_SP1_Only          diffusion worker, role dit_vae (DiT and VAE lanes on one GPU)
  DiT_SP1_Only                   diffusion worker, role denoiser
  TE_CPU                         diffusion worker, role encoder, on dedicated cores (te_slots: cpu-te-001 -> the first slot)

Control plane (this process): small JSON messages. Data plane (workers/dataplane.py): every worker has a pinned
shared-memory pool; the backend tracks where each request's tensors are and moves them worker -> worker
(same machine: memcpy between pools; across machines: RDMA, or TCP into the pinned pool).
  - Moves start when a request enters a lane's queue (prefetch), so they overlap with its queueing.
  - A lane is free as soon as its compute finished; staging and moves never add to its busy time.
  - Before a converted worker is stopped, any request data it still holds is moved to the request's next worker
    (or another worker on the same machine).
  - TE output: prompt embeddings only. The negative-prompt embeddings are the same for every request and are cached
    once per DiT worker; the initial noise is regenerated on the DiT worker from the request's seed (identical).
  - DiT output consumed by the VAE lane of the same worker stays on the GPU.

PE: random input token ids (seeded by request id) of the listed length; greedy; exactly the listed rewrite length
(min = max new tokens, EOS ignored); streamed token counts are the progress. A migrated request is aborted and
re-prefilled elsewhere with its prompt plus the tokens it already produced, asking for exactly the rest.

Every job, move, launch and retirement is logged with wall times (backend/jobs.jsonl).
"""
from __future__ import annotations

import asyncio
import itertools
import json
import os
import random
import re
import time
from pathlib import Path

import zmq
import zmq.asyncio

from pave_sim.osdi.run import PIPELINES

from .base import Backend

PE_TEMPLATES = {"PE_TP1_Only": 1, "PE_TP2_Only": 2}


def template_role(template: str) -> tuple[str, int] | None:
    """(worker role, GPUs) of a diffusion placement template the real backend runs; None if it does not run it.
    DiT_VAE_Comb_SP<n>_Only / DiT_SP<n>_Only: one worker over n GPUs (sequence parallelism, workers/diffusion.py)."""
    if template == "TE_CPU":
        return ("encoder", 0)
    m = re.fullmatch(r"(DiT_VAE_Comb|DiT)_SP(\d+)_Only", template)
    if m is None:
        return None
    return ("dit_vae" if m.group(1) == "DiT_VAE_Comb" else "denoiser", int(m.group(2)))


GENERATOR_KEY = {"wan2.1-t2v-1.3b": "W21", "wan2.2-ti2v-5b": "W22"}
_ids = itertools.count()


def te_slots(cfg: dict) -> list[dict]:
    """Where CPU TE replicas run, one slot per replica (cpu-te-001 -> slot 0, ...): cluster["te_workers"] =
    [{"node", "cpus", "threads"}, ...], or the single slot cpu_te_node / te_cpus / te_cpu_threads."""
    if cfg.get("te_workers"):
        return [dict(s) for s in cfg["te_workers"]]
    return [{"node": cfg["cpu_te_node"], "cpus": cfg.get("te_cpus"), "threads": cfg.get("te_cpu_threads")}]


def input_ids(seed: int, request_id, n: int) -> list[int]:
    rng = random.Random(f"pave-ae-{seed}-{request_id}")
    return [rng.randrange(1000, 30000) for _ in range(n)]


class AgentClient:
    def __init__(self, ctx, host: str, port: int):
        self.addr = f"tcp://{host}:{port}"
        self.sock = ctx.socket(zmq.DEALER)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(self.addr)
        self.pending: dict[int, asyncio.Future] = {}
        self.reader = None

    def start(self):
        self.reader = asyncio.ensure_future(self._read())

    async def _read(self):
        while True:
            m = json.loads(await self.sock.recv())
            fut = self.pending.pop(m.get("msg_id"), None)
            if fut is not None and not fut.done():
                fut.set_result(m)

    async def call(self, op: str, timeout: float = 600.0, **kw) -> dict:
        mid = next(_ids)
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
        self.data = None                  # data-plane descriptor (diffusion workers)
        self.active_jobs: set[str] = set()
        self.ctl_waiting: set[str] = set()     # control messages sent to this worker that wait for a reply
        self.alive = True
        self.physical_uid = None


class RealBackend(Backend):
    name = "real"
    pool: dict = {}            # placement key -> WorkerHandle, reused across runs in one process
    shared: dict = {}          # ctx, router, agents, handles, ctl futures (process-wide)

    def __init__(self, clock, cluster: dict, out_dir: Path, pipeline: str):
        super().__init__(clock)
        self.cfg = cluster
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.pipeline = pipeline
        self.P = PIPELINES[pipeline]
        self.seed = int(cluster.get("prompt_seed", 0))
        video = dict(cluster.get("video", {}).get(GENERATOR_KEY[self.P["generator"]], {}))
        self.video = {"height": 480, "width": 832, "num_frames": 81, "num_inference_steps": 50, **video}
        self.models = cluster["models"]
        self.model_paths: dict[str, str] = {}
        self.regen_noise = bool(cluster.get("regen_noise", True))
        self.cache_const = bool(cluster.get("cache_const", True))
        self.by_physical: dict[str, WorkerHandle] = {}
        self.tasks: set[asyncio.Task] = set()
        self.req: dict[int, dict] = {}             # per request: pe_ids, pe_text, fields, keys
        self.loc: dict[str, dict] = {}             # data key -> {"worker", "size", "manifest", "moving"}
        self.const_meta = RealBackend.shared.setdefault("const_meta", {})   # const key -> {"size", "manifest"} (kept across runs)
        self.const_at = RealBackend.shared.setdefault("const_at", {})       # const key -> ids of workers holding it
        self.jobs: dict[str, dict] = {}
        self.joblog = open(self.out_dir / "jobs.jsonl", "a")
        self.samples_left = int(cluster.get("save_samples", 3))
        self.hashes: dict = {}
        self.errors: list[dict] = []
        self.launch_log: list[dict] = []
        self.move_stats = {"moves": 0, "bytes": 0, "seconds": 0.0, "waited_s": 0.0}
        self.wall_t0 = None
        self.http = None
        self.pending_error = None
        self.watchdog = None
        self.counts = {"pe": 0, "te": 0, "dit": 0, "vae": 0, "pause": 0, "launch": 0, "retire": 0, "reused": 0, "evacuated": 0}

    # ------------------------------------------------------------------ infrastructure
    async def _infra(self):
        sh = RealBackend.shared
        if "ctx" not in sh:
            sh["ctx"] = zmq.asyncio.Context()
            sh["router"] = sh["ctx"].socket(zmq.ROUTER)
            sh["router"].setsockopt(zmq.ROUTER_MANDATORY, 1)
            sh["router"].bind(f"tcp://*:{int(self.cfg.get('orchestrator_port', 7200))}")
            sh["agents"] = {}
            for node, n in self.cfg["nodes"].items():
                ac = AgentClient(sh["ctx"], n["host"], int(n.get("agent_port", 7100)))
                ac.start()
                sh["agents"][node] = ac
            sh["handles"], sh["ctl"] = {}, {}
        if sh.get("inbox_task") is None or sh["inbox_task"].done():
            sh["inbox_task"] = asyncio.ensure_future(self._router_loop())
        sh["backend"] = self
        if self.http is None:
            import aiohttp
            # SGLang streams cumulative output_ids/text: a late chunk of a 1840-token rewrite is tens of KB, so allow
            # long lines (aiohttp's default buffer would reject them)
            self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
                                              read_bufsize=1 << 22)

    def node_of(self, raw) -> str:
        node = raw["node"]
        if node == "CPU":
            return self.te_slot(raw)["node"]
        return self.cfg.get("node_alias", {}).get(node, node)

    def te_slot(self, raw) -> dict:
        """The TE slot of a TE_CPU placement: engine replicas by number; tools (smoke, profile) name the node."""
        slots = te_slots(self.cfg)
        if raw["node"] != "CPU":
            node = self.cfg.get("node_alias", {}).get(raw["node"], raw["node"])
            return next((sl for sl in slots if sl["node"] == node), {"node": node, "cpus": None, "threads": None})
        k = int(raw["id"].rsplit("-", 1)[-1]) - 1
        if not 0 <= k < len(slots):
            raise RuntimeError(f"{raw['id']}: this run has more CPU TE replicas than the cluster file has TE slots "
                               f"({len(slots)}); add one entry per replica to te_workers")
        return slots[k]

    def ncfg(self, node) -> dict:
        return self.cfg["nodes"][node]

    def phys_gpus(self, node, gpu_ids) -> list[int]:
        """Physical GPU indices of a placement. Placements use logical GPU ids 0..n-1 per node; a node's "gpu_map"
        (cluster file) lists the physical GPU for each logical id, e.g. [4, 5, 6, 7] to use only GPUs 4-7."""
        gmap = self.ncfg(node).get("gpu_map")
        if not gmap:
            return [int(g) for g in gpu_ids]
        if any(not 0 <= int(g) < len(gmap) for g in gpu_ids):
            raise RuntimeError(f"{node}: placement uses GPUs {list(gpu_ids)} but gpu_map has {len(gmap)} entries")
        return [int(gmap[int(g)]) for g in gpu_ids]

    def agent(self, node) -> AgentClient:
        return RealBackend.shared["agents"][node]

    def key_of(self, raw) -> tuple:
        model = self.P["pe_model"] if raw["template"] in PE_TEMPLATES else self.P["generator"]
        return (self.node_of(raw), tuple(raw["gpu_ids"]), raw["template"], model, json.dumps(self.video, sort_keys=True))

    def _log(self, **rec):
        rec["wall"] = time.time()
        rec["tick"] = self.clock.now_tick() if self.wall_t0 is not None else None
        self.joblog.write(json.dumps(rec, default=str) + "\n")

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
        if self.pending_error is not None:
            raise RuntimeError(f"real backend failed: {self.pending_error!r}") from self.pending_error

    def fail(self, exc):
        self.pending_error = exc
        eng = self.engine
        if eng is not None and getattr(eng, "_waiter", None) is not None and not eng._waiter.done():
            eng._waiter.set_result(None)        # wake the loop; check() raises

    # ------------------------------------------------------------------ weights in host memory
    async def stage_weights(self):
        """Copy each model this pipeline uses into /dev/shm on every node (once; kept across runs)."""
        if not self.cfg.get("weights_in_shm", True):
            self.model_paths = {k: v["path"] for k, v in self.models.items()}
            return
        needed = {self.P["pe_model"], self.P["generator"]}
        for name in needed:
            m = self.models[name]
            reps = await asyncio.gather(*(self.agent(n).call("stage_weights", timeout=7200, src=m["path"],
                                                               name=name.replace("/", "_")) for n in self.cfg["nodes"]))
            paths = {r["path"] for r in reps}
            if len(paths) != 1:
                raise RuntimeError(f"weights staged at different paths: {paths}")
            self.model_paths[name] = paths.pop()
            self._log(kind="weights_staged", model=name, path=self.model_paths[name], copied=[r["copied"] for r in reps],
                      seconds=[r["seconds"] for r in reps], bytes=reps[0]["bytes"])

    # ------------------------------------------------------------------ Unified Weight Manager (uwm.py)
    def _uwm_cfg(self) -> dict:
        u = self.cfg.get("uwm")
        return u if isinstance(u, dict) else {}

    def _uwm_port(self) -> int:
        return int(self._uwm_cfg().get("port", 7150))

    async def _uwm_call(self, node: str, op: str, timeout_s: float = 600.0, quiet: bool = False, **kw):
        from ..uwm import UwmClient
        addr = f"tcp://{self.ncfg(node)['host']}:{self._uwm_port()}"
        try:
            return await asyncio.to_thread(UwmClient(addr, timeout_s).call, op, **kw)
        except Exception:
            if quiet:
                return None
            raise

    async def _uwm_start(self):
        """One manager per node (cluster "uwm": {"port": 7150, "prefetch": true}), kept across runs. It sees the node's
        GPUs of this run (gpu_map) and holds PE weight layouts in their memory (uwm.py)."""
        if not self.cfg.get("uwm"):
            return
        import types
        sh = RealBackend.shared.setdefault("uwm", {})
        py = self.cfg.get("python", "python3")
        mod = self.cfg.get("module_prefix", "sglang.pave_ae")
        for node in self.cfg["nodes"]:
            if await self._uwm_call(node, "ping", timeout_s=5, quiet=True) is not None:
                sh.setdefault(node, {"id": None})
                continue
            env = dict(self.cfg.get("env", {}))
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"     # its buffers are shared by CUDA IPC
            gmap = self.ncfg(node).get("gpu_map")
            if gmap:
                env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gmap)
            wid = f"{node}.uwm.{int(time.time() * 1000) % 10**8}"
            await self.agent(node).call("spawn", id=wid, argv=[py, "-m", f"{mod}.uwm", "--port", str(self._uwm_port())],
                                        gpus=[], env=env, log=f"{wid}.log")
            t0 = time.time()
            while await self._uwm_call(node, "ping", timeout_s=5, quiet=True) is None:
                info = (await self.agent(node).call("status"))["procs"].get(wid)
                if info is not None and not info["alive"]:
                    raise await self._dead_error(types.SimpleNamespace(node=node, id=wid), info, "UWM")
                if time.time() - t0 > 300:
                    raise TimeoutError(f"UWM on {node} did not answer within 300 s")
                await asyncio.sleep(1.0)
            sh[node] = {"id": wid}
            self._log(kind="uwm_started", node=node, id=wid, seconds=time.time() - t0)

    async def _uwm_stop(self):
        """Stop the managers this process started (and ask one it found running to exit)."""
        for node, info in list(RealBackend.shared.get("uwm", {}).items()):
            try:
                if info.get("id"):
                    await self.agent(node).call("kill", id=info["id"], grace=5.0, timeout=120)
                else:
                    await self._uwm_call(node, "shutdown", timeout_s=30, quiet=True)
            except Exception as exc:
                self._log(kind="uwm_stop_failed", node=node, error=repr(exc))
            RealBackend.shared["uwm"].pop(node, None)

    async def _uwm_prefetch(self, pe: WorkerHandle):
        """After a one-GPU PE is up: copy its layout onto the node's one-GPU DiT GPUs (the ones a flip converts to PE
        workers of that size), so that their PE worker maps it. Not timed; a GPU without room is skipped."""
        try:
            targets = sorted({self.phys_gpus(x.node, x.raw["gpu_ids"])[0] for x in set(self.by_physical.values())
                              if x.alive and x.node == pe.node and x.kind in ("dit_vae", "denoiser")
                              and len(x.raw["gpu_ids"]) == 1})
            if not targets:
                return
            m = self.models[self.P["pe_model"]]
            t0 = time.time()
            rep = await self._uwm_call(pe.node, "prefetch", model=self.model_paths.get(self.P["pe_model"], m["path"]),
                                       tp=1, targets=targets)
            self._log(kind="uwm_prefetch", node=pe.node, after=pe.id, seconds=time.time() - t0, done=rep["done"])
        except Exception as exc:
            self._log(kind="uwm_prefetch_failed", node=pe.node, error=repr(exc))

    # ------------------------------------------------------------------ worker launch / retire
    def _fake(self, seconds: float) -> float | None:
        """Fake-worker test: stage time in wall seconds at the scaled clock's speed (None on real workers)."""
        sp = self.cfg.get("fake_speed")
        return seconds / float(sp) if sp else None

    def _command(self, w: WorkerHandle, port: int) -> list[str]:
        py = self.cfg.get("python", "python3")
        mod = self.cfg.get("module_prefix", "sglang.pave_ae")
        raw = w.raw
        n = self.ncfg(w.node)
        if raw["template"] in PE_TEMPLATES and self.cfg.get("fake_speed"):
            return [py, "-m", f"{mod}.tests.fake_pe", "--port", str(port)]
        if raw["template"] in PE_TEMPLATES:
            m = self.models[self.P["pe_model"]]
            tp = PE_TEMPLATES[raw["template"]]
            # Same serving settings as the PE profiles the simulator uses: CUDA graph for decode only (batch size 1),
            # prefill not captured (no piecewise CUDA graph), one running request, stream every token. The radix
            # cache is off so that a migrated request always pays its full re-prefill, as the simulator assumes.
            argv = [py, "-m", "sglang.launch_server", "--model-path", self.model_paths.get(self.P["pe_model"], m["path"]),
                    "--tp-size", str(tp), "--host", "0.0.0.0", "--port", str(port),
                    "--cuda-graph-max-bs", "1", "--disable-piecewise-cuda-graph", "--max-running-requests", "1",
                    "--disable-radix-cache", "--stream-interval", "1",
                    "--mem-fraction-static", str(m.get("mem_fraction_static", 0.9)),
                    "--log-level", self.cfg.get("pe_log_level", "warning")]
            if self.cfg.get("uwm"):          # weights through the node's Unified Weight Manager (uwm.py)
                argv += ["--load-format", "pave_uwm"]
            if m.get("context_length"):
                argv += ["--context-length", str(m["context_length"])]
            return argv + [str(x) for x in m.get("extra_args", [])]
        tr = template_role(raw["template"])
        if tr is None:
            raise NotImplementedError(f"template {raw['template']} is not supported by the real backend")
        role, width = tr
        if role != "encoder" and width != len(raw["gpu_ids"]):
            raise RuntimeError(f"{raw['template']} placed on {len(raw['gpu_ids'])} GPUs {raw['gpu_ids']}")
        m = self.models[self.P["generator"]]
        orch = f"tcp://{self.cfg['orchestrator_host']}:{int(self.cfg.get('orchestrator_port', 7200))}"
        argv = [py, "-m", f"{mod}.workers.diffusion", "--worker-id", w.id, "--orchestrator", orch, "--role", role,
                "--model-path", self.model_paths.get(self.P["generator"], m["path"]),
                "--out-dir", str(self.cfg.get("sample_dir", "/tmp/pave_ae/samples")),
                "--host-id", w.node, "--data-host", n.get("data_ip", n["host"]),
                "--transport", self.cfg.get("transport", "auto"), "--pool-mb", str(self.cfg.get("pool_mb", 2048))]
        if n.get("ib_device"):
            argv += ["--ib-device", n["ib_device"]]
        if self.cfg.get("diffusion_device") and role != "encoder":   # "cpu": CPU-only tests of the real worker code
            argv += ["--device", self.cfg["diffusion_device"]]
        if width > 1:
            argv += ["--sp", str(width)]
            # "rank0-broadcast" (default): one GPU of the worker reads the DiT and VAE weights and broadcasts them to the
            # others, the startup the simulator assumes for every policy (RTX 5090, 4 GPUs: 16.0 s instead of 33.5 s,
            # same video); "default": every GPU reads them itself
            mode = self.cfg.get("dit_weight_load", "rank0-broadcast")
            if mode != "default":
                argv += ["--weight-load-mode", mode]
        if role == "encoder" and self.te_slot(w.raw).get("threads"):
            argv += ["--cpu-threads", str(self.te_slot(w.raw)["threads"])]
        if m.get("server_args"):
            argv += ["--server-args-json", json.dumps(m["server_args"])]
        if self.cfg.get("fake_speed") and not self.cfg.get("real_diffusion"):   # real_diffusion: fake PE only (CPU tests)
            argv += ["--fake"]
        return argv + [str(x) for x in m.get("extra_args", [])]

    async def _launch(self, w: WorkerHandle) -> dict:
        """Start a worker and wait until it serves. A port chosen by the agent can be taken by another process before
        the worker binds it; a worker that dies of that is started again with a fresh port (other failures raise)."""
        for attempt in range(3):
            try:
                return await self._launch_once(w)
            except RuntimeError as exc:
                text = str(exc)
                if attempt == 2 or not ("address already in use" in text.lower() or "EADDRINUSE" in text):
                    raise
                self._log(kind="port_conflict_relaunch", worker=w.id, node=w.node, attempt=attempt + 1)

    async def _launch_once(self, w: WorkerHandle) -> dict:
        ag = self.agent(w.node)
        port = (await ag.call("free_port"))["port"]
        w.port = port
        argv = self._command(w, port)
        cpus = self.te_slot(w.raw).get("cpus") if w.kind == "encoder" else None
        excl = []
        if w.kind != "encoder":                              # TE cores are the TE's own
            excl += [sl["cpus"] for sl in te_slots(self.cfg) if sl.get("cpus") and sl["node"] == w.node]
        if w.node == self.cfg.get("orchestrator_node") and self.cfg.get("orchestrator_cpus"):
            excl.append(self.cfg["orchestrator_cpus"])       # so are the orchestrator's
        exclude = ",".join(excl) or None
        t_req = time.time()
        env = dict(self.cfg.get("env", {}))
        if not w.raw["gpu_ids"]:
            # A CPU worker (the TE) still imports CUDA-aware SGLang modules; show it only a GPU this run owns, so that
            # no stray CUDA context can land on a GPU used by someone else (cluster: cpu_worker_cuda_visible[node]).
            vis = (self.cfg.get("cpu_worker_cuda_visible") or {}).get(w.node)
            if vis is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(vis)
        if w.kind == "pe" and self.cfg.get("uwm"):
            env["PAVE_UWM_ADDR"] = f"tcp://127.0.0.1:{self._uwm_port()}"
        if w.kind != "pe":            # e.g. an allocator setting that the diffusion workers need on smaller GPUs
            env.update({k: str(v) for k, v in (self.cfg.get("diffusion_env") or {}).items()})
        model = self.P["pe_model"] if w.kind == "pe" else self.P["generator"]
        env.update({k: str(v) for k, v in (self.models.get(model, {}).get("env") or {}).items()})   # per model
        rep = await ag.call("spawn", id=w.id, argv=argv, gpus=self.phys_gpus(w.node, w.raw["gpu_ids"]), env=env,
                            log=f"{w.id}.log", numa="auto", cpus=cpus, exclude_cpus=exclude)
        w.spawn_reply = rep
        if w.kind == "pe":
            w.url = f"http://{self.ncfg(w.node).get('data_ip', self.ncfg(w.node)['host'])}:{port}"
            await self._wait_http(w)
            w.ready_info = {"t": time.time()}
            if self._uwm_cfg().get("prefetch", True) and self.cfg.get("uwm") and PE_TEMPLATES[w.raw["template"]] == 1:
                asyncio.ensure_future(self._uwm_prefetch(w))
        else:
            w.ready_info = await self._wait_ready(w)
            w.data = w.ready_info["data"]
        rec = {"worker": w.id, "node": w.node, "template": w.raw["template"], "gpus": w.raw["gpu_ids"],
               "physical_gpus": self.phys_gpus(w.node, w.raw["gpu_ids"]), "t_request": t_req,
               "t_spawn": rep["spawn_t"], "waited_for_gpus_s": rep.get("waited_for_gpus_s"), "binding": rep.get("binding"),
               "t_ready": time.time(), "startup_s": time.time() - rep["spawn_t"],
               "worker_load_s": (w.ready_info or {}).get("load_s"), "data": (w.data or {}).get("transport")}
        self.launch_log.append(rec)
        self._log(kind="worker_ready", **rec)
        return rec

    async def _dead_error(self, w: WorkerHandle, info: dict, what: str, when: str = "before it was ready") -> RuntimeError:
        try:
            t = (await self.agent(w.node).call("tail", id=w.id))["text"]
        except Exception as exc:                            # agent gone too
            t = f"<no log: {exc!r}>"
        tail = "\n".join(t.splitlines()[-40:])
        self._log(kind="worker_died", worker=w.id, node=w.node, exit_code=info.get("exit_code"), log=info.get("log"))
        return RuntimeError(f"{what} {w.id} on {w.node} exited with {info.get('exit_code')} {when}; "
                            f"log {info.get('log')} ends with:\n{tail}")

    async def _wait_ready(self, w: WorkerHandle) -> dict:
        """Wait for a diffusion worker's ready message; fail fast (with its log tail) if its process exits."""
        deadline = time.time() + float(self.cfg.get("ready_timeout_s", 1800))
        while True:
            try:
                return await asyncio.wait_for(asyncio.shield(w.ready), 5.0)
            except asyncio.TimeoutError:
                pass
            info = (await self.agent(w.node).call("status"))["procs"].get(w.id)
            if info is not None and not info["alive"]:
                raise await self._dead_error(w, info, "diffusion worker")
            if time.time() > deadline:
                raise TimeoutError(f"diffusion worker {w.id} on {w.node} alive but sent no ready message in "
                                   f"{self.cfg.get('ready_timeout_s', 1800)} s (cannot reach the orchestrator at "
                                   f"{self.cfg['orchestrator_host']}:{self.cfg.get('orchestrator_port', 7200)}?); log {info and info['log']}")

    async def _wait_http(self, w: WorkerHandle):
        deadline = time.time() + float(self.cfg.get("ready_timeout_s", 1800))
        while time.time() < deadline:
            st = await self.agent(w.node).call("status")
            info = st["procs"].get(w.id)
            if info is not None and not info["alive"]:
                raise await self._dead_error(w, info, "PE server")
            try:
                async with self.http.get(w.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        body = {"input_ids": [1000, 1001, 1002, 1003], "stream": False,
                                "sampling_params": {"temperature": 0.0, "max_new_tokens": 4, "ignore_eos": True}}
                        async with self.http.post(w.url + "/generate", json=body, timeout=600) as g:
                            if g.status == 200:
                                return
            except Exception:
                pass
            await asyncio.sleep(0.25)
        raise TimeoutError(f"PE server {w.id} not ready")

    async def _retire_worker(self, w: WorkerHandle, evacuate: bool = True):
        w.alive = False
        for k, v in list(RealBackend.pool.items()):
            if v is w:
                del RealBackend.pool[k]
        if evacuate and w.kind in ("dit_vae", "denoiser", "encoder"):
            await self._evacuate(w)
        # grace: SIGTERM -> SIGKILL delay on the agent. The RPC itself must outlive grace + reaping: an SGLang server
        # (several processes) can take seconds to exit.
        grace = float(self.cfg.get("kill_grace_s", 2.0))
        rep = await self.agent(w.node).call("kill", id=w.id, grace=grace, timeout=grace + 90.0)
        for c in self.const_at.values():
            c.discard(w.id)
        self._log(kind="worker_retired", worker=w.id, **{k: rep.get(k) for k in ("exit_code", "kill_s", "lived_s", "shm_removed")})

    def _new_handle(self, raw) -> WorkerHandle:
        kind = "pe" if raw["template"] in PE_TEMPLATES else (template_role(raw["template"]) or ("unsupported",))[0]
        node = self.node_of(raw)
        gid = "cpu" if not raw["gpu_ids"] else "g" + "_".join(str(g) for g in raw["gpu_ids"])
        wid = f"{node}.{gid}.{raw['template']}.{next(_ids)}.{int(time.time() * 1000) % 10**8}"
        w = WorkerHandle(self.key_of(raw), raw, node, kind, wid)
        RealBackend.shared["handles"][wid] = w
        return w

    async def start(self, physicals) -> None:
        await self._infra()
        await self.stage_weights()
        await self._uwm_start()
        want = {self.key_of(p.raw): p for p in physicals}
        stale = [w for k, w in RealBackend.pool.items() if k not in want]
        await asyncio.gather(*(self._retire_worker(w, evacuate=False) for w in stale))
        launches = []
        for key, p in want.items():
            w = RealBackend.pool.get(key)
            if w is not None and w.alive and w.ready_info is not None:
                self.counts["reused"] += 1
            else:
                if w is not None:
                    await self._retire_worker(w, evacuate=False)
                w = self._new_handle(p.raw)
                RealBackend.pool[key] = w
                launches.append(self._launch(w))
            w.physical_uid = p.uid
            self.by_physical[p.uid] = w
        await asyncio.gather(*launches)
        await self._free_everything()
        await self._warmup(physicals)
        if int(self.cfg.get("gpu_sample_ms", 0)) > 0:      # functional demos only: sampling stays off in timed runs
            for node in self.cfg["nodes"]:
                await self.agent(node).call("gpu_sampler_start", interval_ms=int(self.cfg["gpu_sample_ms"]),
                                            path=os.path.join(self.cfg.get("agent_log_dir", "/tmp/pave_ae/agent"),
                                                              f"gpu_{self.out_dir.parent.name}.csv"))

    async def _free_everything(self):
        """Reused workers may still hold data of the previous run."""
        for w in set(self.by_physical.values()):
            if w.kind != "pe":
                self._ctl_send(w, {"op": "free", "keys": ["*"]})
        self.loc.clear()

    async def _warmup(self, physicals):
        """One short request through every lane before time zero (not timed): catches broken workers early.

        The TE runs once. Each DiT worker then gets its own copy of the TE output (a request of its own) and runs a
        2-step DiT, plus a decode on a DiT+VAE worker, at the same time as the other DiT workers. Cluster key
        "warmup": "serial" runs the DiT workers one after another instead (the old way, kept to compare)."""
        ws = [self.by_physical[p.uid] for p in physicals]
        te = next(w for w in ws if w.kind == "encoder")
        dits = list(dict.fromkeys(w for w in ws if w.kind in ("denoiser", "dit_vae")))
        serial = self.cfg.get("warmup", "parallel") == "serial"
        rid = f"warmup{next(_ids)}"
        took = {}
        guard = asyncio.ensure_future(self._guard_jobs([te, *dits], "during the warm-up"))

        async def one(i, w):
            sub = f"{rid}.{i}"
            await self._copy_te(rid, sub, w)
            t1 = time.time()
            await self._warm_dit(sub, w)
            took[w.id] = round(time.time() - t1, 3)

        try:
            res = await self._job(te, "TE", self._te_header(rid, "a cat walks on the grass", 0))
            self._note_te(rid, te, res)
            t0 = time.time()
            if serial:
                for i, w in enumerate(dits):
                    await one(i, w)
            else:     # wait for every worker before raising, so no warm-up job is left running behind the error
                outs = await asyncio.gather(*(one(i, w) for i, w in enumerate(dits)), return_exceptions=True)
                errs = [o for o in outs if isinstance(o, BaseException)]
                if errs:
                    raise errs[0]
        finally:
            guard.cancel()
            for i in range(len(dits)):
                self._drop_request(f"{rid}.{i}")
            self._drop_request(rid)
        self._log(kind="warmup_done", seconds=time.time() - t0, mode="serial" if serial else "parallel",
                  workers=len(dits), per_worker_s=took)

    async def _guard_jobs(self, workers, when):
        """Before time zero there is no watchdog: fail the jobs of a worker whose process is gone, so the start-up
        does not wait forever on a dead worker."""
        period = float(self.cfg.get("watchdog_s", 10.0))
        while True:
            await asyncio.sleep(period)
            for node in sorted({w.node for w in workers}):
                try:
                    procs = (await self.agent(node).call("status", timeout=30))["procs"]
                except Exception as exc:
                    self._log(kind="guard_status_failed", node=node, error=repr(exc))
                    continue
                for w in workers:
                    info = procs.get(w.id) if w.node == node else None
                    if info is None or info["alive"] or not (w.active_jobs or w.ctl_waiting):
                        continue
                    self._fail_waits(w, await self._dead_error(w, info, "worker", when))

    async def _copy_te(self, rid, sub, w):
        """Give warm-up request `sub` its own copy of request `rid`'s TE output, on worker w (the source keeps it)."""
        r = self.req[rid]
        src = self.loc[r["te"]]
        key = f"{sub}:te"
        off = (await self._ctl(w, "alloc", key=key, size=src["size"]))["offset"]
        self.req[sub] = {"pe_ids": [], "pe_text": [], "fields": json.loads(json.dumps(r["fields"]))}
        if r.get("const"):
            self.req[sub]["const"] = r["const"]
        self.loc[key] = {"worker": w, "size": src["size"], "manifest": src["manifest"], "moving": None}
        self.req[sub]["te"] = key          # registered before the push: a failed push still frees the slot
        await self._ctl(src["worker"], "push", timeout=600, key=r["te"], dest=w.data, dest_offset=off, free_after=False)

    async def _warm_dit(self, rid, w):
        await self._ensure_inputs(rid, "DiT", w)
        h = self._dit_header(rid, w, start=0, attempt=f"w{next(_ids)}")
        h["stop_after_steps"] = 2
        res = await self._job(w, "DiT", h)
        self._note_dit(rid, w, res)
        skey = res["out"]["key"]
        if w.kind == "dit_vae":      # decode the 2-step latents: same shapes as a real decode
            await self._job(w, "VAE", {"request_id": rid, "fields": self.req[rid]["fields"],
                                       "inputs": [{"key": skey, "manifest": res["out"]["manifest"], "free": "always",
                                                   "rename": {"__resume_latents__": "latents"}, "only": ["latents"]}]})
        else:
            self._ctl_send(w, {"op": "free", "keys": [skey]})
        self.loc.pop(skey, None)
        self.req[rid]["resume"] = None

    def mark_run_start(self) -> None:
        super().mark_run_start()
        self.wall_t0 = time.time()
        self._log(kind="run_start")
        self.watchdog = asyncio.ensure_future(self._watchdog())

    async def _watchdog(self):
        """During a run: a worker process that exits, or a job without progress for stall_timeout_s (a DiT job reports
        every step), fails the run, so the matrix retries it with fresh workers instead of counting its requests as
        missed. (An n-GPU worker exits as a whole when one of its ranks fails.)"""
        period = float(self.cfg.get("watchdog_s", 10.0))
        stall = float(self.cfg.get("stall_timeout_s", 900.0))
        while self.pending_error is None:
            await asyncio.sleep(period)
            now = time.time()
            for jid, job in list(self.jobs.items()):
                idle = now - job.get("t_last", job["t_send"])
                if idle > stall:
                    self.fail(RuntimeError(f"job {jid} ({job['lane']}) on worker {job['worker'].id}: no progress for "
                                           f"{idle:.0f} s (stall_timeout_s {stall:.0f})"))
                    return
            workers = [w for w in set(self.by_physical.values()) if w.alive and w.ready_info is not None]
            for node in sorted({w.node for w in workers}):
                try:
                    procs = (await self.agent(node).call("status", timeout=30))["procs"]
                except Exception as exc:
                    self._log(kind="watchdog_status_failed", node=node, error=repr(exc))
                    continue
                for w in workers:
                    info = procs.get(w.id) if w.node == node else None
                    if info is not None and not info["alive"] and w.alive:
                        for _ in range(25):           # the agent records the exit code once the process group is gone
                            if info.get("exit_code") is not None:
                                break
                            await asyncio.sleep(0.2)
                            info = (await self.agent(node).call("status", timeout=30))["procs"].get(w.id) or info
                        self.fail(await self._dead_error(w, info, "worker", "during the run"))
                        return

    # ------------------------------------------------------------------ worker messages
    async def _router_loop(self):
        router = RealBackend.shared["router"]
        while True:
            ident, raw = await router.recv_multipart()
            ident = ident.decode()
            h = json.loads(raw)
            sh = RealBackend.shared
            w = sh["handles"].get(ident)
            op = h.get("op")
            if op == "ready":
                if w is not None and not w.ready.done():
                    w.ready.set_result(h)
                continue
            if op in ("alloc_ok", "pushed", "pong"):
                fut = sh["ctl"].pop(h.get("msg") if op != "pong" else f"pong:{ident}", None)
                if fut is not None and not fut.done():
                    fut.set_result(h)
                continue
            be = sh.get("backend")
            if be is not None:
                be._on_worker_message(w, h)

    def _ctl_send(self, w: WorkerHandle, msg: dict):
        router = RealBackend.shared["router"]
        sent = asyncio.ensure_future(router.send_multipart([w.id.encode(), json.dumps(msg).encode()]))
        sent.add_done_callback(lambda f: self._sent(w, msg, f))

    def _sent(self, w: WorkerHandle, msg: dict, f):
        """A send to a worker that is gone fails at once (the router knows no such peer): fail what waits on it."""
        if f.cancelled() or f.exception() is None:
            return
        self._log(kind="send_failed", worker=w.id, op=msg.get("op"), error=repr(f.exception()))
        self._fail_waits(w, RuntimeError(f"could not send {msg.get('op')} to worker {w.id} ({f.exception()!r}): "
                                         f"its process is gone or not connected"))

    def _fail_waits(self, w: WorkerHandle, err: Exception):
        """Fail every job and control call that waits on worker w (it cannot answer any more)."""
        for jid in list(w.active_jobs):
            job = self.jobs.pop(jid, None)
            if job is not None and not job["future"].done():
                job["future"].set_exception(err)
        for mid in list(w.ctl_waiting):
            fut = RealBackend.shared["ctl"].pop(mid, None)
            if fut is not None and not fut.done():
                fut.set_exception(err)

    async def _ctl(self, w: WorkerHandle, op: str, timeout: float = 120.0, **kw) -> dict:
        mid = f"m{next(_ids)}"
        fut = asyncio.get_running_loop().create_future()
        RealBackend.shared["ctl"][mid] = fut
        w.ctl_waiting.add(mid)
        try:
            self._ctl_send(w, {"op": op, "msg": mid, **kw})
            rep = await asyncio.wait_for(fut, timeout)
        finally:
            w.ctl_waiting.discard(mid)
            RealBackend.shared["ctl"].pop(mid, None)
        if rep.get("error"):
            raise RuntimeError(f"{op} on {w.id} failed: {rep['error']}\n{rep.get('trace', '')}")
        return rep

    def _start_job(self, w: WorkerHandle, lane: str, header: dict, job_id: str | None = None, on_step=None) -> asyncio.Future:
        jid = job_id or f"{header['request_id']}.{lane}.{next(_ids)}"
        fut = asyncio.get_running_loop().create_future()
        self.jobs[jid] = {"future": fut, "worker": w, "lane": lane, "on_step": on_step, "t_send": time.time()}
        w.active_jobs.add(jid)

        def cleanup(_):
            w.active_jobs.discard(jid)
        fut.add_done_callback(cleanup)
        self._ctl_send(w, dict(header, op="run", job=jid, lane=lane))
        return fut

    async def _job(self, w, lane, header, job_id=None, on_step=None) -> dict:
        return await self._start_job(w, lane, header, job_id, on_step)

    def _on_worker_message(self, w, h):
        op = h.get("op")
        if op == "video":
            self.hashes[h["request_id"]] = h["sha256"]
            self._log(kind="video", request=h["request_id"], sha256=h["sha256"], sample=h.get("sample"))
            return
        job = self.jobs.get(h.get("job"))
        if job is None:
            return
        if op == "step":
            job["t_last"] = time.time()
            if job["on_step"] is not None:
                job["on_step"](h)
            return
        self.jobs.pop(h["job"], None)
        if op == "error":
            job["future"].set_exception(RuntimeError(f"worker {w.id if w else '?'} {h.get('lane')}: {h.get('error')}\n{h.get('trace')}"))
        elif not job["future"].done():
            h["t_recv"] = time.time()
            job["future"].set_result(h)

    # ------------------------------------------------------------------ data locations and moves
    def _keys_for(self, rid, stage) -> list[str]:
        r = self.req.get(rid, {})
        if stage == "DiT":
            keys = [k for k in (r.get("te"), r.get("resume")) if k]
            return keys
        if stage == "VAE":
            return [r["dit"]] if r.get("dit") else []
        return []

    async def _move(self, key: str, dest: WorkerHandle):
        info = self.loc.get(key)
        if info is None:
            raise RuntimeError(f"no location for {key}")
        while info.get("moving") is not None:
            await info["moving"]
        if info["worker"] is dest:
            return
        fut = asyncio.get_running_loop().create_future()
        info["moving"] = fut
        try:
            src = info["worker"]
            t0 = time.time()
            off = (await self._ctl(dest, "alloc", key=key, size=info["size"]))["offset"]
            res = await self._ctl(src, "push", timeout=600, key=key, dest=dest.data, dest_offset=off, free_after=True)
            info["worker"] = dest
            self.move_stats["moves"] += 1
            self.move_stats["bytes"] += res["bytes"]
            self.move_stats["seconds"] += res["seconds"]
            self._log(kind="move", key=key, src=src.id, dst=dest.id, bytes=res["bytes"], how=res["how"],
                      push_s=res["seconds"], total_s=time.time() - t0)
        finally:
            info["moving"] = None
            fut.set_result(None)

    async def _ensure_const(self, ckey: str, dest: WorkerHandle):
        holders = self.const_at.setdefault(ckey, set())
        if dest.id in holders:
            return
        lock = self.const_meta[ckey].setdefault("locks", {}).setdefault(dest.id, asyncio.Lock())
        async with lock:
            if dest.id in holders:
                return
            hs = [RealBackend.shared["handles"][h] for h in holders if RealBackend.shared["handles"][h].alive]
            src = next((h for h in hs if h.node == dest.node), hs[0] if hs else None)
            if src is None:
                raise RuntimeError(f"no live holder of {ckey}")
            meta = self.const_meta[ckey]
            off = (await self._ctl(dest, "alloc", key=ckey, size=meta["size"]))["offset"]
            res = await self._ctl(src, "push", key=ckey, dest=dest.data, dest_offset=off, free_after=False)
            holders.add(dest.id)
            self._log(kind="const_copy", key=ckey, src=src.id, dst=dest.id, bytes=res["bytes"], how=res["how"], push_s=res["seconds"])

    async def _ensure_inputs(self, rid, stage, w: WorkerHandle):
        t0 = time.time()
        moves = [self._move(k, w) for k in self._keys_for(rid, stage)]
        ckey = self.req.get(rid, {}).get("const")
        if stage == "DiT" and ckey:
            moves.append(self._ensure_const(ckey, w))
        await asyncio.gather(*moves)
        self.move_stats["waited_s"] += time.time() - t0

    def on_queue_enter(self, lane, request_id) -> None:
        """Prefetch: start moving the request's inputs to the worker of the lane it was just queued on."""
        if lane.stage not in ("DiT", "VAE") or request_id not in self.req:
            return
        w = self.by_physical.get(lane.physical_uid)
        if w is not None and w.data is not None:
            self._spawn(self._ensure_inputs(request_id, lane.stage, w))

    async def _evacuate(self, w: WorkerHandle):
        """Move request data off a worker that is about to stop."""
        mine = [k for k, v in self.loc.items() if v["worker"] is w]
        for key in mine:
            rid = int(key.split(":")[0]) if key.split(":")[0].isdigit() else None
            dest = None
            if rid is not None and rid in self.engine.requests:
                owner = self.engine.requests[rid].owner
                if owner is not None:
                    dest = self.by_physical.get(self.engine.lanes[owner].physical_uid)
            if dest is None or dest is w or dest.data is None:
                cands = [x for x in set(self.by_physical.values()) if x is not w and x.alive and x.data is not None]
                cands.sort(key=lambda x: (x.node != w.node, x.kind == "encoder"))
                if not cands:
                    raise RuntimeError(f"nowhere to move {key} before retiring {w.id}")
                dest = cands[0]
            await self._move(key, dest)
            self.counts["evacuated"] += 1

    def _drop_request(self, rid):
        r = self.req.pop(rid, {})
        for k in (r.get("te"), r.get("dit"), r.get("resume")):
            info = self.loc.pop(k, None) if k else None
            if info is not None and info["worker"].alive:
                self._ctl_send(info["worker"], {"op": "free", "keys": [k]})

    # ------------------------------------------------------------------ headers and bookkeeping per stage
    def _te_header(self, rid, prompt, seed) -> dict:
        return {"request_id": rid, "prompt": prompt, "seed": seed, **self.video, "out_key": f"{rid}:te",
                "regen_noise": self.regen_noise, "cache_const": self.cache_const}

    def _note_te(self, rid, w, res):
        r = self.req.setdefault(rid, {"pe_ids": [], "pe_text": []})
        out = res["out"]
        self.loc[out["key"]] = {"worker": w, "size": out["size"], "manifest": out["manifest"], "moving": None}
        r.update(te=out["key"], fields=res["fields"])
        if res.get("const"):
            c = res["const"]
            self.const_meta.setdefault(c["key"], {"size": c["size"], "manifest": c["manifest"]})
            self.const_at.setdefault(c["key"], set()).add(w.id)
            r["const"] = c["key"]

    def _dit_header(self, rid, w, start, attempt) -> dict:
        r = self.req[rid]
        inputs = [{"key": r["te"], "manifest": self.loc[r["te"]]["manifest"], "free": "done"}]
        if r.get("const"):
            inputs.append({"key": r["const"], "manifest": self.const_meta[r["const"]]["manifest"], "free": "never"})
        h = {"request_id": rid, "fields": r["fields"], "start_step": start, "out_key": f"{rid}:dit",
             "state_key": f"{rid}:resume:{attempt}"}
        if start:
            res = r["resume_hdr"]
            inputs.append({"key": r["resume"], "manifest": self.loc[r["resume"]]["manifest"], "free": "always"})
            h["sched_scalars"] = res["sched_scalars"]
        h["inputs"] = inputs
        return h

    def _note_dit(self, rid, w, res):
        r = self.req[rid]
        for k in res.get("freed", []):
            self.loc.pop(k, None)
        if r.get("resume") in res.get("freed", []):
            r["resume"] = None
        out = res["out"]
        self.loc[out["key"]] = {"worker": w, "size": out["size"], "manifest": out["manifest"], "moving": None}
        if res["op"] == "paused":
            r["resume"], r["resume_hdr"] = out["key"], res
        else:
            r["dit"], r["te"] = out["key"], None
            r["dit_fields"] = res["fields"]

    # ------------------------------------------------------------------ engine interface
    def dispatch(self, lane, run, payload, seq):
        w = self.by_physical[lane.physical_uid]
        coro = {"PE": self._run_pe, "TE": self._run_te, "DiT": self._run_dit, "VAE": self._run_vae}[lane.stage]
        run.worker = {"worker": w.id, "pause": False, "pause_seq": None, "pause_payload": None}
        self._spawn(coro(w, lane, run, payload, seq))

    def request_pause(self, lane, run, payload, seq, hint_tick):
        if not isinstance(run.worker, dict) or run.worker.get("done"):
            return
        self.counts["pause"] += 1
        run.worker.update(pause=True, pause_seq=seq, pause_payload=dict(payload), pause_wall=time.time())
        w = self.by_physical[lane.physical_uid]
        if lane.stage == "PE" and run.worker.get("rid") and run.worker.get("sent"):
            self._spawn(self._abort_pe(w, run.worker["rid"]))
        elif lane.stage == "DiT" and run.worker.get("job"):
            self._ctl_send(w, {"op": "pause", "job": run.worker["job"]})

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
    async def _run_pe(self, w, lane, run, payload, seq):
        rid = run.request_id
        req = self.engine.requests[rid]
        d = self.req.setdefault(rid, {"pe_ids": [], "pe_text": []})
        if len(d["pe_ids"]) != run.initial_progress:
            raise RuntimeError(f"request {rid}: {len(d['pe_ids'])} tokens kept but engine says {run.initial_progress}")
        n = run.target_progress - run.initial_progress          # exactly the rest of the rewrite
        ids = input_ids(self.seed, rid, req.input_tokens) + d["pe_ids"]
        srv_rid = f"pave-{rid}-a{run.attempt_id}"
        run.worker["rid"] = srv_rid
        if run.worker.get("pause"):          # migrated before it was sent: nothing produced here
            run.worker["done"] = True
            self.engine.post(self.clock.now_tick(), "boundary", {**run.worker["pause_payload"], "progress": run.initial_progress},
                             run.worker["pause_seq"])
            return
        self.counts["pe"] += 1
        body = {"input_ids": ids, "rid": srv_rid, "stream": True,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": n, "min_new_tokens": n, "ignore_eos": True}}
        if self.cfg.get("fake_speed"):
            body["fake"] = {"ttft": self._fake(run.ttft_ticks / 1e9), "tpot": self._fake(run.tpot_ticks / 1e9)}
        t_send = time.time()
        got, out_ids, text, meta, first_tok = 0, [], "", {}, None
        async with self.http.post(w.url + "/generate", json=body) as r:
            run.worker["sent"] = True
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
                    first_tok = first_tok or time.time()
                    run.record(self.clock.now_tick(), run.initial_progress + got)
                out_ids = chunk.get("output_ids", out_ids)
                text = chunk.get("text", text)
                if run.worker.get("pause") and not run.worker.get("abort_sent"):
                    run.worker["abort_sent"] = True
                    self._spawn(self._abort_pe(w, srv_rid))
        kept = list(out_ids)[:got]
        if len(kept) != got:
            raise RuntimeError(f"request {rid}: server reported {got} tokens but returned {len(kept)} ids")
        d["pe_ids"] += kept
        d["pe_text"].append(text)
        self._log(kind="job", stage="PE", request=rid, attempt=run.attempt_id, worker=w.id, tokens=got, target=n,
                  input_len=len(ids), t_send=t_send, t_first_token=first_tok, t_end=time.time(),
                  finish=meta.get("finish_reason"), paused=run.worker["pause"])
        run.worker["done"] = True
        if got >= n:
            import hashlib
            self._log(kind="pe_tokens", request=rid, tokens=len(d["pe_ids"]), attempts=len(d["pe_text"]),
                      sha256=hashlib.sha256(json.dumps(d["pe_ids"]).encode()).hexdigest())
            self.engine.post(self.clock.now_tick(), "completion", {**payload, "progress": run.target_progress}, seq)
        elif run.worker["pause"]:
            self.engine.post(self.clock.now_tick(), "boundary", {**run.worker["pause_payload"], "progress": run.initial_progress + got},
                             run.worker["pause_seq"])
        else:
            raise RuntimeError(f"PE request {rid} ended after {got}/{n} tokens: {meta.get('finish_reason')}")

    async def _abort_pe(self, w, srv_rid):
        async with self.http.post(w.url + "/abort_request", json={"rid": srv_rid}) as r:
            await r.read()

    async def _run_te(self, w, lane, run, payload, seq):
        rid = run.request_id
        d = self.req.setdefault(rid, {"pe_ids": [], "pe_text": []})
        prompt = "".join(d["pe_text"]) or " "
        self.counts["te"] += 1
        h = self._te_header(rid, prompt, rid)
        if self.cfg.get("fake_speed"):
            h["fake_s"] = self._fake(run.duration_s)
        res = await self._job(w, "TE", h)
        self._note_te(rid, w, res)
        self._log(kind="job", stage="TE", request=rid, attempt=run.attempt_id, worker=w.id, w_start=res.get("t_start"),
                  w_end=res.get("t_end"), t_recv=res["t_recv"], prompt_chars=len(prompt), out_bytes=res["out"]["size"])
        run.worker["done"] = True
        self.engine.post(self.clock.now_tick(), "completion", {**payload, "progress": 1}, seq)

    async def _run_dit(self, w, lane, run, payload, seq):
        rid = run.request_id
        start = run.initial_progress
        t_wait = time.time()
        await self._ensure_inputs(rid, "DiT", w)
        if start and self.req[rid].get("resume") is None:
            raise RuntimeError(f"request {rid}: no resume state for step {start}")
        if start and int(self.req[rid]["resume_hdr"]["step"]) != start:
            raise RuntimeError(f"request {rid}: resume state is at step {self.req[rid]['resume_hdr']['step']}, engine says {start}")
        jid = f"{rid}.DiT.a{run.attempt_id}"

        def on_step(h):
            run.record(self.clock.now_tick(), int(h["step"]))
        self.counts["dit"] += 1
        t_send = time.time()
        h = self._dit_header(rid, w, start, run.attempt_id)
        if self.cfg.get("fake_speed"):
            h["fake_step_s"] = self._fake(run.full_dit_ticks / 1e9 / 50)
        fut = self._start_job(w, "DiT", h, job_id=jid, on_step=on_step)
        run.worker["job"] = jid
        if run.worker.get("pause"):          # pause requested before the job was sent
            self._ctl_send(w, {"op": "pause", "job": jid})
        res = await fut
        run.worker["done"] = True
        self._note_dit(rid, w, res)
        self._log(kind="job", stage="DiT", request=rid, attempt=run.attempt_id, worker=w.id, start_step=start, op=res["op"],
                  step=res.get("step"), input_wait_s=t_send - t_wait, t_send=t_send, w_start=res.get("t_start"),
                  w_end=res.get("t_end"), t_recv=res["t_recv"], noise_regenerated=res.get("noise_regenerated"))
        if res["op"] == "paused":
            run.record(self.clock.now_tick(), int(res["step"]))
            self.engine.post(self.clock.now_tick(), "boundary", {**run.worker["pause_payload"], "progress": int(res["step"])},
                             run.worker["pause_seq"])
        else:
            self.engine.post(self.clock.now_tick(), "completion", {**payload, "progress": run.target_progress}, seq)

    async def _run_vae(self, w, lane, run, payload, seq):
        rid = run.request_id
        t_wait = time.time()
        await self._ensure_inputs(rid, "VAE", w)
        r = self.req[rid]
        save = self.samples_left > 0
        self.samples_left -= int(save)
        self.counts["vae"] += 1
        t_send = time.time()
        h = {"request_id": rid, "fields": r["dit_fields"], "save_sample": save, "fps": self.video.get("fps", 16),
             "inputs": [{"key": r["dit"], "manifest": self.loc[r["dit"]]["manifest"], "free": "always"}]}
        if self.cfg.get("fake_speed"):
            h["fake_s"] = self._fake(run.duration_s)
        res = await self._job(w, "VAE", h)
        self.loc.pop(r["dit"], None)
        self._log(kind="job", stage="VAE", request=rid, attempt=run.attempt_id, worker=w.id, input_wait_s=t_send - t_wait,
                  shape=res.get("shape"), t_send=t_send, w_start=res.get("t_start"), w_end=res.get("t_end"), t_recv=res["t_recv"])
        self.req.pop(rid, None)
        run.worker["done"] = True
        self.engine.post(self.clock.now_tick(), "completion", {**payload, "progress": 1}, seq)

    # ------------------------------------------------------------------ end of run
    async def stop_all(self):
        """Stop in-flight work at the end of a run; keep the workers for the next run's start-up."""
        if self.watchdog is not None:
            self.watchdog.cancel()
            self.watchdog = None
        for task in list(self.tasks):
            task.cancel()
        for jid, job in list(self.jobs.items()):
            if job["lane"] == "DiT":
                self._ctl_send(job["worker"], {"op": "pause", "job": jid})
        for w in set(self.by_physical.values()):
            if w.kind == "pe" and w.url:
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
                RealBackend.shared["ctl"][f"pong:{w.id}"] = fut
                self._ctl_send(w, {"op": "ping"})
                try:
                    pong = await asyncio.wait_for(fut, 10)
                except asyncio.TimeoutError:
                    break
                if not pong.get("inflight"):
                    self._log(kind="worker_stats", worker=w.id, stats=pong.get("stats"), data=pong.get("data_stats"))
                    break
                await asyncio.sleep(0.5)
        await asyncio.sleep(2.0)            # aborted PE requests drain
        if int(self.cfg.get("gpu_sample_ms", 0)) > 0:
            for node in self.cfg["nodes"]:
                try:
                    await self.agent(node).call("gpu_sampler_stop")
                except Exception:
                    pass
        self._log(kind="run_end", counts=self.counts, moves=self.move_stats)
        self.joblog.close()
        if self.http is not None:
            await self.http.close()
            self.http = None

    @classmethod
    async def shutdown_all(cls):
        for node, ag in cls.shared.get("agents", {}).items():
            try:
                st = await ag.call("status", timeout=30)
                for wid, info in st["procs"].items():
                    if info["alive"]:
                        await ag.call("kill", id=wid, grace=2.0, timeout=90)
            except Exception as exc:
                print(f"shutdown on {node} failed: {exc!r}", flush=True)
        cls.pool.clear()

    def manifest(self) -> dict:
        return {"backend": self.name, "counts": dict(self.counts), "video": self.video, "models": self.models,
                "model_paths": self.model_paths, "pe_model": self.P["pe_model"], "generator": self.P["generator"],
                "regen_noise": self.regen_noise, "cache_const": self.cache_const, "moves": self.move_stats,
                "launches": self.launch_log, "errors": self.errors, "videos_hashed": len(self.hashes),
                "wall_t0": self.wall_t0, "workers": {uid: w.id for uid, w in self.by_physical.items()}}
