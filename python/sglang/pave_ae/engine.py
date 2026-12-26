"""LiveEngine: the simulator's decision code driven by a backend instead of analytic completion times.

Everything that decides (routing, the six controllers, source selection, draining, migration bookkeeping, launch
barriers, endpoint and state checks) is pave_sim's OsdiSimulator, unchanged. This class changes only where time
comes from:

- start(lane)       builds a LiveExecution (same profile prediction as the simulator, kept for records) and hands
                    it to the backend, which runs it and reports progress and completion.
- "completion"      the backend posts it when the worker finishes (simulator: scheduled at the predicted finish).
- "boundary"        begin_transition asks the backend to stop the running request at its next token/step boundary;
                    the backend posts it when the worker actually stopped.
- "ready"           launch_group retires the drained workers and asks the backend to start the target workers;
                    the backend posts it when they serve.
- arrivals, the 10 s monitor tick and group launches stay timers on the engine's own heap.

Events are processed in (tick, priority, sequence) order exactly like the simulator. A backend event takes the
sequence number reserved when the engine asked for it, which is where the simulator would have pushed it. With the
profile backend on the virtual clock, a run reproduces the simulator event for event (tests/test_parity.py).
"""
from __future__ import annotations

import asyncio
import heapq
import time
from dataclasses import asdict

from pave_sim.engine import PRIORITIES
from pave_sim.osdi.engine import OsdiSimulator
from pave_sim.timing import SEMANTICS, seconds, ticks

from .execution import LiveExecution

BACKEND_KINDS = ("completion", "boundary", "ready")


class LiveEngine(OsdiSimulator):
    def __init__(self, *args, backend, scored_ids=None, stop_tick: int | None = None, slo_s: float | None = None,
                 progress_every_s: float | None = None, **kwargs):
        self.backend = backend
        self.progress_every_s = progress_every_s
        self._booting = True
        super().__init__(*args, **kwargs)
        self._booting = False
        self.scored_ids = set(scored_ids) if scored_ids is not None else None
        self.scored_done = 0
        self.stop_tick = stop_tick
        self.slo_ticks = ticks(slo_s) if slo_s is not None else None
        self.stop_reason = None
        self._waiter: asyncio.Future | None = None
        self.loop_stats = {"tick_groups": 0, "events": 0, "control_cpu_s": 0.0, "max_group_cpu_s": 0.0, "late_ns_max": 0}
        backend.bind(self)

    # ------------------------------------------------------------------ backend <-> engine
    def schedule_tick(self, time: int, kind: str, payload: dict) -> None:
        if kind not in BACKEND_KINDS or self._booting:
            return super().schedule_tick(time, kind, payload)
        if self.max_events is not None and self.sequence >= self.max_events:
            raise RuntimeError(f"event budget exceeded: {self.max_events}")
        seq = self.sequence
        self.sequence += 1
        if kind == "completion":
            lane = self.lanes[payload["lane"]]
            self.backend.dispatch(lane, lane.current, payload, seq)
        elif kind == "boundary":
            lane = self.lanes[payload["lane"]]
            self.backend.request_pause(lane, lane.current, payload, seq, time)
        else:  # ready
            physical = self.physicals[payload["physical"]]
            self.backend.launch(physical, payload, seq, time - self.clock_tick)

    def post(self, tick: int, kind: str, payload: dict, seq: int) -> None:
        """Called by the backend (on the event loop) when a worker finished, stopped or became ready."""
        heapq.heappush(self.events, (int(tick), PRIORITIES[kind], seq, kind, payload))
        if self._waiter is not None and not self._waiter.done():
            self._waiter.set_result(None)

    def emit(self, event: str, **fields) -> None:
        super().emit(event, **fields)
        if event == "queue_enter":
            self.backend.on_queue_enter(self.lanes[fields["lane_uid"]], fields["request_id"])

    # ------------------------------------------------------------------ execution start (simulator code, live run)
    def start(self, lane) -> None:
        if not lane.ready or lane.current or not lane.waiting():
            return
        request_id = (lane.recovery if lane.recovery else lane.queue).popleft()
        request = self.requests[request_id]
        if request.owner != lane.uid or request.stage != lane.stage:
            raise RuntimeError("Queue ownership/stage mismatch")
        attempt = self.attempts[self.attempt_for[request_id]]
        if lane.stage == "PE":
            remaining = request.output_tokens - request.generated
            if remaining <= 0:
                raise RuntimeError("A completed PE request was enqueued again")
            match = self.case.profiles.pe(lane.raw["hardware"], lane.raw["bundle_size"], request.input_tokens + request.generated, remaining)
            run = LiveExecution(request_id=request_id, attempt_id=attempt["attempt_id"], stage=lane.stage, start_s=self.clock,
                                duration_s=match.duration_s, initial_progress=request.generated,
                                target_progress=request.output_tokens, pe=match)
            attempt["pe_profile"] = match.record()
        elif lane.stage == "DiT":
            if not 0 <= request.steps < 50:
                raise RuntimeError("A completed DiT request was enqueued again")
            latency = self.case.profiles.latency(lane.raw, "DiT", request.input_tokens, self.active_bin)
            run = LiveExecution(request_id=request_id, attempt_id=attempt["attempt_id"], stage=lane.stage, start_s=self.clock,
                                duration_s=(50 - request.steps) * latency / 50, initial_progress=request.steps,
                                target_progress=50, step_s=latency / 50, full_dit_s=latency)
        else:
            duration = self.case.profiles.latency(lane.raw, lane.stage, request.input_tokens, self.active_bin)
            run = LiveExecution(request_id, attempt["attempt_id"], lane.stage, self.clock, duration, 0, 1)
        lane.current = run
        lane.history.append(run)
        lane.version += 1
        attempt.update(start_s=self.clock, planned_service_s=run.duration_s, initial_progress=run.initial_progress)
        self.schedule_tick(run.finish_tick, "completion", {"lane": lane.uid, "version": lane.version, "attempt": run.attempt_id})
        self.emit("queue_exit", time_s=self.clock, request_id=request_id, lane_uid=lane.uid, reason="execution_start", attempt_id=run.attempt_id)
        self.emit("execution_start", time_s=self.clock, **attempt)

    # ------------------------------------------------------------------ backend-reported events
    def complete(self, payload: dict) -> None:
        lane = self.lanes[payload["lane"]]
        if lane.version == payload["version"] and lane.current is not None and lane.current.attempt_id == payload["attempt"]:
            run = lane.current
            if "progress" in payload and payload["progress"] != run.target_progress:
                raise RuntimeError(f"worker finished request {run.request_id} with {payload['progress']} of {run.target_progress} units")
            run.record(self.clock_tick, run.target_progress)
        self._last_closed = None
        super().complete(payload)
        rid, self._last_closed = self._last_closed, None
        if rid is not None and self.scored_ids is not None and rid in self.scored_ids and self.requests[rid].finished_s is not None:
            self.scored_done += 1

    def close_execution(self, lane, completed: bool) -> int:
        request_id = super().close_execution(lane, completed)
        self._last_closed = request_id
        return request_id

    def drain_boundary(self, payload: dict) -> None:
        lane = self.lanes[payload["lane"]]
        if lane.version != payload["version"] or lane.current is None:
            self.emit("stale_event_ignored", time_s=self.clock, kind="boundary", **payload)
            return
        # The backend posts a boundary only when the worker really stopped (a request that finished instead posts a
        # completion), so the simulator's "boundary at finish => complete" branch does not apply here.
        request_id = self.close_execution(lane, False)
        self.pending.append((request_id, True, "running_migration"))
        self.record_safe_lane(lane, request_id, migrated=True)
        self.check_groups()

    def launch_group(self, payload: dict) -> None:
        if self.transition is None or self.transition.id != payload["flip"]:
            return
        group = next(g for g in self.transition.groups if g.id == payload["group"])
        self.backend.retire([self.physicals[uid] for uid in group.sources])
        super().launch_group(payload)

    # ------------------------------------------------------------------ run loop
    def _done(self) -> bool:
        if self.completed == len(self.requests) and self.transition is None:
            self.stop_reason = "all_requests_finished"
            return True
        if self.scored_ids is not None and self.scored_done == len(self.scored_ids) and self.scored_ids:
            self.stop_reason = "all_scored_requests_finished"
            return True
        if self.stop_tick is not None and self.clock_tick >= self.stop_tick:
            self.stop_reason = "stop_time"
            return True
        if self.scored_ids and self.slo_ticks is not None and self.clock_tick > self.measure_last_arrival_tick():
            # every scored request still unfinished is already past its deadline: nothing left can change attainment
            late = max((ticks(self.requests[r].arrival_s) for r in self.scored_ids if self.requests[r].finished_s is None),
                       default=None)
            if late is not None and self.clock_tick > late + self.slo_ticks:
                self.stop_reason = "remaining_scored_past_deadline"
                return True
        return False

    def measure_last_arrival_tick(self) -> int:
        if not hasattr(self, "_last_scored_tick"):
            self._last_scored_tick = max(ticks(self.requests[r].arrival_s) for r in self.scored_ids)
        return self._last_scored_tick

    async def _wait(self, deadline: int | None) -> None:
        loop = asyncio.get_running_loop()
        self._waiter = loop.create_future()
        if self.events and self.events[0][0] <= self.backend.clock.now_tick():
            self._waiter.set_result(None)
        handle = None
        if deadline is not None:
            handle = self.backend.clock.call_at_tick(deadline, lambda w=self._waiter: w.done() or w.set_result(None))
        try:
            await self._waiter
        finally:
            if handle is not None:
                handle.cancel()
            self._waiter = None

    def _process_tick(self, time_tick: int) -> None:
        cpu0 = time.perf_counter()
        self.advance_tick(time_tick)
        while self.events and self.events[0][0] <= time_tick:
            _, _, _, kind, payload = heapq.heappop(self.events)
            self.loop_stats["events"] += 1
            if kind == "arrival":
                request_id = payload["request"]
                self.arrived.add(request_id)
                self.pending.append((request_id, False, "arrival"))
                self.emit("request_enter", time_s=self.clock, request_id=request_id)
            elif kind == "completion":
                self.complete(payload)
            elif kind == "boundary":
                self.drain_boundary(payload)
            elif kind == "monitor":
                self.monitor_tick()
            elif kind == "group_launch":
                self.launch_group(payload)
            elif kind == "ready":
                self.ready(payload)
        while self.pending:
            self.route(*self.pending.popleft())
        for lane in list(self.lanes.values()):
            self.start(lane)
        self.check_state()
        dt = time.perf_counter() - cpu0
        self.loop_stats["tick_groups"] += 1
        self.loop_stats["control_cpu_s"] += dt
        self.loop_stats["max_group_cpu_s"] = max(self.loop_stats["max_group_cpu_s"], dt)

    def progress_line(self, wall_s: float) -> str:
        """One status line for a person following a real run (not part of any result)."""
        stages: dict = {}
        for lane in self.lanes.values():
            st = stages.setdefault(lane.stage, [0, 0, 0])
            st[0] += lane.current is not None
            st[1] += 1
            st[2] += len(lane.queue)
        stop = "" if self.stop_tick is None else f"/{seconds(self.stop_tick):.0f}"
        scored = f" scored {self.scored_done}/{len(self.scored_ids)}" if self.scored_ids else ""
        return (f"[{self.run_id}] wall {wall_s:.0f}s clock {self.clock:.0f}{stop}s arrived {len(self.arrived)}/"
                f"{len(self.requests)} finished {self.completed}{scored} flips so far {len(self.flips)}"
                f"{' (one in progress)' if self.transition is not None else ''} | busy/lanes/queued "
                + " ".join(f"{s} {b}/{n}/{q}" for s, (b, n, q) in sorted(stages.items())))

    async def _progress(self, every_s: float) -> None:
        t0 = time.time()
        while True:
            await asyncio.sleep(every_s)
            print(self.progress_line(time.time() - t0), flush=True)

    async def run_async(self) -> dict:
        self.check_endpoint()
        await self.backend.start([p for p in self.live.values()])
        self.backend.mark_run_start()
        prog = asyncio.ensure_future(self._progress(self.progress_every_s)) if self.progress_every_s else None
        try:
            return await self._run_loop()
        finally:
            if prog is not None:
                prog.cancel()

    async def _run_loop(self) -> dict:
        clock = self.backend.clock
        while True:
            await clock.settle()
            self.backend.check()
            now = clock.now_tick()
            while self.events and self.events[0][0] <= now:
                tick = max(self.events[0][0], self.clock_tick)
                self.loop_stats["late_ns_max"] = max(self.loop_stats["late_ns_max"], now - tick)
                self._process_tick(tick)
                if self._done():
                    break
            if self._done():
                break
            if self.stop_tick is not None and now >= self.stop_tick:
                self.advance_tick(max(now, self.clock_tick))
                self._done()
                break
            deadline = self.events[0][0] if self.events else None
            if self.stop_tick is not None:
                deadline = self.stop_tick if deadline is None else min(deadline, self.stop_tick)
            if deadline is None and not self.backend.busy():
                raise RuntimeError("engine idle with unfinished requests and nothing running")
            await self._wait(deadline)
        await self.backend.stop_all()
        return self.result()

    def result(self) -> dict:
        return {
            "schema_version": 1, "run_id": self.run_id, "spec": asdict(self.spec),
            "requests": [asdict(r) for r in self.requests.values()], "attempts": self.attempts,
            "flips": self.flips, "instances": [asdict(p) for p in self.physicals.values()],
            "slo_baselines": self.case.slo_baselines(), "final_control_time_s": self.clock,
            "final_active_bin": self.active_bin, "level_log": self.level_log, "final_level": self.level,
            "stop_reason": self.stop_reason, "completed": self.completed, "arrived": len(self.arrived),
            "simulation_semantics": {**SEMANTICS, "arrival_mode": "explicit_request_list", "engine": "pave_ae_live",
                                     "backend": self.backend.name},
            "loop_stats": dict(self.loop_stats),
        }
