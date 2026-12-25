"""ProfileBackend: emulated workers that take exactly the profile time, on any clock.

Each dispatched request becomes an asyncio task that sleeps until each token / denoising step is done, records the
progress, and posts the completion; a pause request stops it at the next boundary; a launch sleeps for the profile
startup time. On the virtual clock this reproduces the simulator exactly; on the real clock it is a dry run of a
full experiment without GPUs (same engine, same loop, same logs).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from pave_sim.timing import rounded_ratio

from .base import Backend


def checkpoints(run):
    """(tick, progress) after each unit of work, as the simulator's analytic Execution defines them."""
    n = run.target_progress - run.initial_progress
    if run.stage == "PE":
        origin = run.start_tick + run.ttft_ticks
        return [(origin + (k - 1) * run.tpot_ticks, run.initial_progress + k) for k in range(1, n + 1)]
    if run.stage == "DiT":
        return [(run.start_tick + rounded_ratio(k * run.full_dit_ticks, 50), run.initial_progress + k) for k in range(1, n + 1)]
    return [(run.finish_tick, run.target_progress)]


@dataclass
class _Job:
    lane: str
    run: object
    payload: dict
    seq: int
    pause_at: int | None = None
    pause_payload: dict | None = None
    pause_seq: int | None = None
    task: asyncio.Task | None = None
    done: bool = False


class ProfileBackend(Backend):
    name = "profile"

    def __init__(self, clock):
        super().__init__(clock)
        self.jobs: dict[str, _Job] = {}
        self.launches: set[asyncio.Task] = set()
        self.retired: list[str] = []
        self.counts = {"dispatch": 0, "pause": 0, "pause_immediate": 0, "pause_after_finish": 0, "launch": 0}

    def dispatch(self, lane, run, payload, seq):
        if lane.uid in self.jobs and not self.jobs[lane.uid].done:
            raise RuntimeError(f"lane {lane.uid} is already running a request")
        job = _Job(lane.uid, run, payload, seq)
        job.task = asyncio.ensure_future(self._work(job))
        self.jobs[lane.uid] = job
        self.counts["dispatch"] += 1

    async def _work(self, job: _Job):
        run = job.run
        try:
            for tick, progress in checkpoints(run):
                await self.clock.sleep_until(tick)
                run.record(tick, progress)
                if job.pause_at is not None and tick >= job.pause_at and tick < run.finish_tick:
                    self._post_pause(job, tick)
                    return
            job.done = True
            self.engine.post(run.finish_tick, "completion", {**job.payload, "progress": run.target_progress}, job.seq)
        except asyncio.CancelledError:
            pass

    def _post_pause(self, job: _Job, tick: int):
        job.done = True
        self.engine.post(tick, "boundary", {**job.pause_payload, "progress": job.run.last_progress}, job.pause_seq)

    def request_pause(self, lane, run, payload, seq, hint_tick):
        job = self.jobs.get(lane.uid)
        if job is None or job.done or job.run is not run:
            return
        self.counts["pause"] += 1
        if hint_tick >= run.finish_tick:
            self.counts["pause_after_finish"] += 1      # finishes first; the simulator's boundary would be stale
            return
        job.pause_payload, job.pause_seq = dict(payload), seq
        now = self.clock.now_tick()
        if hint_tick <= now:
            self.counts["pause_immediate"] += 1
            job.task.cancel()
            self._post_pause(job, now)
        else:
            job.pause_at = hint_tick

    def retire(self, physicals):
        for p in physicals:
            for lane_uid in p.lanes:
                job = self.jobs.get(lane_uid)
                if job is not None and not job.done:
                    raise RuntimeError(f"retiring {lane_uid} while it runs a request")
            self.retired.append(p.uid)

    def launch(self, physical, payload, seq, planned_delay_ticks):
        self.counts["launch"] += 1
        ready_tick = self.clock.now_tick() + planned_delay_ticks
        if planned_delay_ticks <= 0:
            self.engine.post(ready_tick, "ready", payload, seq)
            return

        async def boot():
            await self.clock.sleep_until(ready_tick)
            self.engine.post(ready_tick, "ready", payload, seq)
        task = asyncio.ensure_future(boot())
        self.launches.add(task)
        task.add_done_callback(self.launches.discard)

    def busy(self):
        return any(not j.done for j in self.jobs.values()) or bool(self.launches)

    async def stop_all(self):
        for job in self.jobs.values():
            if job.task is not None and not job.task.done():
                job.task.cancel()
        for task in list(self.launches):
            task.cancel()
        await asyncio.sleep(0)

    def manifest(self):
        return {"backend": self.name, "counts": dict(self.counts), "retired": len(self.retired)}
