"""LiveExecution: one request running on one lane, with progress from observed checkpoints.

It keeps the interface of pave_sim.state.Execution, so routing, monitoring and controllers read it unchanged.
The profile prediction (start + TTFT + (n-1) TPOT, or steps x step time) is kept only for records and for the
estimated safe boundary written in transition records. Progress, busy time and work come only from what the
worker reported (tokens streamed, denoising steps finished), never from the prediction.
"""
from __future__ import annotations

import bisect

from pave_sim.state import Execution  # noqa: F401  (sys.path set by sglang.pave_ae)
from pave_sim.timing import seconds, ticks


class LiveExecution(Execution):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._t = [self.start_tick]
        self._p = [self.initial_progress]
        self.worker: dict = {}          # backend bookkeeping (worker id, wall times, server request id)

    # ------------------------------------------------------------------ observations
    def record(self, tick: int, progress: int) -> None:
        """A worker reported `progress` units done at `tick` (tokens for PE, steps for DiT, 1 at the end otherwise)."""
        if progress < self._p[-1]:
            raise RuntimeError(f"progress moved backward on request {self.request_id}: {progress} < {self._p[-1]}")
        progress = min(progress, self.target_progress)
        tick = max(tick, self._t[-1])
        if progress == self._p[-1]:
            return
        if tick == self._t[-1]:
            self._p[-1] = progress
        else:
            self._t.append(tick)
            self._p.append(progress)

    @property
    def last_tick(self) -> int:
        return self._t[-1]

    @property
    def last_progress(self) -> int:
        return self._p[-1]

    # ------------------------------------------------------------------ Execution interface
    def progress_at(self, time_s: float) -> int:
        t = ticks(time_s)
        if self.end_tick is not None:
            t = min(t, self.end_tick)
        i = bisect.bisect_right(self._t, t) - 1
        return self._p[i] if i >= 0 else self.initial_progress

    def _end_or(self, hi_tick: int) -> int:
        return self.end_tick if self.end_tick is not None else hi_tick

    def busy_overlap(self, lo: float, hi: float) -> float:
        hi_t = ticks(hi)
        end = min(hi_t, self._end_or(hi_t))
        return seconds(max(0, end - max(ticks(lo), self.start_tick)))

    def work_between(self, lo: float, hi: float) -> float:
        lo_t, hi_t = ticks(lo), ticks(hi)
        if hi_t < self.start_tick or (self.end_tick is not None and lo_t >= self.end_tick):
            return 0.0
        before = self.initial_progress if lo_t < self.start_tick else self.progress_at(lo)
        units = max(0, self.progress_at(hi) - before)
        return units / 50 if self.stage == "DiT" else float(units)

    def checkpoints(self) -> list[tuple[int, int]]:
        return list(zip(self._t, self._p))
