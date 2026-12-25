"""Clocks for the live engine.

All engine times are integer nanoseconds since the start of the run ("ticks"), as in pave_sim.

RealClock      : monotonic wall clock; used on GPUs.
VirtualClock   : runs on a VirtualTimeLoop, an asyncio loop whose time jumps to the next timer whenever nothing is
                 ready to run. Worker emulators sleep on it exactly as real workers wait on GPUs, so the whole async
                 code path of a real run executes in seconds, with exact nanosecond timing (used by the parity test).
"""
from __future__ import annotations

import asyncio
import selectors
import time


class Clock:
    virtual = False

    def now_tick(self) -> int:
        raise NotImplementedError

    def call_at_tick(self, tick: int, callback, *args):
        raise NotImplementedError

    async def sleep_until(self, tick: int) -> None:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        handle = self.call_at_tick(tick, lambda: fut.done() or fut.set_result(None))
        try:
            await fut
        finally:
            handle.cancel()

    async def settle(self) -> None:
        """Let every callback that is due at the current time run (all same-time worker events get posted)."""
        await asyncio.sleep(0)


class RealClock(Clock):
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        """Time zero of the run (called when the initial deployment is serving)."""
        self.t0_ns = time.monotonic_ns()
        self.t0_wall = time.time()

    def now_tick(self) -> int:
        return time.monotonic_ns() - self.t0_ns

    def call_at_tick(self, tick: int, callback, *args):
        loop = asyncio.get_running_loop()
        return loop.call_later(max(0, tick - self.now_tick()) / 1e9, callback, *args)


class ScaledClock(RealClock):
    """Wall clock running `speed` times faster (dry runs of a full experiment with the profile backend)."""

    def __init__(self, speed: float):
        super().__init__()
        self.speed = float(speed)

    def now_tick(self) -> int:
        return int((time.monotonic_ns() - self.t0_ns) * self.speed)

    def call_at_tick(self, tick: int, callback, *args):
        loop = asyncio.get_running_loop()
        return loop.call_later(max(0, tick - self.now_tick()) / 1e9 / self.speed, callback, *args)


class _VirtualSelector(selectors.DefaultSelector):
    """Never blocks: when the loop would sleep until its next timer, virtual time jumps to that timer."""

    loop: "VirtualTimeLoop" = None

    def select(self, timeout=None):
        events = super().select(0)
        if events:
            return events
        if timeout is None:
            raise RuntimeError("virtual clock deadlock: no timer and nothing ready")
        if timeout > 0:
            loop = self.loop
            pending = [h for h in loop._scheduled if not h._cancelled]
            if pending:
                when = min(h._when for h in pending)
                loop._vt_ns = max(loop._vt_ns, round(when * 1e9))
        return []


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self):
        selector = _VirtualSelector()
        super().__init__(selector)
        selector.loop = self
        self._vt_ns = 0

    def time(self) -> float:
        return self._vt_ns / 1e9


class VirtualClock(Clock):
    virtual = True

    def __init__(self, loop: VirtualTimeLoop):
        self.loop = loop

    def now_tick(self) -> int:
        return self.loop._vt_ns

    def call_at_tick(self, tick: int, callback, *args):
        return self.loop.call_at(tick / 1e9, callback, *args)

    async def settle(self) -> None:
        loop = self.loop
        for _ in range(1_000_000):
            now = loop.time()
            due = any(not h._cancelled and h._when <= now for h in loop._scheduled)
            if not loop._ready and not due:
                return
            await asyncio.sleep(0)
        raise RuntimeError("virtual clock did not settle")


def run_virtual(coro_factory):
    """Run coro_factory(clock) on a fresh virtual-time loop; returns its result."""
    loop = VirtualTimeLoop()
    clock = VirtualClock(loop)
    try:
        return loop.run_until_complete(coro_factory(clock))
    finally:
        loop.close()
