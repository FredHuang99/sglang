"""Backend interface used by LiveEngine.

The engine calls these from its event loop thread; implementations post results with engine.post(tick, kind,
payload, seq), where kind is "completion", "boundary" or "ready" and seq is the sequence number the engine passed.

dispatch(lane, run, payload, seq)            start executing run (a LiveExecution) on the worker behind lane.
                                             Record progress with run.record(tick, units) as it is observed.
                                             Post "completion" with payload (plus "progress") when it finishes.
request_pause(lane, run, payload, seq, hint) stop run at its next token (PE) or denoising-step (DiT) boundary and
                                             post "boundary" with payload plus "progress"; if it finishes first,
                                             post only its completion. hint = the profile-predicted boundary tick.
retire(physicals)                            these placements are drained and retired: free their GPUs.
launch(physical, payload, seq, planned)      start a worker for physical.raw on its GPUs; post "ready" when it serves.
                                             planned = the profile startup delay in ticks (records only).
"""
from __future__ import annotations


class Backend:
    name = "base"

    def __init__(self, clock):
        self.clock = clock
        self.engine = None

    def bind(self, engine) -> None:
        self.engine = engine

    async def start(self, physicals) -> None:
        """Bring up the initial deployment before time zero (not timed)."""

    def mark_run_start(self) -> None:
        """Time zero of the run: arrivals and the monitor are relative to this."""
        reset = getattr(self.clock, "reset", None)
        if reset is not None:
            reset()

    def dispatch(self, lane, run, payload: dict, seq: int) -> None:
        raise NotImplementedError

    def request_pause(self, lane, run, payload: dict, seq: int, hint_tick: int) -> None:
        raise NotImplementedError

    def retire(self, physicals) -> None:
        raise NotImplementedError

    def launch(self, physical, payload: dict, seq: int, planned_delay_ticks: int) -> None:
        raise NotImplementedError

    def busy(self) -> bool:
        return False

    def on_queue_enter(self, lane, request_id) -> None:
        """A request was queued on lane (prefetch hook)."""

    def check(self) -> None:
        """Raise if something the backend runs in the background has failed."""

    async def stop_all(self) -> None:
        """Stop everything still running at the end of a run."""

    def manifest(self) -> dict:
        return {"backend": self.name}
