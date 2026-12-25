"""Event journal with the simulator's schema, written off the control path.

emit() serializes the record on the caller's thread (records hold live dicts that change later) and appends the
line to a queue; a background thread compresses and writes batches. The time spent inside emit() is accumulated,
so the logging overhead on the control loop is measured, not assumed.
"""
from __future__ import annotations

import gzip
import json
import threading
import time
from collections import deque
from pathlib import Path

SCHEMA_VERSION = 1


class AsyncJournal:
    def __init__(self, path: Path, run_id: str, flush_s: float = 0.5, clock=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id, self.sequence = run_id, 0
        self.clock = clock
        self.queue: deque[str] = deque()
        self.stop = threading.Event()
        self.emit_s = 0.0
        self.lines = 0
        self.bytes = 0
        self.thread = threading.Thread(target=self._writer, args=(flush_s,), name="pave-journal", daemon=True)
        self.thread.start()

    def emit(self, event: str, **fields) -> None:
        t0 = time.perf_counter()
        record = {"schema_version": SCHEMA_VERSION, "run_id": self.run_id, "sequence": self.sequence, "event": event, **fields}
        if self.clock is not None:
            record["wall_tick"] = self.clock.now_tick()
        self.sequence += 1
        self.queue.append(json.dumps(record, ensure_ascii=False, allow_nan=False, default=_default))
        self.emit_s += time.perf_counter() - t0

    def _writer(self, flush_s: float) -> None:
        with gzip.open(self.path, "wt", encoding="utf-8", compresslevel=3) as fh:
            while True:
                stopping = self.stop.wait(flush_s)
                batch = []
                while self.queue:
                    batch.append(self.queue.popleft())
                if batch:
                    text = "\n".join(batch) + "\n"
                    fh.write(text)
                    self.lines += len(batch)
                    self.bytes += len(text)
                if stopping and not self.queue:
                    break

    def close(self) -> dict:
        self.stop.set()
        self.thread.join()
        return {"events": self.lines, "uncompressed_bytes": self.bytes, "emit_cpu_s": self.emit_s,
                "file": self.path.name}


class MemoryJournal:
    """Keeps records in memory (tests)."""

    def __init__(self):
        self.records = []

    def emit(self, event: str, **fields) -> None:
        self.records.append({"event": event, **fields})

    def close(self) -> dict:
        return {"events": len(self.records)}


class NullJournal:
    def emit(self, event: str, **fields) -> None:
        pass

    def close(self) -> dict:
        return {"events": 0}


def _default(value):
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if hasattr(value, "__dict__"):
        return {k: v for k, v in vars(value).items() if not k.startswith("_")}
    return str(value)
