"""Azure LMM trace -> PE-length workloads (vote trace, natural trace) with Poisson arrivals.

Time is kept in integer nanosecond ticks like the rest of pave_sim. All randomness comes from
numpy Generators seeded explicitly, so the same (rate, seed) gives the same arrivals in every run.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..state import Request
from ..timing import TICKS_PER_SECOND, seconds, ticks

TRACE_T0 = datetime(2024, 10, 15, 12, 0, 0, tzinfo=timezone.utc)
AZURE_SHA256 = "eeaba4bae383eeb3724a4fc804ab49f160e918b6dbe356250111bc3ab50d4a95"
TOP10_APPS = ("1_1139", "0_283", "1_386", "1_895", "529_35932", "1_1154", "1_644", "1_2686", "1_1107", "484_34827")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AzureTrace:
    """The 1M-row Azure LMM multimodal trace as numpy arrays (ms offsets from 2024-10-15 12:00 UTC)."""

    def __init__(self, path: str | Path, cache: str | Path | None = None, expected_sha256: str | None = AZURE_SHA256):
        path = Path(path).expanduser()
        cache = Path(cache) if cache else None
        if cache and cache.exists():
            data = np.load(cache)
            self.sha256 = str(data["sha256"])
            self.t_ms, self.images, self.context, self.generated = data["t_ms"], data["images"], data["context"], data["generated"]
        else:
            self.sha256 = file_sha256(path)
            import pandas as pd
            df = pd.read_csv(path)
            df.columns = [c.strip() for c in df.columns]
            ts = pd.to_datetime(df["TIMESTAMP"], utc=True, format="ISO8601")
            self.t_ms = ((ts - pd.Timestamp(TRACE_T0)).dt.total_seconds() * 1000).round().astype(np.int64).to_numpy()
            self.images = df["NumImages"].astype(np.int64).to_numpy()
            self.context = df["ContextTokens"].astype(np.int64).to_numpy()
            self.generated = df["GeneratedTokens"].astype(np.int64).to_numpy()
            order = np.argsort(self.t_ms, kind="stable")
            if not np.all(order == np.arange(len(order))):
                self.t_ms, self.images, self.context, self.generated = (a[order] for a in (self.t_ms, self.images, self.context, self.generated))
            if cache:
                import os
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp.npz")
                np.savez(tmp, sha256=self.sha256, t_ms=self.t_ms, images=self.images, context=self.context, generated=self.generated)
                os.replace(tmp, cache)   # atomic: concurrent workers never read a half-written cache
        if expected_sha256 and self.sha256 != expected_sha256:
            raise ValueError(f"Azure trace sha256 mismatch: {self.sha256}")
        self.median = self.global_median()
        self.app = self.images * 1_000_000 + self.context

    def global_median(self) -> float:
        g = np.sort(self.generated)
        n = len(g)
        return (g[(n - 1) // 2] + g[n // 2]) / 2

    def hour_start_ms(self, hour: int) -> int:
        return hour * 3_600_000

    @staticmethod
    def hour_label(hour: int) -> str:
        from datetime import timedelta
        return (TRACE_T0 + timedelta(hours=hour)).strftime("%m-%d %H:00")

    def window(self, start_ms: int, end_ms: int) -> slice:
        lo = int(np.searchsorted(self.t_ms, start_ms, "left"))
        hi = int(np.searchsorted(self.t_ms, end_ms, "left"))
        return slice(lo, hi)


# ---------------------------------------------------------------- vote trace (the user's original construction)

def vote_windows(az: AzureTrace, hour: int | None, window_s: float, duration_s: float = 3600.0, initial_tie: str = "Short",
                 start_ms: int | None = None) -> list[dict]:
    """Majority vote per window exactly as the archived build_trace: G >= global median is long;
    long > short -> Long, short > long -> Short, equal (including empty) -> Tie = previous label; first Tie -> initial_tie.
    The trace segment starts at `start_ms` (ms after 2024-10-15 12:00 UTC) if given, else at the start of `hour`."""
    start = az.hour_start_ms(hour) if start_ms is None else int(start_ms)
    w_ticks = ticks(window_s, positive=True)
    n = int(round(duration_s / window_s))
    if not math.isclose(n * window_s, duration_s):
        raise ValueError("window_s must divide duration_s")
    sl = az.window(start, start + int(duration_s * 1000))
    off_ticks = (az.t_ms[sl] - start).astype(np.int64) * 1_000_000
    idx = off_ticks // w_ticks
    is_long = az.generated[sl] >= az.median
    long_c = np.bincount(idx[is_long], minlength=n)[:n]
    short_c = np.bincount(idx[~is_long], minlength=n)[:n]
    rows, previous = [], initial_tie
    for i in range(n):
        source = "Long" if long_c[i] > short_c[i] else "Short" if short_c[i] > long_c[i] else "Tie"
        resolved = previous if source == "Tie" else source
        rows.append({"start_tick": i * w_ticks, "end_tick": (i + 1) * w_ticks, "short": int(short_c[i]), "long": int(long_c[i]),
                     "source": source, "resolved": resolved})
        previous = resolved
    return rows


def vote_stats(rows: list[dict]) -> dict:
    labels = [r["resolved"] for r in rows]
    runs, cur = [], 1
    for a, b in zip(labels, labels[1:]):
        if a == b:
            cur += 1
        else:
            runs.append(cur); cur = 1
    runs.append(cur)
    return {"windows": len(rows), "long_windows": labels.count("Long"),
            "changes": sum(a != b for a, b in zip(labels, labels[1:])), "long_share": labels.count("Long") / len(labels),
            "max_run_windows": max(runs)}


# ---------------------------------------------------------------- natural trace (top applications, mapped lengths)

def load_pe_lengths(kind: str, root: Path) -> np.ndarray:
    root = Path(root)
    if kind == "hunyuan7b":
        vals = []
        for name in ("en_output_token_lengths_7b_0_999.txt", "en_output_token_lengths_7b_1000_2999.txt"):
            vals += [int(float(x)) for x in (root / name).read_text().split()]
        return np.array(vals, dtype=np.int64)
    if kind == "qwen14b":
        import csv
        with open(root / "lengths.csv", encoding="utf-8-sig", newline="") as f:
            return np.array([int(float(r["response_tokens"])) for r in csv.DictReader(f)], dtype=np.int64)
    raise ValueError(kind)


def map_lengths(az: AzureTrace, pe: np.ndarray, mapping: str, cap: int) -> np.ndarray:
    """Map every Azure GeneratedTokens value to a PE output length.
    quantile: Azure mid-rank quantile -> same quantile of the measured PE lengths (marginal = measured PE distribution).
    proportional: G * (PE median / Azure median), rounded, clipped to the measured [min, max] and to `cap`."""
    g = az.generated
    if mapping == "quantile":
        gs = np.sort(g)
        u = (np.searchsorted(gs, g, "left") + np.searchsorted(gs, g, "right")) / 2 / len(g)
        ps = np.sort(pe)
        out = ps[np.minimum(len(ps) - 1, (u * len(ps)).astype(np.int64))]
    elif mapping == "proportional":
        scale = float(np.median(pe)) / float(az.median)
        out = np.clip(np.rint(g * scale), pe.min(), min(pe.max(), cap)).astype(np.int64)
    else:
        raise ValueError(mapping)
    return np.minimum(out, cap).astype(np.int64)


def app_keys(names) -> np.ndarray:
    return np.array([int(n.split("_")[0]) * 1_000_000 + int(n.split("_")[1]) for n in names], dtype=np.int64)


def top_apps(az: AzureTrace, k: int = 10) -> list[tuple[str, int]]:
    keys, counts = np.unique(az.app, return_counts=True)
    order = np.argsort(-counts, kind="stable")[:k]
    return [(f"{keys[i] // 1_000_000}_{keys[i] % 1_000_000}", int(counts[i])) for i in order]


@dataclass
class NaturalSeries:
    """Step function: the mapped length of the latest kept Azure request at or before each time."""
    times_tick: np.ndarray   # offsets from the hour start (may be negative for the request preceding the hour)
    lengths: np.ndarray

    def at(self, tick: int) -> int:
        i = int(np.searchsorted(self.times_tick, tick, "right")) - 1
        if i < 0:
            raise ValueError("No kept request at or before this time")
        return int(self.lengths[i])


def natural_series(az: AzureTrace, hour: int | None, mapped: np.ndarray, apps=TOP10_APPS, duration_s: float = 3600.0,
                   start_ms: int | None = None) -> tuple[NaturalSeries, dict]:
    """apps=None keeps every Azure request (used by the equal-percentile trace)."""
    keep = np.isin(az.app, app_keys(apps)) if apps is not None else np.ones(len(az.app), dtype=bool)
    start = az.hour_start_ms(hour) if start_ms is None else int(start_ms)
    end = start + int(duration_s * 1000)
    idx = np.flatnonzero(keep & (az.t_ms < end))
    before = idx[az.t_ms[idx] < start]
    inside = idx[az.t_ms[idx] >= start]
    use = np.concatenate([before[-1:], inside]) if len(before) else inside
    if len(use) == 0:
        raise ValueError("No kept application requests for this hour")
    t = (az.t_ms[use] - start).astype(np.int64) * 1_000_000
    stats = {"kept_requests_in_segment": int(len(inside)),
             "per_10min": [int(((az.t_ms[inside] >= start + i * 600_000) & (az.t_ms[inside] < start + (i + 1) * 600_000)).sum()) for i in range(int(duration_s // 600))]}
    return NaturalSeries(t, mapped[use]), stats


# ---------------------------------------------------------------- arrivals and request lists

def poisson_ticks(rate_per_min: float, seed: int, duration_s: float = 3600.0) -> list[int]:
    """Unit-rate Poisson process scaled by 60/rate: for a fixed seed, higher rates are a time-compressed copy,
    which keeps goodput curves smooth (common random numbers across rates and policies)."""
    if rate_per_min <= 0:
        raise ValueError("rate must be positive")
    rng = np.random.Generator(np.random.PCG64(seed))
    expected = rate_per_min * duration_s / 60
    out, total, scale = [], 0.0, 60.0 / rate_per_min
    end = ticks(duration_s, positive=True)
    while True:
        gaps = rng.exponential(1.0, size=max(64, int(expected * 1.5) + 64))
        for g in gaps:
            total += g
            t = int(round(total * scale * TICKS_PER_SECOND))
            if t >= end:
                return out
            out.append(t)


def equal_ticks(rate_per_min: float, duration_s: float = 3600.0) -> list[int]:
    from ..evaluation.traces import arrivals
    return arrivals(rate_per_min, duration_s)


@dataclass
class RequestList:
    """Explicit request rows (id, arrival_tick, input_tokens, output_tokens, kind). Simulator-compatible."""
    rows: tuple[tuple[int, int, int, int, str], ...]
    rate: float
    duration_s: float
    meta: dict

    def requests(self, settings, rate) -> list[Request]:
        if not math.isclose(float(rate), self.rate):
            raise ValueError("Request list reused for a different rate")
        return [Request(i, seconds(t), inp, out, kind) for i, t, inp, out, kind in self.rows]

    def records(self) -> list[dict]:
        return [{"id": i, "arrival_tick": t, "input_tokens": inp, "output_tokens": out, "kind": kind} for i, t, inp, out, kind in self.rows]


def vote_requests(rows: list[dict], arrivals: list[int], input_tokens: int, short_len: int, long_len: int,
                  rate: float, duration_s: float, meta: dict) -> RequestList:
    w = rows[0]["end_tick"] - rows[0]["start_tick"]
    out = []
    for i, t in enumerate(arrivals):
        label = rows[t // w]["resolved"]
        out.append((i, t, input_tokens, long_len if label == "Long" else short_len, label))
    return RequestList(tuple(out), float(rate), float(duration_s), meta)


def natural_requests(series: NaturalSeries, arrivals: list[int], input_tokens: int, threshold: int,
                     rate: float, duration_s: float, meta: dict) -> RequestList:
    out = []
    for i, t in enumerate(arrivals):
        L = max(1, series.at(t))
        out.append((i, t, input_tokens, L, "Long" if L >= threshold else "Short"))
    return RequestList(tuple(out), float(rate), float(duration_s), meta)


# ---------------------------------------------------------------- plan v4 traces (Fable r2): mixed, square wave

def mixed_requests(az: AzureTrace, start_ms: int, arrivals: list[int], input_tokens: int, short_len: int, long_len: int,
                   rate: float, duration_s: float, seed: int, window_s: float = 60.0, meta: dict | None = None) -> RequestList:
    """Two levels, no vote: in every window_s window, round(n * p) of the n arrivals are long, p = the real share of
    Azure requests with G >= global median in the same window. Which arrivals are long is a seeded shuffle."""
    w = ticks(window_s, positive=True)
    nwin = int(round(duration_s / window_s))
    sl = az.window(start_ms, start_ms + int(duration_s * 1000))
    off = (az.t_ms[sl] - start_ms).astype(np.int64) * 1_000_000 // w
    is_long = az.generated[sl] >= az.median
    tot = np.bincount(off, minlength=nwin)[:nwin]
    lng = np.bincount(off[is_long], minlength=nwin)[:nwin]
    share = np.divide(lng, tot, out=np.zeros(nwin), where=tot > 0)
    rng = np.random.Generator(np.random.PCG64([int(seed), 0x6D69786564]))   # independent of the arrival stream
    by_win: dict[int, list[int]] = {}
    for i, t in enumerate(arrivals):
        by_win.setdefault(int(t // w), []).append(i)
    label = ["Short"] * len(arrivals)
    rows = []
    for k in range(nwin):
        ids = by_win.get(k, [])
        n_long = int(math.floor(len(ids) * share[k] + 0.5))
        if ids and n_long:
            pick = rng.permutation(len(ids))[:n_long]
            for j in pick:
                label[ids[j]] = "Long"
        rows.append({"window": k, "azure_requests": int(tot[k]), "azure_long_share": float(share[k]), "arrivals": len(ids), "long_assigned": n_long})
    out = tuple((i, t, input_tokens, long_len if label[i] == "Long" else short_len, label[i]) for i, t in enumerate(arrivals))
    return RequestList(out, float(rate), float(duration_s), {**(meta or {}), "mixed_windows": rows})


def square_labels(duration_s: float, period_s: float, long_share: float, window_s: float = 10.0) -> list[dict]:
    """Square wave: every period starts with a long part of long_share * period, then typical. Rows like vote_windows."""
    w = ticks(window_s, positive=True)
    n = int(round(duration_s / window_s))
    rows = []
    for i in range(n):
        t = i * window_s
        phase = (t % period_s) / period_s
        lab = "Long" if phase < long_share - 1e-12 else "Short"
        rows.append({"start_tick": i * w, "end_tick": (i + 1) * w, "short": 0, "long": 0, "source": lab, "resolved": lab})
    return rows

