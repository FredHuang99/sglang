"""Scoring of a live run with the real-machine stop rule.

Scored requests are those arriving in the measured window [warm-up end, trace end). A scored request meets the SLO
if it finished within SLO = 5 x idle latency of its arrival. The run stops at min(all scored requests finished,
last scored arrival + SLO); a request unfinished at the stop cannot meet its SLO and counts as a miss, so the
attainment at 5x equals what an unbounded run would give.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from pave_sim.osdi.run import summarize


def _clean(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def summarize_live(result: dict, req, slo: dict, ladder, slo_multiple: float = 5.0) -> tuple[dict, list[dict]]:
    res = copy.copy(result)
    res["requests"] = [dict(r, finished_s=r["finished_s"] if r["finished_s"] is not None else math.inf) for r in result["requests"]]
    with np.errstate(invalid="ignore"):
        summary, rows = summarize(res, req.plan, slo, ladder)
    L0 = slo["L0_s"]
    scored = [r for r in rows if r["measured"]]
    unfinished = [r["id"] for r in scored if not math.isfinite(r["finish_s"])]
    hits = sum(1 for r in scored if r["latency_s"] <= slo_multiple * L0)
    summary.update(
        slo_multiple=slo_multiple, slo_s=slo_multiple * L0, scored_requests=len(scored), scored_hits=hits,
        attain_main=hits / len(scored) if scored else None, scored_unfinished_at_stop=len(unfinished),
        stop_reason=result.get("stop_reason"), stop_s=result.get("final_control_time_s"),
        goodput_req_min=hits / (summary["duration_s"] / 60.0) if summary["duration_s"] else None,
    )
    for r in rows:
        r["met_slo"] = bool(r["measured"] and r["latency_s"] <= slo_multiple * L0)
    return _clean(summary), _clean(rows)


def request_table(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        st = r.get("stages", {})
        row = {"id": r["id"], "arrival_s": r["arrival_s"], "kind": r["kind"], "pe_length": r["pe_length"],
               "scored": int(bool(r["measured"])), "finish_s": r["finish_s"], "latency_s": r["latency_s"],
               "met_slo": int(bool(r.get("met_slo")))}
        for s in ("PE", "TE", "DiT", "VAE"):
            e = st.get(s, {})
            row[f"{s}_enter_s"] = e.get("enter_s")
            row[f"{s}_start_s"] = e.get("start_s")
            row[f"{s}_end_s"] = e.get("end_s")
            row[f"{s}_attempts"] = e.get("attempts")
        out.append(row)
    return out


def percentile(values, q):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.percentile(v, q)) if v else None
