"""Check 6.7: walk through one transition per dynamic policy from the event log and print it as plain text.

usage: python -m pave_sim.osdi.walkthrough --inputs <inputs> --out <md file> [--pipeline HY_W21 --hour 57 --rate 10.5]
"""
from __future__ import annotations

import argparse
import gzip
import json
import tempfile
from pathlib import Path

from .run import simulate

POLICIES = ("pave", "pave_v0", "cornserve", "dynamollm", "splitwise", "oracle")


def queues_at(events, t):
    """Waiting-request counts per stage from the monitor event closest before t (or None)."""
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pipeline", default="HY_W21")
    ap.add_argument("--hour", type=int, default=57)
    ap.add_argument("--rate", type=float, default=10.5)
    a = ap.parse_args(argv)
    tmp = Path(tempfile.mkdtemp())
    lines = [f"# 6.7 一次翻转的人工核对（{a.pipeline}，小时 {a.hour}，到达率 {a.rate} req/min，种子 0）", ""]
    for pol in POLICIES:
        cfg = {"pipeline": a.pipeline, "policy": pol, "rate": a.rate, "trace": {"kind": "vote", "hour": a.hour, "window_s": 60},
               "arrival": {"kind": "poisson", "seed": 0}}
        s = simulate(a.inputs, cfg, tmp, events=True)
        run = tmp / s["run_id"]
        flips = json.loads((run / "flips.json").read_text())
        lines.append(f"## {pol}：共 {len(flips)} 次切换")
        if not flips:
            lines += ["这一小时没有切换。", ""]
            continue
        f = flips[min(1, len(flips) - 1)]
        mon = []
        with gzip.open(run / "events.jsonl.gz", "rt") as fh:
            for line in fh:
                e = json.loads(line)
                if e["event"] == "monitor" and f["detected_s"] - 30 <= e["time_s"] <= (f["completed_s"] or f["detected_s"]) + 30:
                    mon.append(e)
        lines.append(f"- 触发：t = {f['detected_s']:.0f} s，原因 `{f.get('reason')}`，档位 {f['from_level']} → {f['to_level']}，迁移 = {f['migrate']}")
        st = f.get("controller_state") or {}
        keep = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in st.items() if k in ("L", "samples", "demand_req_min", "R", "best", "dstar_s", "recent_L", "oldest_pe_wait_s", "L_prev_period", "goal", "mean", "upper", "lower", "cap_current", "cap_opt", "opt_sig")}
        if "R" in keep:
            keep["R"] = [round(x, 2) for x in keep["R"]]
        lines.append(f"- 当时控制器看到的：{json.dumps(keep, ensure_ascii=False)}")
        for g in f["groups"]:
            t_ready = g["ready_s"]
            lines.append(f"- 组 {g['group_id']}：源 {g['source_templates']} @ GPU {g['gpu_ids']} → 目标 {g['target_templates']}；"
                         f"清空到 {g['launch_started_s']:.1f} s（等了 {g['launch_started_s'] - f['detected_s']:.1f} s），就绪 {t_ready:.1f} s（启动 {t_ready - g['launch_started_s']:.1f} s）；"
                         f"迁走排队 {sum(len(v) for v in g['migrated_waiting'].values())} 条，迁走运行中 {sum(len(v) for v in g['migrated_running'].values())} 条，原地跑完 {sum(len(v) for v in g.get('finished_in_place', {}).values())} 条")
        lines.append(f"- 完成：t = {f['completed_s']:.0f} s，总过渡 {f['completed_s'] - f['detected_s']:.1f} s")
        lines.append("")
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
