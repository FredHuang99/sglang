"""Step 2c analysis: (A) routing split per hour, (B) 3-hour continuous runs vs stitched per-hour estimate.
usage: python -m pave_sim.osdi.step2c_analysis <summary/step2b dir> <summary/step2c dir> <out dir>
Inputs: goodput.csv and runs.csv of step 2b (own routing, 1-hour runs, seed 0) and step 2c (routing variants; 3-hour runs, seeds 0-2)."""
import json, os, sys
import numpy as np, pandas as pd
from .aggregate import goodput_max_passing as goodput

B2, C2, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
FIX = ["static_low", "helix", "static_peak"]
SETTINGS = [(3, 0.9), (3, 0.99), (2, 0.99), (2, 0.9)]

gb = pd.read_csv(os.path.join(B2, "goodput.csv")); gc = pd.read_csv(os.path.join(C2, "goodput.csv"))
for g in (gb, gc):
    g["hour"] = g.trace.str.extract(r"vote:h(\d+)").astype(int)
    g["H"] = g.trace.str.extract(r":H(\d+)").fillna(1).astype(int)
    g["variant"] = g["variant"].fillna("")
    g["key"] = g.policy + np.where(g.variant == "", "", "|" + g.variant)


def table(m, t):
    x = pd.concat([gb, gc[gc.H == 1]])
    x = x[np.isclose(x.slo_multiple, m) & np.isclose(x.target, t)]
    return x.pivot_table(index=["hour", "pipeline"], columns="key", values="goodput_interp_mean")


def q(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return f"median {np.median(v):+.1%} [p10 {np.percentile(v,10):+.1%}, p90 {np.percentile(v,90):+.1%}]"


lines, rows = [], []
for m, t in SETTINGS:
    P = table(m, t)
    lines.append(f"== m={m} target={t:.0%}: per hour-pipeline ratios minus 1 (672 cells)")
    def r(a, b):
        v = (P[a] / P[b] - 1).replace([np.inf, -np.inf], np.nan)
        return v
    rec = {"m": m, "target": t}
    # ablation = PAVE minus its own routing (PAVE with shortest-queue); baselines keep their own routing
    rt = r("pave", "pave|jsq_routing")
    lines.append(f"  routing contribution inside PAVE (full PAVE / PAVE with shortest-queue): {q(rt)}")
    rec["pave_routing_contribution"] = float(np.nanmedian(rt))
    for f in FIX:
        full, nort = r("pave", f), r("pave|jsq_routing", f)
        lines.append(f"  vs {f:11s} (own routing): full PAVE {q(full)} | PAVE without its routing {q(nort)}")
        rec[f"full_vs_{f}"] = float(np.nanmedian(full)); rec[f"norouting_vs_{f}"] = float(np.nanmedian(nort))
    best_own = P[FIX].max(axis=1)
    lines.append(f"  vs strongest of the three in that hour: full PAVE {q(P['pave']/best_own-1)} | PAVE without its routing {q(P['pave|jsq_routing']/best_own-1)}")
    lines.append(f"  (reference only, not an ablation) fixed setups given PAVE routing: low {q(r('static_low|ec_routing','static_low'))}, Helix {q(r('helix|ec_routing','helix'))}, peak {q(r('static_peak|ec_routing','static_peak'))}")
    rows.append(rec)
    P.reset_index().to_csv(os.path.join(OUT, f"goodput_by_hour_routing_m{m}_t{t}.csv"), index=False)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "routing_split_summary.csv"), index=False)

# (B) 3-hour continuous vs stitched estimate
rb = pd.read_csv(os.path.join(B2, "runs.csv")); rc = pd.read_csv(os.path.join(C2, "runs.csv"))
r3 = rc[rc.trace_hours == 3]
lines.append("== 3-hour continuous runs (seeds 0-2) vs stitched estimate from 1-hour runs (seed 0)")
out3 = []
for (start, p), grp in r3.groupby(["hour", "pipeline"]):
    for m, t in SETTINGS[:3]:
        col = f"attain_m{m:g}" if f"attain_m{m:g}" in rc.columns else f"attain_m{m}"
        G = {}
        for pol in FIX + ["pave"]:
            g3 = grp[grp.policy == pol]
            seeds = [goodput(s.rate_req_min.to_numpy(), s[col].to_numpy(), t)[0] for _, s in g3.groupby("seed")]
            hrs = rb[(rb.pipeline == p) & (rb.policy == pol) & (rb.hour.isin([start, start + 1, start + 2]))]
            st = hrs.groupby("rate_req_min")[col].mean()
            G[pol] = (float(np.mean(seeds)), float(np.std(seeds)), goodput(st.index.to_numpy(), st.to_numpy(), t)[0])
        best = max(FIX, key=lambda f: G[f][0]); best_st = max(FIX, key=lambda f: G[f][2])
        out3.append({"start_hour": start, "pipeline": p, "m": m, "target": t,
                     **{f"{k}_3h": v[0] for k, v in G.items()}, **{f"{k}_3h_sd": v[1] for k, v in G.items()}, **{f"{k}_stitched": v[2] for k, v in G.items()},
                     "pave_vs_best_3h": G["pave"][0] / G[best][0] - 1, "best_3h": best, "pave_vs_best_stitched": G["pave"][2] / G[best_st][2] - 1, "best_stitched": best_st})
T3 = pd.DataFrame(out3); T3.to_csv(os.path.join(OUT, "three_hour_validation.csv"), index=False)
for (m, t), g in T3.groupby(["m", "target"]):
    err = np.concatenate([(g[f"{k}_3h"] / g[f"{k}_stitched"] - 1).to_numpy() for k in FIX + ["pave"]])
    lines.append(f"  m={m} target={t:.0%}: continuous / stitched goodput - 1: {q(err)}; PAVE vs strongest fixed: continuous {q(g.pave_vs_best_3h)} vs stitched {q(g.pave_vs_best_stitched)}")
    for _, x in g.iterrows():
        lines.append(f"     h{x.start_hour} {x.pipeline}: PAVE {x.pave_3h:.2f}±{x.pave_3h_sd:.2f} vs {x.best_3h} {x[x.best_3h + '_3h']:.2f} -> {x.pave_vs_best_3h:+.1%} (stitched {x.pave_vs_best_stitched:+.1%}, best {x.best_stitched})")
open(os.path.join(OUT, "step2c_summary.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
