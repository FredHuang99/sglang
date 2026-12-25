"""Step 2b follow-up: consecutive 3-hour windows under the user's rule (12-02): low / Helix / peak each the best fixed setup in one hour;
3-hour goodput approximated from the mean of per-hour attainment at each grid rate (no backlog carried between hours, each hour starts cold).
usage: python -m pave_sim.osdi.step2b_triples <summary/step2b dir> <out dir>"""
import pandas as pd, numpy as np, sys, json, os
from .aggregate import goodput_max_passing as goodput
SUM, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True); os.chdir(SUM)
FIX=['static_low','helix','static_peak']; POL=FIX+['pave']
r=pd.read_csv('runs.csv'); g=pd.read_csv('goodput.csv'); g['hour']=g.trace.str.extract(r'vote:h(\d+)').astype(int)
mean_info=pd.read_csv('goodput_by_hour_mean_m3_t0.9.csv')[['hour','start_utc','long_min_share','label_changes']].set_index('hour')
def analyse(m,t,span=3):
    col=f'attain_m{m:g}'
    A={}  # (pipeline,policy) -> array hours x rates
    rates={}
    for (p,pol),x in r.groupby(['pipeline','policy']):
        pv=x.pivot_table(index='hour',columns='rate_req_min',values=col).reindex(range(168))
        A[(p,pol)]=pv.to_numpy(); rates[p]=pv.columns.to_numpy()
    gp=g[(g.slo_multiple==m)&np.isclose(g.target,t)].pivot_table(index=['hour','pipeline'],columns='policy',values='goodput_interp_mean')
    ratio=pd.DataFrame({f:(gp[f]/gp['pave']) for f in FIX}).groupby('hour').mean()
    dom=ratio.idxmax(axis=1); best=ratio.max(axis=1)
    rows=[]
    for h in range(168-span+1):
        hs=list(range(h,h+span))
        rec={'start':h,'hours':hs,'start_utc':mean_info.loc[h,'start_utc'],'dominant':[dom[k] for k in hs],
             'best_fixed_ratio':[round(best[k],3) for k in hs],'long_share':[round(mean_info.loc[k,'long_min_share'],2) for k in hs]}
        rec['all_three']=set(rec['dominant'])==set(FIX)
        gains={f:[] for f in FIX}; bestgain=[]
        for p in rates:
            G={pol:goodput(rates[p],A[(p,pol)][hs].mean(axis=0),t)[0] for pol in POL}
            for f in FIX: gains[f].append(G['pave']/G[f]-1 if G[f]>0 else np.inf)
            bestgain.append(G['pave']/max(G[f] for f in FIX)-1)
            rec[f'G3|{p}']={k:round(v,2) for k,v in G.items()}
        for f in FIX: rec[f'gain_vs_{f}']=float(np.mean(np.minimum(gains[f],5)))
        rec['gain_vs_best_fixed']=float(np.mean(bestgain)); rec['gain_vs_best_fixed_per_pipeline']=[round(x,3) for x in bestgain]
        rows.append(rec)
    return pd.DataFrame(rows), ratio, dom
if __name__ == '__main__':
    out={}
    for m,t in [(3,0.9),(2,0.9),(3,0.99),(2,0.99),(5,0.9)]:
        d,ratio,dom=analyse(m,t)
        d.to_json(os.path.join(OUT, f'triples_m{m}_t{t}.json'),orient='records',indent=0)
        print(f'== m={m} t={t}: best-fixed gain over 166 consecutive triples: median {d.gain_vs_best_fixed.median():.3f} max {d.gain_vs_best_fixed.max():.3f}; all-three-dominant triples {d.all_three.sum()}')
        for _,x in d[d.all_three].iterrows():
            print('  ALL3',x.start_utc,x.hours,x.dominant,x.long_share,'ratio',x.best_fixed_ratio,'gain vs best fixed %.3f'%x.gain_vs_best_fixed, x.gain_vs_best_fixed_per_pipeline, 'vs low/helix/peak %.2f %.2f %.2f'%(x.gain_vs_static_low,x.gain_vs_helix,x.gain_vs_static_peak))
        for _,x in d.sort_values('gain_vs_best_fixed',ascending=False).head(5).iterrows():
            print('  TOP',x.start_utc,x.hours,x.dominant,x.long_share,'gain vs best fixed %.3f'%x.gain_vs_best_fixed, x.gain_vs_best_fixed_per_pipeline,'vs low/helix/peak %.2f %.2f %.2f'%(x.gain_vs_static_low,x.gain_vs_helix,x.gain_vs_static_peak))
