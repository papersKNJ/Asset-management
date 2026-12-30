"""Post-hoc assessment of the prespecified past-median splits. No rule selection."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r002 import save
from .r007 import F,inputs,ledger
from .r007_eval import N,SEED


def gate(g,feat="gamma",q=.5,warm=8):
    ok=(g.paired & g.can_score & g.y.ne(0)).to_numpy()
    cut=np.full(len(g),np.nan)
    a=g[feat].to_numpy()
    for i in np.flatnonzero(g.can_score):
        h=a[:i][ok[:i]]
        if len(h)>=warm:
            cut[i]=np.quantile(h,q)
    return cut


def evaluate(g,cut,low=True,feat="gamma"):
    m=np.isfinite(cut)
    x=g[feat].to_numpy()
    r=m & ((x<=cut) if low else (x>cut))
    y=g.y.to_numpy()
    evalmask=m & g.paired.to_numpy() & (y!=0)
    return r*y,dict(n=len(g),test_n=evalmask.sum(),orders=r.sum(),roll_n=(evalmask&r).sum(),
                    wins=((y>0)&r&evalmask).sum(),vs_buy_bp=(r*y).mean(),vs_roll_bp=((r*1.-1)*y).mean())


def main(out):
    tab=inputs(out)
    frames=pd.read_csv(out/"cycles.csv")
    split=[]
    changes=[]
    all_rows=[]
    for stage in ["E","L"]:
        g=frames[frames.stage==stage].reset_index(drop=True)
        for feat in F:
            cut=gate(g,feat)
            np.testing.assert_allclose(cut,g["med_"+feat],rtol=0,atol=1e-10,equal_nan=True)
            for direction in ["low","high"]:
                # Use identical action evaluation across all four signed inputs.
                pnl,res=evaluate(g,cut,direction=="low",feat)
                split.append(dict(stage=stage,feature=feat,side=direction,**res))
                all_rows.append(pnl)
        def run(t,kind,key,q=.5,warm=8):
            v,r=evaluate(t,gate(t,q=q,warm=warm))
            changes.append(dict(stage=stage,kind=kind,key=key,**r))
            return v
        main_pnl=run(g,"base","main")
        for q in [.4,.6]:
            run(g,"quantile",str(q),q=q)
        for bp in [0,2,5]:
            run(ledger(tab,stage,bp),"fee_bp",str(bp))
        for n in [6,10,12]:
            run(g,"warm",str(n),warm=n)
        for yr in sorted(g.expiry.str[:4].unique()):
            run(g[g.expiry.str[:4]!=yr],"exclude_year",yr)
        for date in g.loc[g.ready,"expiry"]:
            run(g[g.expiry!=date],"exclude_expiry",date)
        m=g.expiry.isin(["2022-08-11","2025-10-02"])
        changes.append(dict(stage=stage,kind="contribution",key="top2_zero",n=len(g),
                            vs_buy_bp=np.where(m,0.,main_pnl).mean()))
        # At least one historical observation for the descriptive warm-up check.
        run(g[g.phase=="training"],"training","past_n_ge_1",warm=1)
    # Corresponding E and L cycles resampled together. Simultaneous centered bands across 16 contrasts.
    p=np.array(all_rows)
    mu=p.mean(axis=1)
    n=p.shape[1]
    rows=[]
    for block in [3,6,12]:
        starts=np.random.default_rng(SEED).integers(n,size=(N,(n+block-1)//block))
        ix=((starts[:,:,None]+np.arange(block))%n).reshape(N,-1)[:,:n]
        tmp=np.stack([v[ix].mean(axis=1) for v in p])
        sd=tmp.std(axis=1,ddof=1)
        assert (sd>0).all()
        critical=np.quantile(np.max(abs((tmp-mu[:,None])/sd[:,None]),axis=0),.95)
        for i,item in enumerate(split):
            lo,hi=np.quantile(tmp[i],[.025,.975])
            rows.append(dict(**item,block=block,lo=lo,hi=hi,critical=critical,
                             joint_lo=mu[i]-critical*sd[i],joint_hi=mu[i]+critical*sd[i]))
    save(pd.DataFrame(rows),out,"median_rules")
    save(pd.DataFrame(changes),out,"gamma_sensitivity")
    print(pd.DataFrame(rows).query("block==6")[["stage","feature","side","roll_n","wins","vs_buy_bp",
                                                   "lo","hi","joint_lo","joint_hi"]].round(3).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
