"""Extra R003 checks. Run after writing the analytical tables."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r003 import inputs, compute


def verify(root,out):
    b,_,_=inputs(root)
    a=pd.read_csv(out/"panel.csv",parse_dates=["date","base"])
    for cutoff in ["2015-08-17","2024-01-02","2026-01-09","2026-06-12"]:
        shorter=b[b.date<=cutoff].copy()
        shorter["next_spot"]=np.nan
        shorter["signal"]=pd.NaT
        shorter["event_time"]=np.nan
        c=compute(shorter)
        now=a[a.date<=cutoff]
        for v in ("E","G"):
            np.testing.assert_allclose(c[v],now[v],atol=1e-12,rtol=0)
        print("As of",cutoff,len(c),"rows E/G unchanged without later observations/labels")
    print("Missing rows by mean strike distance")
    print(pd.crosstab(a[~a.valid].m,pd.cut(a[~a.valid].otm,[-np.inf,0,3,6,np.inf])))
    print("Median absolute model-to-book liability gap, bp")
    print(a[a.common&a.common_valid].groupby("m").price_gap_bp.apply(lambda x:x.abs().median()))
    low=(a.pivot(index=["base","date"],columns="m",values="E").dropna()<.5).groupby("base").mean()
    gap=100*(low[8]-low[5])
    print("Largest negative contribution",gap.idxmin().date(),gap.min(),
          "pp. Remaining 133-month mean",gap.drop(gap.idxmin()).mean())
    comp=pd.read_csv(out/"comparisons.csv")
    for block in (3,6,12):
        rng=np.random.default_rng(6003)
        n=len(gap)
        reps=[]
        vals=gap.tolist()
        for _ in range(5000):
            starts=rng.integers(n,size=(n+block-1)//block)
            y=[vals[(i+j)%n] for i in starts for j in range(block)][:n]
            reps.append(sum(y)/n)
        assert np.isfinite(reps).all()
        q=np.quantile(reps,[.025,.975])
        check=comp.query('sample=="main" and block==@block and u==8 and v==5').iloc[0]
        np.testing.assert_allclose(q,[check.lo,check.hi],atol=1e-10,rtol=0)
        print("Block",block,"all 5000 finite, interval",q)
    print("PASS")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    verify(args.root,args.out)
