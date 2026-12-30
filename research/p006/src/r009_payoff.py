"""Ex post only. Settlement break-even points in units of signal IV*sqrt(T)."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save


def interval(v):
    # Positive cash means less outlay than buyback. Keep the observed order fixed.
    def gap(s):
        old=(max(s-v.k1,0)+max(s-v.k2,0))/2
        new=(max(s-v.new1,0)+max(s-v.new2,0))/2
        return v.cash_bp+1e4*(v.keep_t*old-new)/v.s0
    assert 0<v.keep_t<1 and 0<v.k1<v.k2<v.new1<v.new2
    assert abs(gap(v.st)-v.y)<1e-8
    x=np.array([0.,v.k1,v.k2,v.new1,v.new2])
    vals=np.array([gap(s) for s in x])
    if max(vals)<=0:
        return np.nan,np.nan,max(vals)
    lo=0. if vals[0]>0 else np.nan
    hi=np.nan
    for s,t,a,b in zip(x[:-1],x[1:],vals[:-1],vals[1:]):
        if a<=0<b:
            lo=s-a*(t-s)/(b-a)
        if a>0>=b:
            hi=s-a*(t-s)/(b-a)
    if vals[-1]>0:
        hi=x[-1]+vals[-1]*v.s0/1e4/(1-v.keep_t)
    assert lo<hi and (lo<v.st<hi)==(v.y>0)
    assert abs(gap(hi))<1e-8 and (lo==0 or abs(gap(lo))<1e-8)
    return lo,hi,max(vals)


def main(out):
    c=pd.read_csv(out/"cycles.csv")
    d=pd.read_csv(out/"spot_daily.csv").set_index("date")
    ref=pd.read_csv("runs/R006/cycles.csv")
    m=c[c.paired].merge(ref[["stage","base","k1","k2","new1","new2","s0","st","keep_t"]],
                        on=["stage","base"],validate="1:1")
    assert len(m)==c.paired.sum()
    rows=[]
    for v in m.itertuples():
        z=d.loc[v.signal:v.expiry,"z"]
        before=z.loc[:v.order_date]
        after=z.loc[v.order_date:]
        lo,hi,peak=interval(v)
        rising=z.cummax()>0
        give=(z.cummax()-z).where(rising,0.).max()
        rows.append(dict(stage=v.stage,base=v.base,expiry=v.expiry,order_date=v.order_date,
                 band=v.band,depth=v.depth,draw_v=v.draw_v,draw_pre=(before.cummax()-before).max(),
                 draw_post=(after.cummax()-after).max(),draw_from_positive=give,
                 early_high=before.max(),post_high=after.max(),low_after=after.min(),z_order=v.z_order,
                 z_after=v.z_after,z_end=v.z_end,scale_pt=v.scale_pt,s_t=v.s_t,settlement=v.st,
                 old1=v.k1,old2=v.k2,new1=v.new1,new2=v.new2,keep=v.keep_t,
                 lower_pt=lo,upper_pt=hi,lower_v=(lo-v.s_t)/v.scale_pt,upper_v=(hi-v.s_t)/v.scale_pt,
                 positive_from_zero=(lo==0),peak_bp=peak,cash_bp=v.cash_bp,settle_bp=v.settle_bp,y=v.y))
    p=pd.DataFrame(rows)
    save(p,out,"payoff")
    print(p.groupby("stage")[["upper_v","lower_v","peak_bp"]].agg(["count","median","min","max"]).round(3).to_string())
    print(p.groupby(["stage",p.draw_post.ge(.5),"band"]).y.agg(["size","mean"]).round(3))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)
