"""Sampling uncertainty and influence of individual expiries on the R004 comparator."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save
from .r004 import LEVELS, TARGETS
from .r004_match import capture, mix, risk, match, ratio, interval, draws


def measures(x,h):
    result={}
    for pct in LEVELS:
        metrics=risk(x,mix(x,h,pct/100))
        for field,value in metrics.items():
            result[(f"q{pct}",field)]=value
    for field in ["up","down","es95","cycle_mdd"]:
        result[("q50-q100",field)]=result[("q50",field)]-result[("q100",field)]
    for t in TARGETS:
        for field,value in match(x,h,t).items():
            result[(f"D{t}",field)]=value
    return result


def bootstrap(x,h):
    obs=measures(x,h)
    rows=[]
    for block in [6,3,12]:
        take=draws(len(x),block)
        sim=measures(x[take],h[take])
        for (name,field),value in sim.items():
            rows.append(dict(block=block,sample=name,metric=field,
                             value=float(obs[name,field]),**interval(value)))
    return pd.DataFrame(rows)


def influence(base):
    a=base.copy()
    a["overlay"]=a.full5-a.stock
    a["year"]=a.expiry.str[:4]
    groups=[("full","all",a)]
    for name,i in [("max_overlay",a.overlay.idxmax()),("min_overlay",a.overlay.idxmin())]:
        groups.append((name,a.loc[i,"expiry"],a.drop(index=i)))
    for year in a.year.unique():
        groups.append(("year",year,a[a.year!=year]))
    rows=[]
    for mode,label,b in groups:
        x=b.stock.to_numpy()
        h=b.full5.to_numpy()
        point=measures(x,h)
        line={name+"_"+k:float(v) for (name,k),v in point.items() if name in ["q100","q50-q100","D90"]}
        rows.append(dict(removed=mode,when=label,n=len(b),**line))
    return pd.DataFrame(rows)


def attribution(c):
    rows=[]
    for pct,b in c.groupby("q_pct"):
        x=b.stock
        for name,mask in [("up",x>0),("down",x<0),("flag_down",b.flag & (x<0)),("regular_down",~b.flag & (x<0))]:
            p=b[mask]
            row=dict(q_pct=pct,group=name,n=len(p),sum_overlay=p.overlay.sum(),
                     signed_capture_pp=100*p.overlay.sum()/x[x>0 if name=="up" else x<0].sum())
            for field in ["stock","premium","cost","interest","payout","overlay","ret"]:
                row[field+"_bp"]=10000*p[field].mean()
            rows.append(row)
    return pd.DataFrame(rows)


def lookup(out,x,h):
    """Small exact-target reference table. Keep an infeasible q blank, including in resamples."""
    a=pd.read_csv(out/"targets.csv")
    a=a[(a.scenario=="base")&(a.m==5)&a.feasible].sort_values("target_down")
    tbl=a[["target_down","q_pct","up","es95","stock_tail_loss","pair_mdd","cycle_mdd","best_m","best_up"]].copy()
    tbl["up_plus_3pp"]=tbl.up+3
    ix=draws(len(x))
    d=capture(x[ix],h[ix])[1]
    tbl["invalid_pct"]=[100*np.isnan(ratio(d,t)).mean() for t in tbl.target_down]
    return tbl


def main(out):
    a=pd.read_csv(out/"scenarios.csv").query("scenario=='base'")
    c=pd.read_csv(out/"cycles.csv")
    x,h=a.stock.to_numpy(),a.full5.to_numpy()
    intervals=bootstrap(x,h)
    parts=attribution(c)
    change=influence(a)
    for name,b in [("bootstrap",intervals),("attribution",parts),("influence",change),
                   ("baseline",lookup(out,x,h))]:
        save(b,out,name)
    print(intervals.query("block==6 and sample in ['q50-q100','D90']").round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
