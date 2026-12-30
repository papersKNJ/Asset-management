"""R011 chronological variant refits. No reuse of affected histories."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save
from .r011 import X,TOP,inputs,baseline,walk


def settings(t):
    yield "main","base",{}
    for f,alt in zip(X,["spread","mom10","rv10"]):
        yield "input",alt,dict(features=tuple(alt if k==f else k for k in X))
    for k,values in (("penalty",[.25,4]),("warm",[6,10,12]),("target",["signed","structural"]),("fee",[0,2,5])):
        for x in values:
            yield k,str(x),{k:x}
    yield "omit","jan26",dict(omit=("2026-01-08",))
    yield "omit","top2",dict(omit=TOP)
    for k in t.loc[t.ready,"expiry"]:
        yield "date",k,dict(omit=(k,))
    for y in sorted(t.expiry.str[:4].unique()):
        yield "year",y,dict(omit=tuple(t.loc[t.expiry.str.startswith(y),"expiry"]))


def variant(t,o,st,ref,kind,key,kw):
    base={k:v for k,v in kw.items() if k in ("fee","omit","warm")}
    params={k:v for k,v in kw.items() if k not in base}
    d,a=baseline(t,o,st,ref,**base)
    q=walk(d,a,full_only=True,**params)
    h=q.forecast
    m=h&a.observed
    q=q.copy()
    past=t.ready&~q.omitted
    for f in X:
        med=t[f].where(past).expanding().median().shift()
        q["below_"+f]=h&t[f].le(med)
    q["high"]=a.high
    q["y"]=a.y
    q["loss"]=a.loss
    q["paired"]=a.paired
    q["kind"]=kind
    q["key"]=key
    x=q[h]
    changes=dict(kind=kind,key=key,stage=st,calendar=len(d),n=h.sum(),n_high=x.high.sum(),n_loss=m.sum(),
                 win_n=(m&a.y.gt(0)).sum(),max_ev=x.ev_full.max(),mean_ev=x.ev_full.mean())
    # Alternate fits are also scored against the actual downside D, for a common endpoint.
    for k,p,l in (("base",q.p0,q.l0),("full",q.p_full,q.L_full)):
        changes["brier_"+k]=np.mean((p[h]-x.high.astype(int))**2)
        changes["mae_"+k]=(l[m]-a.loss[m]).abs().mean()
    for key2 in ("brier","mae"):
        changes[key2+"_gain"]=changes[key2+"_base"]-changes[key2+"_full"]
    for rule in ("call_full","call_prob","call_size","below_skew","below_mom","below_rv"):
        sel=q[rule]
        changes[rule+"_n"]=(sel&a.paired).sum()
        changes[rule+"_bp"]=(sel*a.y).sum()/134
        changes[rule+"_dates"]="|".join(t.expiry[sel&a.paired])
    keep=["kind","key","stage","base","expiry","n_train","n_severe","last_expiry","upper","p0","l0",
          "p_full","L_full","ev_full","call_full","call_prob","call_size","below_skew","below_mom","below_rv",
          "high","paired","y","loss"]
    return changes,x[keep]


def main(out):
    t,obs,ref=inputs(out)
    rows=[]
    detail=[]
    for kind,key,kw in settings(t):
        for stage,o in obs.items():
            r,d=variant(t,o,stage,ref[stage],kind,key,kw)
            rows.append(r)
            detail.append(d)
    tab=pd.DataFrame(rows)
    save(tab,out,"sensitivity")
    save(pd.concat(detail,ignore_index=True),out,"sensitivity_predictions")
    print(tab[~tab.kind.isin(["year","date"])][["kind","key","stage","n","n_loss","brier_gain","mae_gain",
          "call_full_n","call_full_bp","below_mom_bp"]].round(4).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
