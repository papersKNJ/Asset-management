"""Resample paired forecast outcomes on the full chronological 134-cycle calendar."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r002 import save
from .r008 import PAIRS,MODELS

N,SEED=5000,6008


def sample_weights(n,block):
    raw=np.random.default_rng(SEED).integers(0,n,size=(N,(n+block-1)//block))
    j=((raw[:,:,None]+np.arange(block))%n).reshape(N,-1)[:,:n]
    w=np.zeros((N,n),float)
    np.add.at(w,(np.arange(N)[:,None],j),1.)
    return np.vstack((np.ones(n),w))


def divide(x,n):
    return np.divide(x,n,out=np.full(len(n),np.nan),where=n>0)


def scores(g,w):
    n=w.shape[1]
    assert n==134
    d=g[g.test]
    # Events are a subset of the calendar, never filled with a zero classification error.
    h=w[:,d.month.to_numpy()]
    den=h.sum(axis=1)
    y=d.y.to_numpy()
    t=y>0
    def weighted(a):
        return np.sum(h*a,axis=1)
    for m in MODELS:
        p=d["p_"+m].to_numpy()
        v=d["y_"+m].to_numpy()
        success=p>.5
        # Give half credit to tied predictions in every resample.
        pairs=(p[t,None]>p[None,~t]).astype(float)+.5*(p[t,None]==p[None,~t])
        total=h[:,t].sum(axis=1)*h[:,~t].sum(axis=1)
        rank=np.einsum("bi,ij,bj->b",h[:,t],pairs,h[:,~t])
        yield m,dict(brier=divide(weighted((p-t)**2),den),auc=divide(rank,total),
                     hit_pp=100*divide(weighted(success==t),den),
                     mae=divide(weighted(abs(v-y)),den),
                     p_bp=weighted(y*success)/n,y_bp=weighted(y*(v>0))/n)


def main(out):
    c=pd.read_csv(out/"cycles.csv")
    q=pd.read_csv(out/"top_decisions.csv")
    link=pd.read_csv(out/"top_effect.csv").set_index(["stage","scenario","pair"])
    rows=[]
    for block in [3,6,12]:
        w=sample_weights(134,block)
        for stage in ["E","L"]:
            order=c[c.stage==stage].reset_index(drop=True).reset_index().set_index("base")["index"]
            for scenario,g in q[q.stage==stage].groupby("scenario"):
                g=g.copy()
                g["month"]=g.base.map(order)
                assert g.loc[g.test,"month"].is_unique
                sc=dict(scores(g,w))
                for a,b in PAIRS:
                    pair=a+"_"+b
                    base=link.loc[(stage,scenario,pair)]
                    for k in sc[a]:
                        direction=-1 if k in ["brier","mae"] else 1
                        r=direction*(sc[b][k]-sc[a][k])
                        ref=base[dict(brier="gain_brier",mae="gain_mae",p_bp="p_calendar_bp",y_bp="y_calendar_bp",
                                      hit_pp="gain_hits",auc="gain_auc")[k]]
                        if k=="hit_pp":
                            ref=100*ref/base.test_n
                        np.testing.assert_allclose(r[0],ref,atol=1e-9,rtol=0)
                        values=r[1:][np.isfinite(r[1:])]
                        lo,hi=np.quantile(values,[.025,.975])
                        rows.append(dict(stage=stage,scenario=scenario,block=block,pair=pair,metric=k,
                                         estimate=r[0],lo=lo,hi=hi,valid=len(values),invalid=N-len(values)))
    z=pd.DataFrame(rows)
    save(z,out,"bootstrap")
    print(z.query("block==6 and metric=='brier' and scenario in ['base','both_refit']").round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
