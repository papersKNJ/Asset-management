"""Post-hoc comparisons defined in R011/NOTES.md. Never feed these back to the main fit."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import logit,expit
from .r002 import save
from .r011 import X,TOP,inputs,fit
from .r007_eval import auc
from .r011_eval import corr
from .r011_robust import variant


def weights(n):
    ix=np.random.default_rng(6011).integers(n,size=(5000,(n+5)//6))
    samples=((ix[:,:,None]+np.arange(6))%n).reshape(5000,-1)[:,:n]
    w=np.zeros((5000,n))
    np.add.at(w,(np.arange(5000)[:,None],samples),1)
    return w


def rank_checks(g):
    st=g.stage.iat[0]
    w=weights(len(g))
    ev=g[g.forecast]
    pos=ev.high
    out=[]
    for f in [*X,"p0","p_full"]:
        a=ev.loc[pos,f].to_numpy()
        b=ev.loc[~pos,f].to_numpy()
        m=(a[:,None]>b).astype(float)+.5*(a[:,None]==b)
        u=w[:,ev.index[pos]]
        v=w[:,ev.index[~pos]]
        n=u.sum(1)*v.sum(1)
        ok=n>0
        samples=((u@m)*v).sum(1)[ok]/n[ok]
        lo,hi=np.quantile(samples,[.025,.975])
        train=g[g.ready&~g.forecast]
        r=dict(stage=st,feature=f,auc=m.mean(),lo=lo,hi=hi,valid=ok.sum(),invalid=(~ok).sum())
        if f in X:
            r["warm_auc"]=auc(train.high.to_numpy(),train[f].to_numpy())
            for label,h in [("warm",train),("test",ev)]:
                x=h[h.observed]
                r[label+"_rho"]=corr(x.loss,x[f])
                r[label+"_n"]=len(x)
        out.append(r)
    return out


def direct(g):
    # Direct models use a common, train-only level, not a separate R010 value per month.
    rows=[]
    for i in g.index[g.forecast]:
        t=g.loc[i]
        train=g[g.ready&(g.expiry<t.signal)]
        sev=train[train.observed]
        p0=(train.high.sum()+1)/(len(train)+2)
        l0=sev.loss.mean()
        for name,keys in (("skew",["skew"]),("mom",["mom"]),("rv",["rv"]),("full",list(X))):
            x=t[keys].to_numpy(float)
            b,_=fit(train[keys].to_numpy(),x,train.high.to_numpy(float),np.full(len(train),logit(p0)))
            dl,_=fit(sev[keys].to_numpy(),x,sev.loss.to_numpy()/l0-1)
            p=expit(logit(p0)+b)
            loss=max(0.,l0*(1+dl))
            ev=(1-p)*t.other-p*loss
            rows.append(dict(stage=t.stage,expiry=t.expiry,model=name,p=p,L=loss,ev=ev,high=t.high,loss=t.loss,
                             y=t.y,paired=t.paired,call=ev>0,gain=t.y if ev>0 else 0.))
    return pd.DataFrame(rows)


def main(out):
    t,obs,ref=inputs(out)
    c=pd.read_csv(out/"cycles.csv")
    ranks=[]
    records=[]
    effect=[]
    for st,g in c.groupby("stage"):
        g=g.reset_index(drop=True)
        ranks.extend(rank_checks(g))
        records.append(direct(g))
        kw=dict(features=("skew","mom","rv10"))
        base,frame=variant(t,obs[st],st,ref[st],"rv10","base",kw)
        sel=frame[frame.call_full&frame.paired]
        best=sel.loc[sel.y.idxmax()]
        monthly=g.expiry.map((frame.y*frame.call_full).set_axis(frame.expiry)).fillna(0).to_numpy()
        boot=weights(134)@monthly/134
        lo,hi=np.quantile(boot,[.025,.975])
        base.update(lo=lo,hi=hi,best_expiry=best.expiry,best_bp=best.y/134,
                    net_other_bp=(monthly.sum()-best.y)/134,zero_floor=sel.L_full.le(0).sum())
        effect.append(base)
        cases=[("top2",dict(omit=TOP))]+[("fee"+str(k),dict(fee=k)) for k in (0,2,5)]
        cases.extend((date,dict(omit=(date,))) for date in t[t.ready].expiry)
        for key,opts in cases:
            r,_=variant(t,obs[st],st,ref[st],"rv10",key,{**kw,**opts})
            effect.append(r)
    q=pd.concat(records,ignore_index=True)
    summary=[]
    for (st,model),h in q.groupby(["stage","model"]):
        summary.append(dict(stage=st,model=model,brier=((h.p-h.high.astype(int))**2).mean(),
                            auc=auc(h.high.to_numpy(),h.p.to_numpy()),mae=(h.L-h.loss).abs().mean(),
                            orders=h.call.sum(),fills=(h.call&h.paired).sum(),vs_buy=h.gain.sum()/134))
    for name,x in [("rank_checks",pd.DataFrame(ranks)),("direct_predictions",q),
                   ("direct_scores",pd.DataFrame(summary)),("rv10_refits",pd.DataFrame(effect))]:
        save(x,out,name)
        if name in ("rank_checks","direct_scores"):
            print(x.round(4).to_string(index=False))
    print(pd.DataFrame(effect).query("key=='base'")[["stage","best_expiry","net_other_bp","lo","hi"]])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
