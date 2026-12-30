"""Post-hoc matched-calendar and direct binary forecasts. No optimization of signal rules."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r002 import save
from .r007_eval import auc
from .r008 import prob_fit
from .r009 import FEATS
from .r009_predict import probs,policy,performance
from .r009_robust import weights


def evaluate(out):
    def read(x):
        return pd.read_csv(out/(x+".csv"))
    a=read("paths")
    raw=read("forecasts")
    broad=read("all_hits")
    c=read("cycles")
    d=read("spot_daily")
    X=a[FEATS].to_numpy()
    t=raw.forecast.to_numpy()
    assert broad.loc[t,"forecast"].all() and a.base.equals(raw.base) and a.base.equals(broad.base)
    w=weights(len(a),6)[:,t]
    rows=[]
    by_signal=[]
    y=a.label.to_numpy()
    for sample,q in [("ready",raw),("all_hits",broad)]:
        for method in ["joint","binary"]:
            for task,truth in [("inside",y//2==1),("deep",y%2==1)]:
                p={}
                for model,dim in [("prior",0),("two",2),("full",4)]:
                    if method=="joint":
                        p[model]=probs(q[t],model)[:,[2,3] if task=="inside" else [1,3,5]].sum(1)
                    else:
                        lst=[]
                        for i in np.flatnonzero(t):
                            h=a.ready.to_numpy() if sample=="ready" else a.hit.to_numpy()
                            h=h&(a.expiry<a.signal.iat[i]).to_numpy()
                            assert h.sum()==q.n_train.iat[i]
                            if dim:
                                val,_=prob_fit(X[h,:dim],truth[h].astype(float),X[i,:dim],1.)
                            else:
                                val=(truth[h].sum()+1)/(h.sum()+2)
                            lst.append(val)
                        p[model]=np.array(lst)
                    v=p[model]
                    target=truth[t]
                    loss=(v-target)**2
                    gain=(p["prior"]-target)**2-loss
                    sims=(w*gain).sum(axis=1)/w.sum(axis=1)
                    lo,hi=np.quantile(sims[1:],[.025,.975])
                    choice=v.round(12)>.5
                    rows.append(dict(sample=sample,method=method,task=task,model=model,n=len(v),
                        hits=sum(choice==target),tp=sum(choice&target),calls=sum(choice),
                        brier=loss.mean(),auc=auc(target,v.round(12)),gain=gain.mean(),lo=lo,hi=hi))
                by_signal.append(pd.DataFrame(dict(expiry=a.expiry[t],sample=sample,method=method,
                         task=task,truth=truth[t],prior=p["prior"],two=p["two"],full=p["full"])))
    table=pd.DataFrame(rows)
    save(table,out,"matched_scores")
    save(pd.concat(by_signal,ignore_index=True),out,"matched_forecasts")
    broader=broad.copy()
    broader["forecast"]=raw.forecast
    ledger=pd.concat([policy(broader,g) for _,g in c.groupby("stage")],ignore_index=True)
    perf=pd.concat([performance(g) for _,g in ledger.groupby("stage")],ignore_index=True)
    save(ledger,out,"broad_policy")
    save(perf,out,"broad_performance")
    events=[]
    for base,g in d.groupby("base"):
        o=g[g.z>=1]
        h=g[g.z<0]
        events.append(dict(base=base,first_one=o.date.min(),first_dip=h.date.min(),pre_expiry_one=bool((g.z.iloc[:-1]>=1).any()),
                           t_peak=g.z.max()==0,above_and_below=(g.z.max()>0 and g.z.min()<0)))
    save(a[a.hit].merge(pd.DataFrame(events),on="base",validate="1:1"),out,"crossings")
    print(table.query("model=='full'").round(4).to_string(index=False))
    print(perf.query("rule=='full'")[["stage","orders","test_win","vs_buy_bp"]])


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    evaluate(ap.parse_args().out)
