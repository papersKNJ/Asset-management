"""P006 R009. Joint forecasts on unique signals. Conditional policy uses only earlier settlements."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import softmax,logsumexp
from .r002 import save
from .r004 import summary
from .r009 import FEATS,TOP,labels,NAMES
from .r007_eval import auc

MODEL=("prior","two","full")
STRATS=("buy","roll","mean","prior","two","full","seen_path","perfect")


def multinomial(x,y,t):
    """Sum multinomial NLL + 0.5 pseudo-observation per intercept + n/12 ||slopes||^2."""
    n,k=x.shape
    mu=x.mean(axis=0)
    sd=x.std(axis=0)
    scale=np.where(sd>1e-12,sd,1.)
    v=(x-mu)/scale
    obs=(t-mu)/scale
    obs[sd<=1e-12]=0
    # Sixth class is the reference for the intercept. Penalize all six slopes symmetrically.
    a=np.zeros((n+1,k+1))
    a[:,0]=1
    a[:n,1:]=v
    Y=np.vstack([np.eye(6)[y],np.ones(6)*.5])
    count=Y.sum(axis=1)
    pen=np.r_[np.zeros(6),np.full(k*6,n/6)]
    free=np.arange(len(pen))!=5
    b=np.zeros((k+1,6))
    b[0]=np.log(Y.sum(0)/Y.sum(0)[-1])
    def objective(z):
        s=a@z
        return count@logsumexp(s,axis=1)-(s*Y).sum()+n/12*np.square(z[1:]).sum()
    for _ in range(40):
        p=softmax(a@b,axis=1)
        grad=(a.T@(count[:,None]*p-Y)).ravel()+pen*b.ravel()
        if np.max(abs(grad[free]))<1e-8:
            return softmax(np.r_[1.,obs]@b)
        h=(p[:,:,None]*np.eye(6)-p[:,:,None]*p[:,None,:])*count[:,None,None]
        H=np.einsum("ni,nj,nab->iajb",a,a,h).reshape(len(pen),len(pen))+np.diag(pen)
        step=np.zeros_like(b)
        step.ravel()[free]=np.linalg.solve(H[free][:,free],grad[free])
        old=objective(b)
        while objective(b-step)>old+1e-12:
            step*=.5
        b-=step
    raise ArithmeticError("softmax fit failed")


def forecast(a,warm=8,upper=1.,depth=.5,omit=(),pool="ready"):
    ready=a[pool].to_numpy()
    excluded=a.expiry.isin(omit).to_numpy()
    d=a[["base","expiry","signal","ready","hit","top","v_pct","delta","trend","rv_iv","z_end","draw_v"]].reset_index(drop=True)
    d["label"]=labels(d,upper,depth)
    d["omitted"]=excluded
    d["forecast"]=False
    last=d.expiry.to_numpy()
    target=d.label.to_numpy()
    history=ready & ~excluded
    X=d[FEATS].to_numpy()
    rec=[]
    for i in np.flatnonzero(history):
        h=np.flatnonzero(history[:i] & (last[:i]<d.at[i,"signal"]))
        row=dict(pos=i,n_train=len(h),last_expiry=last[h[-1]] if len(h) else None)
        if len(h)>=warm:
            d.at[i,"forecast"]=True
            p=(np.bincount(target[h],minlength=6)+.5)/(len(h)+3)
            for name,k in zip(MODEL,[0,2,4]):
                v=multinomial(X[h,:k],target[h],X[i,:k]) if k else p
                row.update({f"{name}_p{j}":v[j] for j in range(6)})
        rec.append(row)
    return d.join(pd.DataFrame(rec).set_index("pos"))


def probs(d,model):
    return d[[f"{model}_p{i}" for i in range(6)]].to_numpy(float)


def predict_tasks(d,model):
    p=probs(d,model)
    y=d.label.to_numpy(int)
    band=p.reshape(-1,3,2).sum(axis=2)
    deep=p[:,1::2].sum(1)
    yield "joint",y,p
    yield "terminal",y//2,band
    yield "deep",y%2,np.c_[1-deep,deep]
    for j,k in enumerate(["nonpositive","inside","above"]):
        yield k,(y//2==j).astype(int),np.c_[1-band[:,j],band[:,j]]


def evaluate(d):
    f=d[d.forecast].copy()
    rows=[]
    obs=[]
    for name in MODEL:
        for task,y,p in predict_tasks(f,name):
            n=len(y)
            assert (y>=0).all()
            np.testing.assert_allclose(p.sum(axis=1),1.,atol=1e-10,rtol=0)
            counts=p.shape[1]
            # Exact ties in frequency sums can differ by an ulp after CSV export.
            # Only decisions and ranks use rounding; proper scores use full precision.
            choice=p.round(12).argmax(axis=1)
            brier=((np.eye(counts)[y]-p)**2).sum(1)/(2 if counts==2 else 1)
            ll=-np.log(np.clip(p[np.arange(n),y],1e-15,1))
            hits=choice==y
            obs.append(pd.DataFrame(dict(base=f.base,expiry=f.expiry,task=task,model=name,actual=y,choice=choice,
                                    correct=hits,brier=brier,log_loss=ll,realized_prob=p[np.arange(n),y])))
            r=dict(task=task,model=name,n=n,hits=hits.sum(),brier=brier.mean(),log_loss=ll.mean(),accuracy=100*hits.mean())
            if counts==2:
                r.update(wins=y.sum(),called=choice.sum(),tp=(y*choice).sum(),auc=auc(y==1,p[:,1].round(12)))
            rows.append(r)
    s=pd.DataFrame(rows)
    for k in ["brier","log_loss","hits"]:
        base=s[s.model=="prior"].set_index("task")[k]
        s[k+"_gain"]=(s.task.map(base)-s[k])*(1 if k!="hits" else -1)
    return s,pd.concat(obs,ignore_index=True)


def policy(d,g):
    b=g.sort_values("base").reset_index(drop=True)
    assert b.base.equals(d.base)
    u=b[["stage","base","expiry","signal","order_date","stock","days","H","roll","buy","y","paired"]].copy()
    u["forecast"]=d.forecast
    u["label"]=d.label
    u["omitted"]=d.omitted
    last=d.expiry.to_numpy()
    y=b.y.to_numpy()
    kinds=d.label.to_numpy()
    history=(b.paired&~d.omitted).to_numpy()
    pr={m:probs(d,m) for m in MODEL}
    records=[]
    for i in np.flatnonzero(d.forecast):
        h=np.flatnonzero(history[:i] & (last[:i]<d.signal.iat[i]))
        a=np.bincount(kinds[h],minlength=6)
        prior=y[h].mean() if len(h) else 0.
        value=(np.bincount(kinds[h],weights=y[h],minlength=6)+2*prior)/(a+2)
        row=dict(pos=i,n_pairs=len(h),exp_mean=prior)
        for m in MODEL:
            row["exp_"+m]=pr[m][i]@value
        # Only these two diagnostics may read this cycle's path or return.
        row["exp_seen_path"]=value[kinds[i]]
        row.update({f"value_{j}":e for j,e in enumerate(value)})
        records.append(row)
    u=u.join(pd.DataFrame(records).set_index("pos"))
    for k in STRATS:
        if k in ["buy","roll","perfect"]:
            call=d.ready & ~d.omitted & (k!="buy")
            if k=="perfect":
                call=call & u.y.gt(0)
        else:
            call=d.forecast & u["exp_"+k].gt(0)
        u["call_"+k]=call
        u["bp_"+k]=call*u.y
    return u


def performance(b):
    rows=[]
    for k in STRATS:
        call=b["call_"+k]
        r=np.where(call,b.roll,b.buy)
        q=b[b.forecast&b.paired]
        rows.append(dict(stage=b.stage.iat[0],rule=k,orders=call.sum(),rolls=(call&b.paired).sum(),
                 test_n=len(q),test_roll=q["call_"+k].sum(),test_win=(q["call_"+k]&q.y.gt(0)).sum(),
                 vs_buy_bp=b["bp_"+k].mean(),vs_roll_bp=(b["bp_"+k]-b.y).mean(),
                 test_vs_buy_bp=q["bp_"+k].mean(),**summary(b.stock.to_numpy(),r,b.days.to_numpy())))
    return pd.DataFrame(rows)


def main(out):
    a=pd.read_csv(out/"paths.csv")
    c=pd.read_csv(out/"cycles.csv")
    d=forecast(a)
    allhits=forecast(a,pool="hit")
    scores=[]
    losses=[]
    for lab,g in [("ready",d),("all_hits",allhits)]:
        s,u=evaluate(g)
        scores.append(s.assign(sample=lab))
        losses.append(u.assign(sample=lab))
    path_policies=[policy(d,v) for _,v in c.groupby("stage")]
    perf=pd.concat([performance(g) for g in path_policies],ignore_index=True)
    scores=pd.concat(scores,ignore_index=True)
    save(d,out,"forecasts")
    save(allhits,out,"all_hits")
    save(scores,out,"scores")
    save(pd.concat(losses,ignore_index=True),out,"losses")
    save(pd.concat(path_policies,ignore_index=True),out,"policies")
    save(perf,out,"performance")
    print(scores.query("sample=='ready'")[["task","model","n","hits","brier","brier_gain","auc"]].round(4).to_string(index=False))
    print(perf[["stage","rule","orders","test_win","vs_buy_bp"]].round(3).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
