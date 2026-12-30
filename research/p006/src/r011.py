"""P006 R011. Two-part model for overshooting an ex ante upper break-even."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from .r001 import sha
from .r002 import save
from .r010 import walk as r010_walk, gap

X=("skew","mom","rv")
SUBSETS={"level":(),"skew":X[:1],"mom":X[1:2],"rv":X[2:],"no_skew":X[1:],
         "no_mom":X[::2],"no_rv":X[:2],"full":X}
MODELS=("r010","past",*SUBSETS)
TOP=("2022-08-11","2025-10-02")


def inputs(out):
    hashes=[]
    def read(n,k):
        p=Path("runs")/f"R{n:03d}"
        f=p/(k+".csv")
        known={key:h for h,key in (s.split(maxsplit=1) for s in (p/"manifest.sha256").read_text().splitlines())}
        assert sha(f)==known[f.as_posix()]
        hashes.append(sha(f)+"  "+f.as_posix())
        return pd.read_csv(f)
    t=read(10,"signals")
    q=read(10,"predictions")
    o={k:read(10,"outcomes_"+k) for k in ("E","L")}
    s=read(2,"daily").query("m==5").sort_values("date").set_index("date").spot
    (out/"inputs.sha256").write_text("\n".join(hashes)+"\n",encoding="utf8")
    assert len(t)==134 and t.expiry.tolist()[:-1]==t.base.tolist()[1:]
    assert s.index.is_unique and s.notna().all()
    t["spread"]=(t.k3_iv+t.k4_iv-t.k1_iv-t.k2_iv)/2
    t["skew"]=t.spread/(100*np.log((t.k3+t.k4)/(t.k1+t.k2)))
    r=100*np.log(s).diff()
    for k,h in [("mom",5),("mom10",10)]:
        t[k]=t.signal.map(r.rolling(h).sum())
    for k,h in [("rv",20),("rv10",10)]:
        t[k]=t.signal.map(r.rolling(h).std()*np.sqrt(252))
    assert np.isfinite(t.loc[t.ready,list(X)+["spread","mom10","rv10"]]).all().all()
    np.testing.assert_allclose(t.rv[t.ready],(t.v_rv*100/np.sqrt(t["T"]))[t.ready],rtol=0,atol=1e-9)
    ref={k:g.reset_index(drop=True) for k,g in q.groupby("stage")}
    return t,o,ref


def baseline(t,o,stage,ref,fee=1,warm=8,omit=()):
    # R010 ex ante values only. Reconstruct the full chain when prior cases or costs change.
    q=ref if fee==1 and not omit and warm==8 else r010_walk(t,o,stage,fee=fee,warm=warm,omit=omit)
    assert t.base.equals(o.base) and t.base.equals(q.base)
    d=t[["base","expiry","signal","ready",*X,"spread","mom10","rv10"]].copy()
    d["stage"]=stage
    for k in ["omitted","forecast","upper","upper_z","cash_hat","p_high","conditional_high","bp_low","bp_in","ev"]:
        d[k]=q[k]
    d["p0"]=d.p_high
    d["l0"]=-d.conditional_high
    d["other"]=(d.bp_low+d.bp_in)/(1-d.p0)
    m=t.ready&~q.omitted
    assert d.loc[m,"p0"].between(0.,1.,inclusive="neither").all() and d.loc[m,"l0"].gt(0).all()
    np.testing.assert_allclose(((1-d.p0)*d.other-d.p0*d.l0)[m],d.ev[m],atol=1e-8,rtol=0)
    # Realizations are kept apart until past labels are requested.
    actual=o[["base","order_date","paired","terminal","stock","days","roll","buy"]].copy()
    actual["y"]=o.y-(fee-1)*(o.r_cost-o.b_cost)
    actual["high"]=(o.terminal>d.upper)&m
    actual["observed"]=actual.high&o.paired
    actual["loss"]=(-actual.y).clip(lower=0).where(actual.observed)
    actual["tail_loss"]=actual.loss.fillna(0.).where(m&o.paired)
    actual["structural"]=np.nan
    for u in t[m].itertuples():
        i=u.Index
        actual.at[i,"structural"]=max(0.,-gap(u,d.cash_hat.iat[i],o.terminal.iat[i]))
    return d,actual


def fit(x,now,y,offset=None,penalty=1.):
    """Penalized logit with known offset, or relative-loss ridge. Train-only standardization."""
    n,k=x.shape
    if n==0:
        return 0.,np.zeros(1+k)
    mean=x.mean(0)
    sd=x.std(0)
    sd=np.where(sd>1e-10,sd,np.inf)
    a=np.column_stack((np.ones(n),np.clip((x-mean)/sd,-3,3)))
    t=np.r_[1.,np.clip((now-mean)/sd,-3,3)]
    pen=penalty*np.diag([4.]+[float(n)]*k)
    if offset is None:
        b=np.linalg.solve(a.T@a+pen,a.T@y)
    else:
        b=np.zeros(1+k)
        for _ in range(60):
            p=expit(offset+a@b)
            grad=a.T@(p-y)+pen@b
            if max(abs(grad))<1e-10:
                break
            b-=np.linalg.solve(a.T@((p*(1.-p))[:,None]*a)+pen,grad)
        else:
            raise ArithmeticError("logit failed")
    return float(t@b),b


def walk(d,a,penalty=1.,features=X,target="gross",full_only=False):
    """Lock predictions before evaluation. Only indices strictly matured before t are labels."""
    y=a.high.to_numpy(dtype=float)
    p0=d.p0.to_numpy()
    l0=d.l0.to_numpy()
    ok=(d.ready&~d.omitted).to_numpy()
    due=d.expiry.to_numpy()
    matrices={"full":d[list(features)].to_numpy()} if full_only else {
        k:d[list(cols)].to_numpy() for k,cols in SUBSETS.items()}
    actual=(-a.y if target=="signed" else a.structural if target=="structural" else a.loss).to_numpy()
    eligible=(a.high if target=="structural" else a.observed).to_numpy()
    rows=[]
    for i in np.flatnonzero(d.forecast):
        h=np.flatnonzero(ok[:i]&(due[:i]<d.signal.iat[i]))
        j=h[eligible[h]]
        row=dict(pos=i,n_train=len(h),n_severe=len(j),last_expiry=due[h[-1]] if len(h) else None,
                 last_severe=due[j[-1]] if len(j) else None)
        if not full_only:
            row.update(p_r010=p0[i],L_r010=l0[i],p_past=(y[h].sum()+1)/(len(h)+2),
                       L_past=actual[j].mean() if len(j) else l0[i])
            for f in X:
                v=d[f].to_numpy()
                row["median_"+f]=np.median(v[h])
                row["above_"+f]=v[i]>row["median_"+f]
        for model,x in matrices.items():
            dz,coef_p=fit(x[h],x[i],y[h],logit(p0[h]),penalty)
            dl,coef_l=fit(x[j],x[i],actual[j]/l0[j]-1.,None,penalty)
            row["p_"+model]=expit(logit(p0[i])+dz)
            val=l0[i]*(1.+dl)
            row["L_"+model]=val if target=="signed" else max(0.,val)
            if model=="full":
                row.update({"beta_p_"+f:b for f,b in zip(("intercept",*features),coef_p)})
                row.update({"beta_L_"+f:b for f,b in zip(("intercept",*features),coef_l)})
        rows.append(row)
    q=d.join(pd.DataFrame(rows).set_index("pos"))
    for model in (["full"] if full_only else MODELS):
        q["cost_"+model]=q["p_"+model]*q["L_"+model]
        q["ev_"+model]=(1-q["p_"+model])*q.other-q["cost_"+model]
    q["ev_prob"]=(1-q.p_full)*q.other-q.p_full*q.l0
    q["ev_size"]=(1-q.p0)*q.other-q.p0*q.L_full
    for name in (["full","prob","size"] if full_only else [*MODELS,"prob","size"]):
        q["call_"+name]=q.forecast&q["ev_"+name].gt(0)
    return q


def evaluate(q,a):
    u=q.merge(a,on="base",validate="1:1")
    u["test_pair"]=u.forecast&u.paired
    u["test_loss"]=u.forecast&u.observed
    u["call_buy"]=False
    u["call_roll"]=u.ready&~u.omitted
    u["call_oracle"]=u.test_pair&u.y.gt(0)
    for name in [*MODELS,"prob","size","roll","buy","oracle"]:
        u["gain_"+name]=u["call_"+name]*u.y
    return u


def main(out,small):
    t,obs,ref=inputs(out)
    if small:
        # Symmetric score equations have zero correction. Relative ridge: 2/(2+4).
        a=np.zeros((2,1))
        b,_=fit(a,a[0],np.array([0.,1.]),np.zeros(2))
        m,_=fit(a,a[0],np.ones(2))
        assert b==0 and abs(m-1/3)<1e-12
        u=t[t.ready].iloc[0]
        assert abs(u.spread+1)<1e-10 and abs(u["skew"]+1/(100*np.log(243.75/238.75)))<1e-10
        print("closed form:",b,m,"first slope:",u["skew"])
        return
    save(t,out,"signals")
    preds=[]
    results=[]
    for st,o in obs.items():
        d,a=baseline(t,o,st,ref[st])
        q=walk(d,a)
        u=evaluate(q,a)
        preds.append(q)
        results.append(u)
        assert (u.forecast.sum(),u.loc[u.forecast,"high"].sum())==(16,5)
        assert (u.call_r010==ref[st].call_ev).all()
    save(pd.concat(preds,ignore_index=True),out,"forecasts")
    g=pd.concat(results,ignore_index=True)
    save(g,out,"cycles")
    v=g[g.forecast]
    print(v.groupby("stage")[["forecast","test_pair","high","test_loss","call_full","call_prob","call_size","gain_full"]].sum().T)
    print(v.groupby("stage")[["p_full","L_full","ev_full"]].agg(["min","max"]).round(3))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    main(args.out,args.small)
