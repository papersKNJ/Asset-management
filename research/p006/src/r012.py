"""R012. Compare rolling RV inputs with the original and positive conditional-loss estimators."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from .r001 import sha
from .r002 import save
from .r011 import inputs as load_r011,baseline,fit

WINDOWS=(5,10,15,20)
AUG="2022-08-11"
MAIN=("linear","positive")
RULES=MAIN+("floor10","floor25","floor50","fallback")


def inputs(out):
    t,o,ref=load_r011(out)
    def prior(k):
        root=Path("runs/R011")
        known={p:h for h,p in (s.split(maxsplit=1) for s in (root/"manifest.sha256").read_text().splitlines())}
        f=root/(k+".csv")
        assert sha(f)==known[f.as_posix()]
        with (out/"inputs.sha256").open("a",encoding="utf8",newline="\n") as h:
            h.write(sha(f)+"  "+f.as_posix()+"\n")
        return pd.read_csv(f)
    frozen=prior("sensitivity_predictions")
    aug=prior("rv10_refits")
    spot=pd.read_csv("runs/R002/daily.csv").query("m==5").sort_values("date").set_index("date").spot
    ret=np.log(spot).diff()*100.
    for n in WINDOWS:
        v=t.signal.map(ret.rolling(n).std(ddof=1)*np.sqrt(252))
        if n in (10,20):
            np.testing.assert_allclose(v,t["rv10" if n==10 else "rv"],equal_nan=True,rtol=0,atol=1e-9)
        t["rv"+str(n)]=v
    assert t.ready.sum()==24 and t.hit.sum()==31
    assert np.isfinite(t.loc[t.ready,["rv"+str(n) for n in WINDOWS]]).all().all()
    return t,o,ref,frozen,aug


def severity(x,now,y,penalty=1.):
    """Same ridge scaling in the two fits. y is D/L0 and may contain observed zeros."""
    n,k=x.shape
    if not n:
        return dict(linear_factor=1.,positive_factor=1.,max_abs_z=0.,n_clipped=0)
    assert (y>=0).all() and np.isfinite(y).all()
    sd=x.std(axis=0)
    z=(np.vstack([x,now])-x.mean(0))/np.where(sd>1e-10,sd,np.inf)
    obs=np.r_[1.,np.clip(z[-1],-3,3)]
    a=np.column_stack((np.ones(n),np.clip(z[:-1],-3,3)))
    pen=penalty*np.diag([4.]+[float(n)]*k)
    lin=np.linalg.solve(a.T@a+pen,a.T@(y-1))
    def objective(b):
        eta=a@b
        return np.sum(np.exp(eta)-y*eta)+.5*b@pen@b
    b=np.zeros(k+1)
    for _ in range(60):
        mu=np.exp(a@b)
        grad=a.T@(mu-y)+pen@b
        if np.max(abs(grad))<1e-10:
            break
        step=np.linalg.solve(a.T@(mu[:,None]*a)+pen,grad)
        cur=objective(b)
        while objective(b-step)>cur+1e-12:
            step*=.5
        b-=step
    else:
        raise ArithmeticError("positive severity fit did not converge")
    info=dict(linear_factor=1+obs@lin,positive_factor=np.exp(obs@b),
              max_abs_z=abs(z[-1]).max(),n_clipped=(abs(z[-1])>3).sum())
    if k==3:
        for j,name in enumerate(("intercept","skew","mom","rv")):
            info["linear_"+name]=obs[j]*lin[j]
            info["log_"+name]=obs[j]*b[j]
    return info


def forecast(d,a,horizon,vol,penalty=1.):
    """Only completed labels enter either training window."""
    m=(d.ready&~d.omitted).to_numpy()
    due=d.expiry.to_numpy()
    hflag=a.high.to_numpy()
    obs=a.observed.to_numpy()
    prob=d.p0.to_numpy()
    loss=d.l0.to_numpy()
    y=a.loss.to_numpy()
    x=np.column_stack((d["skew"],d.mom,vol))
    rows=[]
    for i in np.flatnonzero(d.forecast):
        h=np.flatnonzero(m[:i]&(due[:i]<d.signal.iat[i]))
        j=h[obs[h]]
        shift,_=fit(x[h],x[i],hflag[h].astype(float),logit(prob[h]),penalty)
        p=expit(logit(prob[i])+shift)
        ans=severity(x[j],x[i],y[j]/loss[j],penalty)
        raw=loss[i]*ans["linear_factor"]
        bounded=max(0.,raw)
        positive=loss[i]*ans["positive_factor"]
        assert 0<p<1 and positive>0 and np.isfinite(positive)
        item=dict(pos=i,n_train=len(h),n_severe=len(j),last_train=due[h[-1]],
                  last_severe=due[j[-1]] if len(j) else None,p=p,raw=raw,
                  L_linear=bounded,L_positive=positive,L_fallback=loss[i] if raw<=0 else raw,
                  break_even_loss=(1-p)*d.other.iat[i]/p,**ans)
        for alpha in (10,25,50):
            item["L_floor"+str(alpha)]=max(bounded,loss[i]*alpha/100)
        rows.append(item)
    sel=["stage","base","expiry","signal","ready","omitted","forecast","skew","mom",
         "upper","p0","l0","other"]
    q=d[sel].join(pd.DataFrame(rows).set_index("pos"))
    q["horizon"]=horizon
    q["rv_input"]=vol
    for rule in RULES:
        q["ev_"+rule]=(1-q.p)*q.other-q.p*q["L_"+rule]
        q["call_"+rule]=q.forecast & (q["ev_"+rule]>0)
    return q


def ledger(q,a):
    v=q.merge(a[["base","terminal","paired","stock","days","roll","buy","y","high","observed","loss",
                 "tail_loss"]],on="base",validate="1:1")
    v["test_pair"]=v.forecast&v.paired
    v["test_loss"]=v.forecast&v.observed
    for name in RULES:
        v["gain_"+name]=v["call_"+name]*v.y
    return v


def build(t,o,ref,fee=1,warm=8,omit=(),penalty=1.):
    for stage,u in o.items():
        d,a=baseline(t,u,stage,ref[stage],fee=fee,warm=warm,omit=omit)
        for h in WINDOWS:
            q=forecast(d,a,h,t["rv"+str(h)],penalty)
            yield ledger(q,a)


def match(g,frozen,aug_ref,scenario):
    if scenario=="base" and g.horizon.iat[0] in (10,20):
        st=g.stage.iat[0]
        h=g.horizon.iat[0]
        k="rv10" if h==10 else "base"
        old=frozen[(frozen.key==k)&(frozen.stage==st)]
        a=g[g.forecast]
        assert a.expiry.tolist()==old.expiry.tolist()
        for col,ref in (("p","p_full"),("L_linear","L_full"),("ev_linear","ev_full"),("call_linear","call_full")):
            np.testing.assert_allclose(a[col],old[ref],atol=1e-8,rtol=0)
    if g.horizon.iat[0]==10:
        k="base" if scenario=="base" else AUG
        old=aug_ref[(aug_ref.stage==g.stage.iat[0])&(aug_ref.key==k)].iloc[0]
        assert abs(g.gain_linear.mean()-old.call_full_bp)<1e-10
        assert "|".join(g.loc[g.paired&g.call_linear,"expiry"])==old.call_full_dates


def main(out,small=False):
    t,o,ref,frozen,aug_ref=inputs(out)
    if small:
        # One covariate, all-zero covariate observations, all relative losses zero.
        r=severity(np.zeros((4,1)),np.zeros(1),np.zeros(4))
        assert abs(r["linear_factor"]-.5)<1e-12
        assert abs(r["positive_factor"]-0.56714329040978)<1e-10
        print("synthetic, intercept only",r)
        return
    save(t,out,"signals")
    for tag,omit in (("base",()),("refit",(AUG,))):
        parts=[]
        for g in build(t,o,ref,omit=omit):
            match(g,frozen,aug_ref,tag)
            parts.append(g)
        data=pd.concat(parts,ignore_index=True)
        save(data,out,"cycles" if tag=="base" else "refit")
        print(tag)
        print(data.groupby(["stage","horizon"]).agg(n=("base","size"),linear=("call_linear","sum"),
              positive=("call_positive","sum"),old_bp=("gain_linear","mean"),
              new_bp=("gain_positive","mean"),min_bp=("L_positive","min")).round(4).to_string())
    print("R011 10/20 and August refit match verified.")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    main(args.out,args.small)
