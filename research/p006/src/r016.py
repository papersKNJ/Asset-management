"""P006 R016: expanding-window forecasts with common trend and volatility controls."""
from pathlib import Path
from itertools import product
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from .r001 import sha
from .r002 import save
from .r011 import baseline
from .r015 import inputs as inputs15,walk,KEY,OCT

SCENARIOS={"base":(1,()),"oct":(1,(OCT,)),**{
    ("oct_fee" if omit else "fee")+str(f):(f,(OCT,) if omit else ())
    for f,omit in product([0,2,5],[False,True])}}
MAIN=["mom20","log60"]
SPECS={"main":MAIN,"trend5":["mom5","log60"],"trend60":["mom60","log60"],
       "rv_level":MAIN+["logh"],"rv_ratio":MAIN+["ratio"],"lagged":["mom20","loglag"],
       "time":MAIN+["years"],"seeded":MAIN}
NAMES=["control","plus","down","strong","weak","r010","r015_asym","r015_strong"]


def inputs(out):
    t,ref,o,fees,_=inputs15(out)
    f=Path("runs/R015/cycles.csv")
    h=sha(f)
    assert h+"  "+f.as_posix() in (f.parent/"manifest.sha256").read_text().splitlines()
    with (out/"inputs.sha256").open("a",encoding="utf8",newline="\n") as file:
        file.write(h+"  "+f.as_posix()+"\n")
    spot=pd.read_csv("runs/R002/daily.csv").query("m==5").sort_values("date").set_index("date").spot
    assert spot.index.is_unique
    ret=100*np.log(spot).diff()
    for h in [5,20,60]:
        t["mom"+str(h)]=t.signal.map(ret.rolling(h).sum())
    vol=ret.rolling(60).std()*np.sqrt(252)
    t["rv60"]=t.signal.map(vol)
    for h in [5,10,15,20]:
        t["lag"+str(h)]=t.signal.map(vol.shift(h))
    return t,ref,o,fees,pd.read_csv(f)


def calendar(t,ref,o,fees,old):
    for sc,(fee,omit) in SCENARIOS.items():
        for st,obs in o.items():
            d,a=baseline(t,obs,st,ref[st],fee=fee,omit=omit)
            u=fees.query("stage==@st and fee_bp==@fee").sort_values("base").reset_index(drop=True)
            assert u.base.equals(t.base)
            a["buy"]=u.prior.where(t.ready,u.H)
            a["roll"]=u.roll5.where(t.ready,u.H)
            np.testing.assert_allclose((a.roll-a.buy)*1e4,a.y,atol=1e-8,rtol=0)
            for n in (5,10,15,20):
                g=walk(d,a,t["rv"+str(n)]).assign(horizon=n,scenario=sc,fee_bp=fee)
                g=g.merge(a[["base","order_date","stock","days","roll","buy","y","paired","terminal","high"]],
                          on="base",validate="1:1")
                q=g[g.forecast]
                check=old[(old.scenario==sc)&(old.stage==st)&(old.horizon==n)&old.forecast]
                assert len(g)==134 and len(q)==16-len(omit)
                if sc in ('base','oct','fee0','fee2','fee5'):
                    for k in ("expiry","direction","high","paired"):
                        assert q[k].tolist()==check[k].tolist()
                    for k in ("p0","upper","l0","other","p12","lo_rv","hi_rv","y","buy","roll"):
                        np.testing.assert_allclose(q[k],check[k],rtol=0,atol=1e-8)
                g=g.assign(mom5=t.mom5,mom20=t.mom20,mom60=t.mom60,rv60=t.rv60,log60=np.log(t.rv60),
                           logh=np.log(g.rv_input),loglag=np.log(t["lag"+str(n)]),ratio=np.log(t.rv20/t.rv60),
                           years=(pd.to_datetime(t.signal)-pd.Timestamp("2015-08-13")).dt.days/365.25,
                           low=g.direction.eq("below"),cold=g.direction.eq("unseeded"))
                yield g


def estimate(x,o,y,pen):
    """Newton steps for a convex penalized log likelihood."""
    b=np.zeros(x.shape[1])
    for _ in range(60):
        p=expit(o+x@b)
        score=x.T@(p-y)+pen*b
        if max(abs(score))<1e-10:
            return b
        info=x.T@((p*(1-p))[:,None]*x)+np.diag(pen)
        b-=np.linalg.solve(info,score)
    raise ArithmeticError("logit convergence")


def probs(g,spec):
    a=g[g.ready&~g.omitted].reset_index(drop=True)
    fields=SPECS[spec]
    cont=a[fields].to_numpy(float)
    assert np.isfinite(cont).all()
    z=logit(a.p0.to_numpy())
    y=a.high.to_numpy(float)
    binary=a[["cold","low"]].to_numpy(float)
    records=[]
    for i in np.flatnonzero(a.forecast):
        u=a.iloc[i]
        past=np.arange(i)
        assert len(past)==u.n_prior and a.expiry.iloc[i-1]<u.signal
        if spec=="seeded":
            past=past[binary[past,0]==0]
        sd=cont[past].std(0)
        pos=np.r_[past,i]
        vals=((cont[pos]-cont[past].mean(0))/np.where(sd>1e-10,sd,np.inf)).clip(-3,3)
        x=np.c_[np.ones(len(pos)),vals,binary[pos]]
        pen=np.ones(x.shape[1])
        pen[0]=4
        c=estimate(x[:-1,:-1],z[past],y[past],pen[:-1])
        coeff={"control":np.r_[c,0.]}
        for name,k in [("plus",1.),("strong",.25),("weak",4.)]:
            pen[-1]=k
            coeff[name]=estimate(x[:-1],z[past],y[past],pen)
        coeff["down"]=coeff["plus"] if coeff["plus"][-1]<=0 else coeff["control"]
        ctrl=expit(z[i]+x[-1]@coeff["control"])
        fixed={"r010":u.p0,"r015_asym":u.prob_asym,"r015_strong":u.prob_strong}
        for model in NAMES if spec=="main" else NAMES[:2]:
            if model in fixed:
                p=fixed[model]
                beta,off,on=np.nan,np.nan,np.nan
            else:
                b=coeff[model]
                beta=b[-1]
                eta=z[i]+x[-1,:-1]@b[:-1]
                off,on=expit(eta),expit(eta+beta)
                p=on if u.low else off
            records.append(dict(expiry=u.expiry,spec=spec,model=model,n_train=len(past),
                   n_train_low=int(binary[past,1].sum()),p=p,ctrl=ctrl,delta=p-ctrl,beta=beta,
                   p_if_low=on,p_if_rest=off,isolated=on-off))
    return pd.DataFrame(records)


def forecasts(g):
    q=g[g.forecast]
    cols=[*KEY,"fee_bp","base","expiry","signal","order_date","rv_input","direction","lo_rv","hi_rv",
          "n_range","n_prior","last_expiry","mom20","rv60","p0","other","l0","cutoff",
          "upper","terminal","paired","high","y","low"]
    specs=SPECS if g.scenario.iat[0] in ["base","oct"] else ["main"]
    a=pd.concat([probs(g,s) for s in specs],ignore_index=True).merge(q[cols],on="expiry",validate="m:1")
    assert a.p.between(0,1,inclusive="neither").all() and (a.l0>0).all()
    a["ev"]=(1-a.p)*a.other-a.p*a.l0
    a["call"]=a.ev>0
    np.testing.assert_array_equal(a.call,a.p<a.cutoff)
    a["filled"]=a.call&a.paired
    a["gain_bp"]=a.call*a.y
    a["brier"]=(a.p-a.high.astype(float))**2
    a["logloss"]=-np.log(np.where(a.high,a.p,1-a.p))
    return a


def main(out):
    c=pd.concat(calendar(*inputs(out)),ignore_index=True)
    a=pd.concat([forecasts(g) for _,g in c.groupby(KEY,sort=False)],ignore_index=True)
    assert not c.duplicated(KEY+["expiry"]).any()
    assert not a.duplicated(KEY+["expiry","spec","model"]).any()
    save(c,out,"cycles")
    save(a,out,"predictions")
    print("R015 matched",len(c),len(a))
    print(a.query("scenario=='base' and stage=='E' and horizon==15 and model=='plus' and spec=='main'")[
        ["expiry","direction","mom20","rv60","beta","p0","ctrl","p","cutoff","high","gain_bp"]].round(4).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
