"""R017 signal-time conditional lower risk with R016 upper probabilities."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from .r001 import sha
from .r002 import save
from .r010 import walk as walk10
from .r011 import fit
from .r015 import walk as walk15
from .r016 import inputs as inputs16,probs

SEP,DEC="2024-09-12","2024-12-12"
DROP={"sep":(SEP,),"dec":(DEC,),"both":(SEP,DEC)}
SCENARIOS={"base":(1,()),**{k:(1,d) for k,d in DROP.items()},
           **{tag+"fee"+str(f):(f,DROP["both"] if tag else ()) for f in (0,2,5) for tag in ("","both_")}}
KEY=["scenario","stage"]
MAIN=["mom20","log60"]
SPECS={"main":(MAIN,1.),"level":([],1.),"fast":(["mom5","log60"],1.),
       "slow":(["mom60","log60"],1.),"rv":(MAIN+["log15"],1.),
       "strong":(MAIN,.25),"weak":(MAIN,4.)}
MODELS=["r010","upper","prob","loss","joint","orig_upper"]+list(SPECS)[1:]


def inputs(out):
    t,ref,obs,fees,_=inputs16(out)
    f=Path("runs/R016/predictions.csv")
    h=sha(f)
    assert h+"  "+f.as_posix() in (f.parent/"manifest.sha256").read_text().splitlines()
    with (out/"inputs.sha256").open("a",encoding="utf8",newline="\n") as fp:
        fp.write(h+"  "+f.as_posix()+"\n")
    old=pd.read_csv(f).query("horizon==15 and spec=='main' and model=='plus'")
    return t,ref,obs,fees,old


def build(t,ref,obs,fees,old,sc,st):
    fee,omit=SCENARIOS[sc]
    o=obs[st]
    q=walk10(t,o,st,fee=fee,omit=omit)
    if sc=="base":
        for k in ["lower","upper","ev","p_low","p_in","p_high","conditional_low","conditional_in","conditional_high"]:
            np.testing.assert_allclose(q[k],ref[st][k],atol=1e-8,rtol=0)
    ok=t.ready&~q.omitted
    assert not q.loc[ok,"empty"].eq(True).any()
    d=t[["base","expiry","signal","ready","mom","skew"]].copy()
    d=d.assign(stage=st,forecast=q.forecast,omitted=q.omitted,upper=q.upper,p0=q.p_high,
               other=(q.bp_low+q.bp_in)/(1-q.p_high),l0=-q.conditional_high)
    u=fees.query("stage==@st and fee_bp==@fee").sort_values("base").reset_index(drop=True)
    assert u.base.equals(t.base) and o.base.equals(t.base)
    a=o[["base","order_date","stock","paired","terminal","settle_bp"]].copy()
    a["buy"]=u.prior.where(t.ready,u.H)
    a["roll"]=u.roll5.where(t.ready,u.H)
    a["cash_bp"]=o.cash_bp-(fee-1)*(o.r_cost-o.b_cost)
    a["y"]=a.cash_bp+a.settle_bp
    np.testing.assert_allclose((a.roll-a.buy)*1e4,a.y,atol=1e-8,rtol=0)
    a["high"]=(o.terminal>q.upper)&ok
    a["under"]=(o.terminal<q.lower)&ok
    a["inside"]=ok&~a.high&~a.under
    a["loss_obs"]=a.under&a.paired
    a["loss_bp"]=(-a.y).clip(lower=0).where(a.loss_obs)
    g=walk15(d,a,t.rv15).assign(scenario=sc,fee_bp=fee,lower=q.lower,lo0=-q.conditional_low,
        G=q.conditional_in,p_low0=q.p_low,q0=q.p_low/(1-q.p_high),ev0=q.ev,cash_hat=q.cash_hat,
        mom5=t.mom5,mom20=t.mom20,mom60=t.mom60,log60=np.log(t.rv60),rv60=t.rv60,log15=np.log(t.rv15))
    g=g.merge(a,on="base",validate="1:1")
    g["cold"]=g.direction.eq("unseeded")
    g["low"]=g.direction.eq("below")
    g["valid"]=ok
    assert (g.loc[ok,["lo0","G","l0","q0","p0"]].to_numpy()>0).all()
    p=probs(g,"main").query("model=='plus'").set_index("expiry")
    g["h"]=g.expiry.map(p.p)
    if sc=="base" or sc.startswith("fee"):
        check=old[(old.scenario==sc)&(old.stage==st)]
        r=g[g.forecast]
        assert check.expiry.tolist()==r.expiry.tolist()
        for k,j in [("h","p"),("upper","upper"),("l0","l0"),("other","other"),("y","y")]:
            np.testing.assert_allclose(r[k],check[j],rtol=0,atol=1e-8)
    assert g.forecast.sum()==16-len(omit)
    return g


def severity(x,now,ratio,penalty):
    """Shrink the conditional loss ratio to one using log-link quasi-likelihood."""
    n,k=x.shape
    if n==0:
        return 1.
    mu,sd=x.mean(0),x.std(0)
    values=np.vstack((x,now))
    z=((values-mu)/np.where(sd>1e-10,sd,np.inf)).clip(-3,3)
    X=np.c_[np.ones(n+1),z]
    pen=np.r_[4.,np.full(k,n)]*penalty
    def obj(b):
        v=X[:-1]@b
        r=np.exp(v)
        return (r-ratio*v).sum()+.5*pen@(b*b),X[:-1].T@(r-ratio)+pen*b
    sol=minimize(obj,np.zeros(k+1),method="BFGS",jac=True,options={"gtol":1e-11})
    assert max(abs(sol.jac))<1e-6
    return np.exp(X[-1]@sol.x)


def train(g):
    a=g[g.valid].reset_index(drop=True)
    v={s:a[fields].to_numpy() for s,(fields,_) in SPECS.items()}
    records=[]
    for i in np.flatnonzero(a.forecast):
        prior=a.iloc[:i]
        now=a.iloc[i]
        assert prior.expiry.max()<now.signal and len(prior)==now.n_prior
        mid=prior[~prior.high]
        loss=prior[prior.loss_obs]
        row=dict(expiry=now.expiry,n_cond=len(mid),n_loss=len(loss),
                 cond_dates="|".join(mid.expiry),loss_dates="|".join(loss.expiry))
        assert len(mid) and (loss.lo0>0).all()
        for spec,(_,strength) in SPECS.items():
            X=v[spec]
            b,_=fit(X[mid.index],X[i],mid.under.to_numpy(float),logit(mid.q0.to_numpy()),penalty=strength)
            row["q_"+spec]=expit(logit(now.q0)+b)
            factor=severity(X[loss.index],X[i],(loss.loss_bp/loss.lo0).to_numpy(),strength)
            row["loss_"+spec]=now.lo0*factor
        records.append(row)
    return pd.DataFrame(records)


def forecasts(g):
    r=g[g.forecast].copy()
    rows=[]
    for m in MODELS:
        spec=m if m in SPECS else "main"
        h=r.p0 if m in ("r010","orig_upper") else r.h
        q=r.q0 if m in ("r010","upper","loss") else r["q_"+spec]
        l=r.lo0 if m in ("r010","upper","prob") else r["loss_"+spec]
        p=(1-h)*q
        inside=(1-h)*(1-q)
        ev=inside*r.G-p*l-h*r.l0
        if m=="r010":
            np.testing.assert_allclose(ev,r.ev0,atol=1e-8,rtol=0)
        if m=="upper":
            np.testing.assert_allclose(ev,(1-h)*r.other-h*r.l0,atol=1e-8,rtol=0)
        assert p.between(0,1,inclusive="neither").all() and (l>0).all()
        k=[*KEY,"fee_bp","base","expiry","signal","order_date","n_prior","n_cond","n_loss",
           "mom20","rv60","rv_input","direction","lower","upper","p0","p_low0","q0","lo0","G","l0"]
        z=r[k].assign(model=m,p_high=h,p_low=p,p_in=inside,q=q,L=l,
            low_cost=p*l,high_cost=h*r.l0,inside_gain=inside*r.G,ev=ev,call=ev>0)
        actual=r[["terminal","high","under","inside","paired","loss_obs","loss_bp","y","cash_bp","settle_bp"]]
        z=z.join(actual)
        z["filled"]=z.call&z.paired
        z["gain_bp"]=z.call*z.y
        z["brier"]=(p-z.under.astype(float))**2
        z["logloss"]=-np.log(np.where(z.under,p,1-p))
        z["cond_bs"]=((q-z.under.astype(float))**2).where(~z.high)
        z["brier3"]=z.brier+(h-z.high.astype(float))**2+(inside-z.inside.astype(float))**2
        z["err_bp"]=l-z.loss_bp
        z["tail_err_bp"]=(z.low_cost-z.loss_bp.fillna(0.)).where(z.paired)
        rows.append(z)
    return pd.concat(rows,ignore_index=True)


def small():
    X=np.array([[-1.],[1.]])
    for r in [0.,1.,2.]:
        v=severity(X,np.array([0.]),np.repeat(r,2),1.)
        assert abs(2*(v-r)+4*np.log(v))<1e-7 and v>0
    assert severity(X[:0],X[0],np.array([]),1.)==1.
    # A 20% high mass with q=25% gives 20% low, 60% interior.
    assert abs((1-.2)*(.75*20-.25*10)-.2*50)<1e-10
    print("PASS synthetic prior, severity score, positive scale, break-even")


def main(out):
    args=inputs(out)
    rows=[]
    for sc in SCENARIOS:
        for st in ("E","L"):
            g=build(*args,sc,st)
            rows.append(g.merge(train(g),on="expiry",how="left",validate="1:1"))
    c=pd.concat(rows,ignore_index=True)
    a=pd.concat([forecasts(g) for g in rows],ignore_index=True)
    assert not c.duplicated([*KEY,"expiry"]).any()
    assert not a.duplicated([*KEY,"expiry","model"]).any()
    save(c,out,"cycles")
    save(a,out,"predictions")
    print("R010 and R016 matched",len(c),len(a))
    print(a.query("scenario=='base' and stage=='E' and model=='joint'")[
        ["expiry","n_cond","n_loss","p_low","p_high","L","under","y","ev","gain_bp"]].round(4).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    opt=ap.parse_args()
    small() if opt.small else main(opt.out)
