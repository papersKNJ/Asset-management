"""P006 R007. Signal-time state, action returns, and expanding-window forecasts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from .r001 import sha
from .r002 import save

BASE=Path("runs/R006")
F=["iv","dte","delta","gamma"]
AUX=["iv_spread","gamma_gap"]
FILES=["cycles","scenario_cycles","exposures","unit_risk"]


def inputs(out):
    orig={k:h for h,k in (line.split(maxsplit=1) for line in (BASE/"manifest.sha256").read_text().splitlines())}
    used=[]
    tab={}
    for k in FILES:
        fn=BASE/(k+".csv")
        assert orig[fn.as_posix()]==sha(fn)
        tab[k]=pd.read_csv(fn)
        used.append(sha(fn)+"  "+fn.as_posix())
    (out/"inputs.sha256").write_text("\n".join(used)+"\n",encoding="utf8")
    return tab


def ledger(tab,stage,fee=1,update=False):
    if update:
        assert stage=="L"
    q=tab["scenario_cycles"].query("fee_bp==@fee and carry=='base' and screen=='base' and stage==@stage")
    q=q.sort_values("base").reset_index(drop=True)
    z=tab["exposures"].query("stage==@stage and when=='signal'").set_index("base")
    raw=tab["unit_risk"].sort_values("date").set_index("date")
    d=q[["stage","base","entry","expiry","status","scheduled","signal","order_date","stock","H"]].copy()
    d["fee_bp"]=fee
    d["days"]=(pd.to_datetime(d.expiry)-pd.to_datetime(d.base)).dt.days
    assert len(d)==134 and d.base.nunique()==len(d) and list(d.base[1:])==list(d.expiry[:-1])
    sc=d.scheduled
    assert d.loc[sc,"signal"].tolist()==z.loc[d.loc[sc,"base"],"date"].tolist()
    d["keep"]=d.signal.map(raw.keep).where(sc)
    d["ready"]=sc&d.keep.notna()
    d["asof"]=d.signal.where(sc)
    if update:
        # The order day follows this observation. Contract quantity still comes from t.
        d["asof"]=d.signal.map(pd.Series(raw.index,index=raw.index).groupby(raw.base).shift(-2)).where(sc)
    for dst,col in zip(["iv","dte","delta","gamma"],["old_iv","dte","old_cut","old_G"]):
        d[dst]=d["asof"].map(raw[col])
    d["delta"]=100*(1-d.delta)
    d["move_iv"]=d.iv*np.sqrt(d.dte/365)
    d["iv_spread"]=d["asof"].map(raw.new_iv)-d.iv
    d["gamma_gap"]=d["asof"].map(raw.new_G)-d.keep*d.gamma
    d["can_score"]=d.ready & d[F].notna().all(axis=1)
    assert (d.loc[sc,"asof"]<d.loc[sc,"order_date"]).all()
    assert (d.loc[sc,"order_date"]<d.loc[sc,"expiry"]).all()
    if not update:
        for left,right in zip(F+AUX[1:]+["keep"],["old_iv","dte","H_E","H_G","gamma_diff","keep"]):
            np.testing.assert_allclose(d.loc[sc,left],d.loc[sc,"base"].map(z[right]),equal_nan=True,rtol=0,atol=1e-10)
        assert d.ready.equals(d.base.map(z.valid).eq(True))
        assert d.ready.equals(d.can_score)
    # Only below this line do we add trade and settlement observations. No trade-day filter on the decision.
    d["fill_r"]=d.ready & q.executed
    d["fill_b"]=d.ready & q.prior_done
    d["paired"]=d.fill_r & d.fill_b
    d["roll"]=q.roll5.where(d.ready,q.H)
    d["buy"]=q.prior.where(d.ready,q.H)
    d["y"]=1e4*(d.roll-d.buy)
    d["r_cost"]=1e4*q.roll_cost_fv.where(d.fill_r,0.)
    d["b_cost"]=1e4*(q.prior_cost*q.bank_to_end).where(d.fill_b,0.)
    d["r_cash"]=1e4*q.total_debit_fv.where(d.fill_r,0.)
    d["b_cash"]=1e4*q.prior_fv.where(d.fill_b,0.)
    d["cash_bp"]=d.b_cash-d.r_cash
    d["settle_bp"]=1e4*(q.saved.where(d.fill_r,0.)-q.prior_frac.where(d.fill_b,0.)*q.pay5)
    np.testing.assert_allclose(d.y,d.cash_bp+d.settle_bp,rtol=0,atol=1e-8)
    if fee==1:
        orig=tab["cycles"].query("stage==@stage").sort_values("base")
        np.testing.assert_allclose(d[["roll","buy","y"]],orig[["roll5","prior","prior_gap_bp"]],atol=1e-8,rtol=0)
    return d


def standard(x,t):
    mu=x.mean(axis=0)
    sd=x.std(axis=0)
    good=sd>1e-12
    scale=np.where(good,sd,1.)
    return (x-mu)*good/scale,(t-mu)*good/scale,mu,sd


def ridge(x,y,t,lam=1.):
    a,b,mu,sd=standard(x,t)
    w=np.linalg.solve(a.T@a+lam*len(y)*np.eye(a.shape[1]),a.T@(y-y.mean()))
    return y.mean()+b@w,w,mu,sd


def logistic(x,y,t):
    """Bernoulli log loss + intercept pseudo-pair + n/8 times slope norm squared."""
    a,b,_,_=standard(x,t)
    n,k=a.shape
    v=np.zeros((n+2,k+1))
    v[:,0]=1.
    v[:n,1:]=a
    target=np.r_[y>0,0.,1.]
    w=np.zeros(k+1)
    penalty=np.diag(np.r_[0.,np.full(k,n/4)])
    for _ in range(60):
        p=expit(v@w)
        grad=v.T@(p-target)+penalty@w
        if np.max(abs(grad))<1e-10:
            return float(expit(np.r_[1.,b]@w))
        w-=np.linalg.solve(v.T@((p*(1-p))[:,None]*v)+penalty,grad)
    raise ArithmeticError("logit did not converge")


def walk(d,warm=8,lam=1.,detailed=True):
    """At row i current outcome, fill flags and later rows never enter score formation."""
    xx=d[F].to_numpy(float)
    if detailed:
        aug=d[F+AUX].to_numpy(float)
    y=d.y.to_numpy()
    learn=(d.paired & d.can_score & d.y.ne(0)).to_numpy()
    expires=d.expiry.to_numpy()
    records=[]
    for i in np.flatnonzero(d.can_score):
        cut=d["asof"].iat[i]
        idx=np.flatnonzero(learn[:i] & (expires[:i]<cut))
        h=y[idx]
        n=len(idx)
        rec=dict(i=i,n_train=n,last_expiry=expires[idx[-1]] if n else None)
        if n>=warm:
            a,t=xx[idx],xx[i]
            v,w,mu,sd=ridge(a,h,t,lam)
            rec.update(pred=v,mean_past=h.mean(),base_prob=((h>0).sum()+1)/(n+2),
                       prob=logistic(a,h,t))
            if detailed:
                for j,key in enumerate(F):
                    rec["mean_"+key]=mu[j]
                    rec["sd_"+key]=sd[j]
                    rec["w_"+key]=w[j]
                    rec["med_"+key]=np.median(a[:,j])
                    rec["pred_"+key]=ridge(a[:,[j]],h,t[[j]],lam)[0]
                if np.isfinite(aug[np.r_[idx,i]]).all():
                    rec["pred_plus"]=ridge(aug[idx],h,aug[i],lam)[0]
        records.append(rec)
    cols=["pred","mean_past","prob","base_prob"]
    if detailed:
        cols+=[f"pred_{k}" for k in F+["plus"]]
    g=d.copy().reset_index(drop=True)
    if records:
        g=g.join(pd.DataFrame(records).set_index("i"))
    for fld in cols+["n_train","last_expiry"]:
        if fld not in g:
            g[fld]=np.nan
    g["forecast"]=g.pred.notna()
    g["test"]=g.forecast & g.paired & g.y.ne(0)
    g["phase"]=np.select([~g.scheduled,~g.ready,~g.can_score,~g.forecast],
                         ["no_order","no_size","no_features","training"],default="forecast")
    g["action"]=np.select([~g.ready,g.pred.gt(0)],["hold","roll"],default="buy")
    g["filled"]=np.where(g.action=="roll",g.fill_r,g.fill_b)
    g["chosen"]=np.where(g.action=="roll",g.roll,g.buy)
    g["vs_buy_bp"]=1e4*(g.chosen-g.buy)
    g["vs_roll_bp"]=1e4*(g.chosen-g.roll)
    g["error_cost_bp"]=np.maximum(g.roll,g.buy)*1e4-g.chosen*1e4
    return g


def main(out,small=False):
    tab=inputs(out)
    if small:
        z=ledger(tab,"E")
        row=z[z.ready].iloc[0]
        # 2016-03-04. Repurchase P5=2.53. Sell P8=0.375. T settles at 241.43.
        f=row.keep
        diff=1e4/226.7*(f*2.68+(0.375-2.53*f-.0001*239.74*(1+f))*1.000268)
        assert abs(row.y-diff)<.0001 and row.signal=="2016-03-03"
        assert abs(row.y-16.783062)<.00001
        assert walk(z.iloc[:7]).iloc[-1].action=="buy"
        print(row[["base","signal","asof","order_date","iv","dte","delta","gamma","keep","y"]])
        print("one-cycle check",diff)
        return
    base=pd.concat([walk(ledger(tab,k)) for k in ("E","L")],ignore_index=True)
    save(base,out,"cycles")
    save(base[base.scheduled],out,"decisions")
    update=walk(ledger(tab,"L",update=True),detailed=False)
    save(update,out,"updated_L")
    print(base.groupby(["stage","phase"]).size())
    print(base[base.test].groupby("stage")[["y","pred","vs_buy_bp","vs_roll_bp"]].mean())


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    main(args.out,args.small)

