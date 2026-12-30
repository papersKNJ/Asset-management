"""R010. Estimate the signal-time payoff window, its mass and both loss tails."""
from pathlib import Path
import argparse
import math
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import ndtr
from .r001 import sha
from .r002 import save


def inputs(out):
    hashes=[]
    def read(run,name):
        root=Path("runs")/f"R{run:03d}"
        known={key:h for h,key in (s.split(maxsplit=1) for s in (root/"manifest.sha256").read_text().splitlines())}
        path=root/(name+".csv")
        assert sha(path)==known[path.as_posix()]
        hashes.append(sha(path)+"  "+path.as_posix())
        return pd.read_csv(path)
    a=read(9,"paths")
    daily=read(2,"daily").query("m==5").set_index("date")
    risk=read(6,"unit_risk").set_index("date")
    legs=read(1,"legs").query("m in [5,8]")
    c=read(7,"cycles")
    compare=read(9,"policies")
    ref=read(9,"payoff")
    fee_ref=read(7,"scenario_cycles").query("scenario=='fee_bp'")
    (out/"inputs.sha256").write_text("\n".join(hashes)+"\n",encoding="utf8")
    assert len(a)==134 and a.base.is_unique and a.expiry.tolist()[:-1]==a.base.tolist()[1:]
    t=a[["base","expiry","signal","ready","hit","status"]].copy()
    t["B"]=a.base.map(daily.spot)
    t["S"]=a.signal.map(daily.spot)
    t["r"]=a.signal.map(daily.rate)
    t["f"]=a.signal.map(risk.keep).where(t.ready)
    t["T"]=(pd.to_datetime(a.expiry)-pd.to_datetime(a.signal)).dt.days/365
    logsd=np.log(daily.spot).diff().rolling(20).std()
    t["v_rv"]=a.signal.map(logsd)*np.sqrt(252*t["T"])
    for m,j,tag in [(5,1,"k1"),(5,2,"k2"),(8,1,"k3"),(8,2,"k4")]:
        u=legs[(legs.m==m)&(legs.leg==j)].set_index("date")
        assert u.index.is_unique and a.signal[t.ready].map(u.trade_ok).eq(True).all()
        for field,suffix in [("k",""),("close","_px"),("iv","_iv")]:
            t[tag+suffix]=a.signal.map(u[field])
    t["v"]=(t.k1_iv+t.k2_iv)/200*np.sqrt(t["T"])
    t["P5"]=(t.k1_px+t.k2_px)/2
    t["P8"]=(t.k3_px+t.k4_px)/2
    t["unit"]=1e4*t.S*t.v/t.B
    ok=t.ready
    assert ok.sum()==24 and t.hit.sum()==31
    assert t.loc[ok,"f"].between(0.,1.,inclusive="neither").all()
    assert t[ok].notna().all().all()
    assert np.all(np.diff(t.loc[ok,["k1","k2","k3","k4"]].to_numpy(),axis=1)>0)
    np.testing.assert_allclose(100*t.v,a.v_pct,atol=1e-9,rtol=0,equal_nan=True)
    # Only the realized outcome table contains future prices, fills, or prior study choices.
    realized={}
    for stage,u in c.groupby("stage"):
        d=u[["base","expiry","order_date","stock","days","paired","roll","buy","y","cash_bp","settle_bp","r_cost","b_cost"]].reset_index(drop=True)
        assert d.base.equals(t.base) and u.ready.tolist()==ok.tolist()
        assert u.fill_r.equals(u.fill_b)
        d["terminal"]=d.expiry.map(daily.spot)
        d["z_end"]=(d.terminal/t.S-1)/t.v
        np.testing.assert_allclose(d.z_end,a.z_end,atol=1e-10,rtol=0,equal_nan=True)
        d["r009"]=d.base.map(compare[compare.stage==stage].set_index("base").call_full)
        x=ref[ref.stage==stage].set_index("base")
        d["actual_low"]=d.base.map(x.lower_pt)
        d["actual_high"]=d.base.map(x.upper_pt)
        np.testing.assert_allclose(t.loc[ok,"f"],u.loc[u.ready,"keep"],atol=1e-12,rtol=0)
        for level in (0,2,5):
            y=fee_ref[(fee_ref.stage==stage)&(fee_ref.key==str(level))].set_index("base")
            np.testing.assert_allclose(d.y-(level-1)*(d.r_cost-d.b_cost),d.base.map(y.y),atol=1e-8,rtol=0)
        realized[stage]=d
    return t,realized


def mark(u,fee=1.):
    return (u.P8-u.f*u.P5-(1+u.f)*fee*1e-4*u.S)*math.exp(u.r*u.T)*1e4/u.B


def gap(u,cash,s):
    return cash+5000/u.B*(u.f*(np.maximum(s-u.k1,0.)+np.maximum(s-u.k2,0.))
                             -np.maximum(s-u.k3,0.)-np.maximum(s-u.k4,0.))


def window(u,cash):
    """Break-even roots including the possible no-trade and zero-lower-bound cases."""
    knots=[0.,u.k1,u.k2,u.k3,u.k4]
    y=gap(u,cash,np.array(knots))
    peak=knots[int(np.argmax(y))]
    if max(y)<=0:
        return peak,peak,float(max(y))
    lo=0. if cash>0 else np.nan
    hi=np.nan
    for l,r,a,b in zip(knots,knots[1:],y,y[1:]):
        if a<=0<b:
            lo=l-a*(r-l)/(b-a)
        if a>0>=b:
            hi=l-a*(r-l)/(b-a)
    if y[-1]>0:
        hi=u.k4+y[-1]*u.B/1e4/(1-u.f)
    assert 0<=lo<hi
    return float(lo),float(hi),float(max(y))


def distribution(u,cash,history,prior=8,kind="mix"):
    """Return probabilities and signed unconditional bp by region, plus conditional means."""
    lo,hi,peak=window(u,cash)
    std=u.v_rv if kind=="rv" else u.v
    assert std>0
    # Lognormal with mean S. Closed-form truncated first moment.
    def tails(x):
        if x<=0:
            return 1.,u.S
        t=math.log(u.S/x)/std-.5*std
        return ndtr(t),u.S*ndtr(t+std)
    def survival(x):
        p,_=tails(x)
        val=cash*p
        for k,coef in ((u.k1,u.f),(u.k2,u.f),(u.k3,-1.),(u.k4,-1.)):
            n,s=tails(max(x,k))
            val+=5000/u.B*coef*(s-k*n)
        return np.array([p,val])
    total=survival(0.)
    bot=survival(lo)
    top=survival(hi)
    g=np.stack([total-bot,bot-top,top])
    sample=u.S*(1+u.v*np.asarray(history,float))
    if kind in ("iv","rv"):
        sample=sample[:0]
    if kind=="emp" and len(sample):
        prior=0.
    assert (sample>0).all()
    y=gap(u,cash,sample)
    group=np.where(sample<=lo,0,np.where(sample>=hi,2,1))
    observed=np.stack([np.bincount(group,minlength=3),np.bincount(group,weights=y,minlength=3)],axis=1)
    n=len(sample)
    m=(g*prior+observed)/(prior+n)
    assert abs(m[:,0].sum()-1)<1e-11 and m[:,0].min()>-1e-12
    assert m[0,1]<1e-8 and m[1,1]>-1e-8 and m[2,1]<1e-8
    ev=m[:,1].sum()
    assert abs(ev-(total[1]*prior+y.sum())/(prior+n))<1e-8
    result=dict(lower=lo,upper=hi,lower_z=(lo/u.S-1)/u.v,upper_z=(hi/u.S-1)/u.v,
                empty=peak<=0,peak_bp=peak,prior_weight=prior/(prior+n),ev=ev,expected_settle=ev-cash)
    for name,(p,bp) in zip(("low","in","high"),m):
        result["p_"+name]=p
        result["bp_"+name]=bp
        result["conditional_"+name]=bp/p if p>1e-12 else np.nan
    outside=m[0,0]+m[2,0]
    result["loss_out"]=-(m[0,1]+m[2,1])/outside if outside>1e-12 else np.nan
    return result


def estimate(u,prev_z,resids,wins,fee=1.,kind="mix",prior=8,adjust=True):
    proxy=mark(u,fee)
    adj=u.unit*sum(resids)/(len(resids)+8) if adjust else 0.
    cash=proxy+adj
    stats=distribution(u,cash,prev_z,prior,kind)
    return dict(proxy=proxy,adjustment=adj,cash_hat=cash,n_pairs=len(resids),
                historical_p=(wins+1)/(len(resids)+2),**stats)


def walk(t,obs,stage,fee=1.,warm=8,pool="ready",omit=(),**kw):
    """obs is accessed at i only after locking i's estimate and decisions."""
    prev_z=[]
    errors=[]
    ready=0
    wins=0
    last=None
    rows=[]
    for u in t.itertuples():
        excluded=u.expiry in omit
        valid=u.ready and not excluded
        eligible=valid and ready>=warm
        rec=dict(stage=stage,base=u.base,n_ready=ready,n_z=len(prev_z),last_expiry=last,
                 omitted=excluded,forecast=eligible,call_ev=False,call_p=False,call_roll=valid,call_buy=False)
        if valid:
            assert last is None or last<u.signal
            stats=estimate(u,prev_z,errors,wins,fee=fee,**kw)
            rec.update(stats)
            rec.update(call_ev=eligible and stats["ev"]>0,call_p=eligible and stats["p_in"]>.5)
        rows.append(rec)
        # Post-settlement update, never access an omitted outcome.
        if not excluded and getattr(u,pool):
            prev_z.append(obs.z_end.iat[u.Index])
            last=u.expiry
        if valid:
            ready+=1
            if obs.paired.iat[u.Index]:
                cash=obs.cash_bp.iat[u.Index]-(fee-1)*(obs.r_cost.iat[u.Index]-obs.b_cost.iat[u.Index])
                errors.append((cash-rec["proxy"])/u.unit)
                wins+=int(cash+obs.settle_bp.iat[u.Index]>0)
    return pd.DataFrame(rows)


def evaluate(t,obs,w,fee=1.):
    d=t.merge(w,on="base",validate="1:1").merge(obs,on=["base","expiry"],validate="1:1")
    d["cash_bp"]-=(fee-1)*(d.r_cost-d.b_cost)
    d["y"]=d.cash_bp+d.settle_bp
    fitted=d.ready&~d.omitted
    paired=fitted&d.paired
    d["inside"]=((d.terminal>d.lower)&(d.terminal<d.upper)).where(fitted)
    d["where"]=np.select([~fitted,d.terminal<=d.lower,d.terminal>=d.upper],
                         ["none","low","high"],default="in")
    d["pred_at_terminal"]=np.nan
    for u in d[fitted].itertuples():
        d.at[u.Index,"pred_at_terminal"]=gap(u,u.cash_hat,u.terminal)
    d["cash_error"]=(d.cash_bp-d.cash_hat).where(paired)
    d["settle_error"]=(d.settle_bp-d.expected_settle).where(paired)
    d["win"]=d.y.gt(0).where(paired)
    d["call_r009"]=d.r009&~d.omitted
    d["call_best"]=paired&d.y.gt(0)
    d["test"]=d.forecast&d.paired
    np.testing.assert_allclose(d.loc[paired,"pred_at_terminal"]+d.loc[paired,"cash_error"],
                               d.loc[paired,"y"],atol=1e-8,rtol=0)
    if fee==1.:
        for name,actual in [("lower","actual_low"),("upper","actual_high")]:
            d[name+"_err_v"]=((d[name]-d[actual])/(d.S*d.v)).where(paired & ~d["empty"].eq(True))
        np.testing.assert_allclose(1e4*(d.roll-d.buy),d.y,atol=1e-8,rtol=0)
    return d


def main(out,small):
    t,obs=inputs(out)
    if small:
        row=next(t[t.ready].itertuples())
        r=estimate(row,[],[],0)
        assert row.signal=="2016-03-03"
        np.testing.assert_allclose([r["cash_hat"],r["lower"],r["upper"],gap(row,r["cash_hat"],241.43)],
              [-8.94538766303,239.231964749,245.014109676,18.738361618],atol=1e-8,rtol=0)
        print(r)
        return
    save(t,out,"signals")
    for stage,o in obs.items():
        save(o,out,"outcomes_"+stage)
    preds=[]
    detail=[]
    for stage,o in obs.items():
        w=walk(t,o,stage)
        preds.append(w)
        detail.append(evaluate(t,o,w))
    p=pd.concat(preds,ignore_index=True)
    a=pd.concat(detail,ignore_index=True)
    save(p,out,"predictions")
    save(a,out,"cycles")
    save(a[a.ready],out,"windows")
    print(a[a.forecast].groupby("stage")[["forecast","paired","call_ev","call_p"]].sum())
    print(a[a.forecast].groupby("stage")[["ev","p_in","lower_z","upper_z"]].agg(["min","max"]).round(3))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    main(args.out,args.small)
