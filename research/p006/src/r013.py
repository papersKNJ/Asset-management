"""R013: shrink or replace upper-breach severity with the same signal's R010 estimate."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .r001 import sha
from .r002 import save
from .r012 import AUG,build,inputs as old_inputs

MAY="2026-05-14"
OMIT={"aug":(AUG,), "may":(MAY,), "both":(AUG,MAY)}
SPECS={"base":(1,()),**{k:(1,v) for k,v in OMIT.items()},**{"fee"+str(f):(f,()) for f in (0,2,5)}}
FEATURES=("skew","mom","rv_input")
SOURCES=("linear","positive")
MIX={"original":0.,"mix25":.25,"mix50":.5,"mix75":.75,"anchor":1.}
RULES=(*MIX,"outside","rv_only","combined","r010")
KEY=["scenario","stage","horizon"]


def inputs(out):
    t,o,ref,_,_=old_inputs(out)
    def read(run,file):
        root=Path("runs")/f"R{run:03d}"
        f=root/(file+".csv")
        known={k:h for h,k in (line.split(maxsplit=1) for line in (root/"manifest.sha256").read_text().splitlines())}
        assert sha(f)==known[f.as_posix()]
        with (out/"inputs.sha256").open("a",encoding="utf-8",newline="\n") as h:
            h.write(sha(f)+"  "+f.as_posix()+"\n")
        return pd.read_csv(f)
    prior={name:read(12,file) for name,file in [("base","cycles"),("aug","refit")]}
    fees=read(6,"scenario_cycles").query("screen=='base' and carry=='base'")
    return t,o,ref,prior,fees


def bounds(g):
    """Define marginal support only on completed outcomes used by the severity fit."""
    rows=[]
    for i in np.flatnonzero(g.forecast):
        s=g.iloc[i]
        history=g.iloc[:i]
        h=history[history.ready&~history.omitted&history.observed&(history.expiry<s.signal)]
        assert len(h)==s.n_severe and (len(h)==0 or h.expiry.max()==s.last_severe)
        item={"pos":i,"train_dates":"|".join(h.expiry)}
        for field,key in zip(FEATURES,("skew","mom","rv")):
            l,r=h[field].min(),h[field].max()
            item["lo_"+key]=l
            item["hi_"+key]=r
            item["out_"+key]=int(not len(h) or not l<=s[field]<=r)
        item["out_n"]=sum(item["out_"+k] for k in ("skew","mom","rv"))
        rows.append(item)
    return g.join(pd.DataFrame(rows).set_index("pos"))


def predict(q,source,rule):
    x=q["L_"+source].to_numpy()
    anchor=q.l0.to_numpy()
    outside=q.out_n.to_numpy()>0
    if rule in MIX:
        w=np.full(len(q),MIX[rule])
    elif rule=="r010":
        w=np.ones(len(q))
    elif rule=="rv_only":
        w=(q.out_rv.to_numpy()>0).astype(float)
    else:
        assert rule in ("combined","outside")
        w=np.where(outside,1.,.5 if rule=="combined" else 0.)
    p=q["p0" if rule=="r010" else "p"].to_numpy()
    loss=x*(1-w)+anchor*w
    ev=(1-p)*q.other.to_numpy()-p*loss
    assert np.isfinite(ev).all() and (loss>=0).all()
    return w,p,loss,ev,ev>0


def decisions(g):
    q=g.loc[g.forecast].copy()
    cols=["scenario","stage","horizon","base","expiry","signal","out_n","out_rv","paired",
          "high","test_loss","loss","y","other","l0","break_even_loss","p0"]
    parts=[]
    for src in SOURCES:
        x=q["L_"+src].to_numpy()
        h=q.l0.to_numpy()-x
        cross=np.divide(q.break_even_loss.to_numpy()-x,h,out=np.full(len(q),np.nan),where=h!=0)
        for rule in RULES:
            w,p,L,ev,call=predict(q,src,rule)
            part=q[cols].assign(source=src,rule=rule,weight=w,p=p,start=x,L=L,ev=ev,call=call,
                    threshold=(1-p)*q.other.to_numpy()/p,lambda_cross=cross,
                    gain_bp=call*q.y.to_numpy(),ae=abs(L-q.loss.to_numpy()),
                    ae_start=abs(x-q.loss.to_numpy()),tail_ae=abs(p*L-q.tail_loss.to_numpy()))
            if rule=="original":
                np.testing.assert_array_equal(call,q["call_"+src])
            parts.append(part)
    return pd.concat(parts,ignore_index=True)


def ledger(t,o,ref,prior,fees,scenario):
    fee,skip=SPECS[scenario]
    for g in build(t,o,ref,fee=fee,omit=skip):
        st,n=g.stage.iat[0],g.horizon.iat[0]
        assert g.expiry.is_unique and len(g)==134 and g.forecast.sum()==16-len(skip)
        if scenario in prior:
            old=prior[scenario].query("stage==@st and horizon==@n")
            assert old.expiry.tolist()==g.expiry.tolist()
            for k in ["p","l0","upper","other","L_linear","L_positive","loss","n_severe","y"]:
                np.testing.assert_allclose(g[k],old[k],atol=1e-8,rtol=0,equal_nan=True)
        f=fees.query("stage==@st and fee_bp==@fee").sort_values("base").reset_index(drop=True)
        assert g.base.equals(f.base)
        for c,k in [("roll","roll5"),("buy","prior")]:
            returns=f[k].where(g.ready,f.H)
            if fee==1:
                np.testing.assert_allclose(returns,g[c],atol=1e-10,rtol=0)
            g[c]=returns
        np.testing.assert_allclose(1e4*(g.roll-g.buy),g.y,atol=1e-8,rtol=0)
        assert (g.paired==(g.ready&f.executed&f.prior_done)).all()
        g["order_date"]=f.order_date
        g["scenario"]=scenario
        g["fee_bp"]=fee
        g=bounds(g)
        yield g


def small():
    q=pd.DataFrame(dict(L_linear=[0.,60.,90.],l0=[100.,80.,100.],out_n=[1,0,1],
                        out_rv=[0,0,1],p=[.25]*3,p0=[.3]*3,other=[20.]*3))
    for k,expected in [("original",[0,60,90]),("mix50",[50,70,95]),("outside",[100,60,100]),
                       ("rv_only",[0,60,100]),("combined",[100,70,100])]:
        _,_,loss,ev,call=predict(q,"linear",k)
        np.testing.assert_allclose(loss,expected)
        np.testing.assert_allclose(ev,15.-np.asarray(expected)/4)
        np.testing.assert_array_equal(call,np.asarray(expected)<60)
    print("PASS synthetic: loss threshold 60 bp, tie buys back, outside vs RV-only.")


def main(out):
    sources=inputs(out)
    calendars=[]
    forecasts=[]
    for scenario in SPECS:
        for g in ledger(*sources,scenario):
            calendars.append(g)
            forecasts.append(decisions(g))
    c=pd.concat(calendars,ignore_index=True)
    a=pd.concat(forecasts,ignore_index=True)
    assert not c.duplicated(KEY+["expiry"]).any()
    assert not a.duplicated(KEY+["expiry","source","rule"]).any()
    save(c,out,"cycles")
    save(a,out,"predictions")
    print(c.groupby(KEY[:2]).agg(calendar=("base","size"),eval_n=("forecast","sum"),loss_n=("test_loss","sum")))
    print("R012 base & Aug refit matched.",len(c),len(a))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    if args.small:
        small()
    else:
        main(args.out)
