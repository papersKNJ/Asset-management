"""Independent R011 replay. Raw feature reconstruction plus alternative solvers."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit,logit
from .r001 import sha


def model(x,event,obs,p0,l0,e):
    x=np.asarray(x)
    def matrix(ix):
        # Explicit column-specific transformations; fitted to training rows only.
        v=np.vstack([x[ix],x[-1]])
        mu=v[:-1].mean(0)
        std=v[:-1].std(0)
        xst=(v-mu)/np.where(std>1e-10,std,np.inf)
        return np.c_[np.ones(len(v)),np.maximum(-3,np.minimum(3,xst))]
    n=len(event)
    b=matrix(np.arange(n))
    P=np.diag([4,n,n,n])
    def score(w):
        return b[:-1].T@(expit(logit(p0[:-1])+b[:-1]@w)-event)+P@w
    fit=least_squares(score,np.zeros(4),xtol=1e-13,ftol=1e-13,gtol=1e-13)
    assert max(abs(score(fit.x)))<1e-8
    p=expit(logit(p0[-1])+b[-1]@fit.x)
    ix=np.flatnonzero(np.isfinite(obs))
    m=len(ix)
    a=matrix(ix)
    design=np.vstack([a[:-1],np.diag([2,*([m**.5]*3)])])
    target=np.r_[obs[ix]/l0[ix]-1,np.zeros(4)]
    dl=np.linalg.lstsq(design,target,rcond=None)[0]
    v=max(0.,l0[-1]*(1+a[-1]@dl))
    return p,v,(1-p)*e-p*v


def main(root,out):
    ref=Path("runs/R010/verification_inputs.sha256").read_text().splitlines()
    checked=[s for s in ref if "legs.csv" in s or "k200_ohlc" in s]
    for key in ["runs/R007/cycles.csv","runs/R010/decisions.csv"]:
        f=Path(key)
        known={k:h for h,k in (s.split(maxsplit=1) for s in (f.parent/"manifest.sha256").read_text().splitlines())}
        checked.append(known[key]+"  "+key)
    for line in checked:
        h,key=line.split(maxsplit=1)
        assert sha(root/key[2:] if key.startswith("V/") else key)==h
    (out/"verification_inputs.sha256").write_text("\n".join(checked)+"\n",encoding="utf8")
    s=pd.read_parquet(root/"data/interim/k200_ohlc.parquet").close
    legs=pd.read_csv("runs/R001/legs.csv").query("m in [5,8]").sort_values(["date","m","leg"])
    u=pd.read_csv("runs/R007/cycles.csv").set_index(["stage","base"])
    v=pd.read_csv("runs/R010/decisions.csv").set_index(["stage","base"])
    r=pd.read_csv(out/"cycles.csv").set_index(["stage","base"])
    alt=pd.read_csv(out/"sensitivity_predictions.csv").query("key=='rv10'").set_index(["stage","base"])
    errors={k:[] for k in ("features","probability","conditional_bp","ev_bp","Y_bp","RV10_ev_bp")}
    for st in ("E","L"):
        data=[]
        P,L,H,obs=[],[],[],[]
        ledger=np.zeros(134)
        extra=np.zeros(134)
        cases=0
        for j,(base,g) in enumerate(legs.groupby("base")):
            key=st,base
            old=u.loc[key]
            original=v.loc[key]
            new=r.loc[key]
            np.testing.assert_equal(old.ready,new.ready)
            actual=1e4*(old.roll-old.buy)
            errors["Y_bp"].append(abs(new.y-actual))
            if not old.ready:
                assert not new.call_full
                continue
            k=g[g.step==0].k.iloc[:2].mean()
            t=next(d for d in s.loc[base:old.expiry].iloc[1:-1].index if s.at[d]>=k)
            day=t.strftime("%Y-%m-%d")
            assert day==old.signal==new.signal
            legs_t=g[g.date==day]
            iv=legs_t.iv.to_numpy()
            strike=legs_t.k.to_numpy()
            sl=(iv[2:].sum()-iv[:2].sum())/(200*(np.log(strike[2:].mean())-np.log(strike[:2].mean())))
            px=s.loc[:t].tail(21).to_numpy()
            ret=np.log(px[1:]/px[:-1])
            a=[sl,100*np.log(px[-1]/px[-6]),ret.std(ddof=1)*100*np.sqrt(252),ret[-10:].std(ddof=1)*100*np.sqrt(252)]
            errors["features"].extend(np.abs(np.array(a)-new[["skew","mom","rv","rv10"]].to_numpy(float)))
            data.append(a)
            P.append(original.p_high)
            L.append(-original.conditional_high)
            if len(H)>=8:
                prior=original.p_low*original.conditional_low+original.p_in*original.conditional_in
                other=prior/(original.p_in+original.p_low)
                args=(np.array(H,dtype=float),np.array(obs),np.array(P),np.array(L),other)
                p,l,ev=model(np.array(data)[:,[0,1,2]],*args)
                _,_,val=model(np.array(data)[:,[0,1,3]],*args)
                errors["probability"].append(abs(p-new.p_full))
                errors["conditional_bp"].append(abs(l-new.L_full))
                errors["ev_bp"].append(abs(ev-new.ev_full))
                errors["RV10_ev_bp"].append(abs(val-alt.at[key,"ev_full"]))
                assert new.call_full==(ev>0)
                ledger[j]=actual*(ev>0)
                extra[j]=actual*(val>0)
            event=s.at[old.expiry]>original.upper
            assert event==new.high and old.paired==new.paired
            if event and old.paired and len(H)>=8:
                cases+=1
            H.append(event)
            obs.append(max(0.,-actual) if event and old.paired else np.nan)
        print(st,"calendar, ready, evaluation events, severity cases:",j+1,len(H),sum(H[8:]),cases)
        assert (j+1,len(H),sum(H[8:]),cases)==(134,24,5,4 if st=="E" else 5)
        print(st,"mean gain main, RV10:",ledger.mean(),extra.mean())
        assert abs(ledger.mean()-r.loc[st].gain_full.mean())<1e-9
        assert abs(extra.mean()-(alt.loc[st].call_full*alt.loc[st].y).sum()/134)<1e-9
    for key,e in errors.items():
        print(key,len(e),"max abs error",max(e))
        assert np.isfinite(e).all() and max(e)<(1e-8 if key in ("features","probability") else 1e-6)
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    main(args.root,args.out)
