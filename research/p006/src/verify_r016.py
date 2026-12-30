"""R016 cross-check with raw daily closes, R007 settlements and a different logit solver."""
from pathlib import Path
from itertools import product
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import least_squares
from .verify_r012 import recompute_prior
from .r001 import sha


def estimate(history,labels,p):
    values=np.array(history)
    scores=values[:,:2]
    Z=(scores-np.mean(scores[:-1],axis=0))/np.std(scores[:-1],axis=0)
    design=np.c_[np.ones(len(values)),Z.clip(-3.,3.),values[:,2:]]
    def solve(X,k):
        def fun(b):
            e=logit(p[:-1])+X[:-1]@b
            return X[:-1].T@(expit(e)-labels)+np.array(k)*b
        fit=least_squares(fun,np.zeros(len(k)),ftol=1e-13,xtol=1e-13,gtol=1e-13)
        assert np.linalg.norm(fun(fit.x))<1e-8
        return expit(logit(p[-1])+X[-1]@fit.x),fit.x[-1]
    control=solve(design[:,:-1],[4,1,1,1])[0]
    out={"control":control,"r010":p[-1]}
    for model,k in [("plus",1.),("strong",.25),("weak",4.)]:
        val,b=solve(design,[4,1,1,1,k])
        out[model]=val
        if model=="plus":
            out["down"]=val if b<=0 else control
    return out


def main(root,out):
    inputs=Path("runs/R015/verification_inputs.sha256").read_text()
    for line in inputs.splitlines():
        expected,key=line.split(maxsplit=1)
        assert sha(root/key[2:] if key.startswith("V/") else Path(key))==expected
    (out/"verification_inputs.sha256").write_text(inputs,encoding="utf8",newline="\n")
    spot=pd.read_parquet(root/"data/interim/k200_ohlc.parquet").close
    t=pd.read_csv("runs/R010/signals.csv").set_index("base")
    r=pd.read_csv("runs/R007/cycles.csv").set_index(["stage","base"])
    a=pd.read_csv(out/"predictions.csv")
    lookup={(u.scenario,u.stage,u.horizon,u.expiry,u.model):u for u in a[a.spec=='main'].itertuples()}
    s=pd.read_csv(out/"performance.csv").query("spec=='main'").set_index(["scenario","stage","horizon","model"])
    err={name:[] for name in ("r010","features","prob","ev","pnl","brier","policy")}
    for sc,omit in dict(base=[],oct=["2025-10-02"]).items():
        for stage in ("E","L"):
            events,priors,errors,moves=[],[],[],[]
            ranges={h:[] for h in [5,10,15,20]}
            hist={h:[] for h in ranges}
            book={}
            for base,u in t.iterrows():
                if u.expiry in omit or not u.ready:
                    continue
                z=r.loc[(stage,base)]
                assert z.signal==u.signal and z.signal<z.order_date<u.expiry
                assert spot.index[spot.index.get_loc(u.signal)+(1 if stage=="E" else 3)].strftime("%Y-%m-%d")==z.order_date
                prices=spot.loc[:u.signal].iloc[-61:].to_numpy()
                ret=np.log(prices[1:]/prices[:-1])*100
                vol=lambda h: ret[-h:].std(ddof=1)*np.sqrt(252)
                m20=100*np.log(prices[-1]/prices[-21])
                raw,U,q,L,A=recompute_prior(u,errors,moves)
                priors.append(q)
                pending=[]
                for h,limit in ranges.items():
                    low=len(limit)>=2 and vol(h)<min(limit)
                    hist[h].append([m20,np.log(vol(60)),int(len(limit)<2),int(low)])
                    if len(events)<8:
                        continue
                    key=sc,stage,h,u.expiry
                    row=lookup[key+("plus",)]
                    err["features"].extend(np.abs([row.lo_rv-min(limit),row.hi_rv-max(limit),row.rv_input-vol(h),
                                                   row.mom20-m20,row.rv60-vol(60)]))
                    err["r010"].extend(np.abs([row.upper-U,row.l0-L,row.other-A,row.p0-q]))
                    assert row.low==low
                    for policy,p in estimate(hist[h],np.array(events,float),np.array(priors)).items():
                        v=lookup[key+(policy,)]
                        ev=A-p*(L+A)
                        action=(A>0) and (p<A/(A+L))
                        assert v.call==action and v.filled==(action and z.paired)
                        err["prob"].append(abs(v.p-p))
                        err["ev"].append(abs(v.ev-ev))
                        pending.append(((h,policy),v,p,action))
                outcome=spot.at[u.expiry]>U
                Y=z.cash_bp+z.settle_bp
                assert abs(Y-(z.roll-z.buy)*1e4)<1e-8
                for ix,v,p,flag in pending:
                    b,g=book.setdefault(ix,([],[]))
                    assert v.high==outcome
                    b.append((p-float(outcome))**2)
                    g.append(Y if flag else 0.)
                    err["pnl"].append(abs(v.gain_bp-g[-1]))
                if outcome and z.paired:
                    for h in ranges:
                        ranges[h].append(vol(h))
                events.append(outcome)
                moves.append((spot.at[u.expiry]/prices[-1]-1)/u.v)
                if z.paired:
                    errors.append((z.cash_bp-raw)/u.unit)
            for ix,(b,g) in book.items():
                u=s.loc[(sc,stage,*ix)]
                assert u.calendar==134 and u.n==len(b)==16-len(omit)
                err["brier"].append(abs(sum(b)/len(b)-u.brier))
                err["policy"].append(abs(sum(g)/134-u.vs_buy_bp))
            print(sc,stage,len(events),"eligible",len(book),"strategies")
    assert len(err["prob"])==1488
    for name,errors in err.items():
        print(name,len(errors),"max abs difference",max(errors))
        assert np.isfinite(errors).all() and max(errors)<(1e-6 if name in ("ev","pnl","r010") else 1e-8)
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    main(args.root,args.out)
