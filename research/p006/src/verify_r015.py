"""Independent R015 check: price history, settlement, numerical R010 and logit score equations."""
from pathlib import Path
from itertools import product
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import least_squares
from .verify_r012 import recompute_prior
from .r001 import sha


def adjust(X,y,p):
    if not len(y):
        return p[-1]
    scale=np.std(X[:-1],axis=0)
    z=(X-X[:-1].mean(axis=0))/np.where(scale>1e-10,scale,np.inf)
    a=np.c_[np.ones(len(X)),np.clip(z,-3,3)]
    n=len(y)
    def fun(b):
        return a[:-1].T@(expit(logit(p[:-1])+a[:-1]@b)-y)+np.array([4,n,n,n])*b
    opt=least_squares(fun,np.zeros(4),ftol=1e-13,xtol=1e-13,gtol=1e-13)
    assert max(abs(fun(opt.x)))<1e-8
    return expit(logit(p[-1])+a[-1]@opt.x)


def calibrate(q,tag,observations,base,pen=1.,signed=False,pooled=False,after=False):
    if tag==0:
        return q
    prior=[obs for obs in observations if (obs[0]==tag or (pooled and obs[0]!=0))
           and (obs[4] or not after)]
    if not prior:
        return q
    successes=sum(row[1] for row in prior)
    odds=np.array([row[base]/(1-row[base]) for row in prior])
    b=0.
    for _ in range(100):
        val=odds*np.exp(b)
        mu=val/(1+val)
        residual=successes-mu.sum()-pen*b
        if abs(residual)<1e-12:
            break
        b+=residual/(pen+sum(mu*(1-mu)))
    else:
        raise ArithmeticError("nonconvergence")
    if signed and tag*b<0:
        b=0.
    return q/(q+(1-q)*np.exp(-b))


def choices(q,r,tag,history):
    p=dict(r010=q,r012=r,pooled=calibrate(q,tag,history,2,pooled=True),
           free=calibrate(q,tag,history,2),r012_asym=calibrate(r,tag,history,3,signed=True))
    for model,pen in [("asym",1.),("weak",4.),("strong",.25),("cold",1.)]:
        p[model]=calibrate(q,tag,history,2,pen,True,after=model=="cold")
    p["high_only"]=p["asym"] if tag>0 else q
    p["low_only"]=p["asym"] if tag<0 else q
    for (k,l),(j,u) in product(dict(q=.25,half=.5,**{"3q":.75,"1":1.}).items(),
                                {"1":1.,"4over3":4/3,"2":2.,"4":4.}.items()):
        mult=l if tag<0 else u if tag>0 else 1.
        p["odds_"+k+"_"+j]=mult*q/(1-q+q*mult)
    return p


def main(root,out):
    inputs=Path("runs/R014/verification_inputs.sha256").read_text()
    for line in inputs.splitlines():
        expected,key=line.split(maxsplit=1)
        assert sha(root/key[2:] if key.startswith("V/") else Path(key))==expected
    (out/"verification_inputs.sha256").write_text(inputs,encoding="utf8",newline="\n")
    spot=pd.read_parquet(root/"data/interim/k200_ohlc.parquet").close
    t=pd.read_csv("runs/R010/signals.csv").set_index("base")
    r=pd.read_csv("runs/R007/cycles.csv").set_index(["stage","base"])
    a=pd.read_csv(out/"predictions.csv")
    lookup={(u.scenario,u.stage,u.horizon,u.expiry,u.model):u for u in a.itertuples()}
    s=pd.read_csv(out/"performance.csv").set_index(["scenario","stage","horizon","model"])
    err={name:[] for name in ("r010","bounds","prob","ev","pnl","brier","policy")}
    aug,may,october="2022-08-11","2026-05-14","2025-10-02"
    for sc,omit in dict(base=[],aug=[aug],may=[may],both=[aug,may],oct=[october],triple=[aug,may,october]).items():
        for stage in ("E","L"):
            x,events,priors,errors,moves=[],[],[],[],[]
            ranges={h:[] for h in [5,10,15,20]}
            groups={h:[] for h in ranges}
            book={}
            for base,u in t.iterrows():
                if u.expiry in omit or not u.ready:
                    continue
                z=r.loc[(stage,base)]
                assert z.signal==u.signal and z.signal<z.order_date<u.expiry
                assert spot.index[spot.index.get_loc(u.signal)+(1 if stage=="E" else 3)].strftime("%Y-%m-%d")==z.order_date
                closes=spot.loc[:u.signal].iloc[-21:].to_numpy()
                ret=np.log(closes[1:]/closes[:-1])*100
                x.append([(u.k3_iv+u.k4_iv-u.k1_iv-u.k2_iv)/(200*np.log((u.k3+u.k4)/(u.k1+u.k2))),
                          ret[-5:].sum()]+[np.std(ret[-n:],ddof=1)*np.sqrt(252) for n in ranges])
                raw,U,q,L,A=recompute_prior(u,errors,moves)
                priors.append(q)
                forecast=len(events)>=8
                pending=[]
                for j,h in enumerate(ranges,2):
                    rv=x[-1][j]
                    limit=ranges[h]
                    comb=adjust(np.array(x)[:,[0,1,j]],np.array(events,float),np.array(priors))
                    mode=None
                    if len(limit)>=2:
                        mode=int(rv>max(limit))-int(rv<min(limit))
                    if forecast:
                        key=sc,stage,h,u.expiry
                        row=lookup[key+("r010",)]
                        err["bounds"].extend(np.abs([row.lo_rv-min(limit),row.hi_rv-max(limit),row.rv_input-rv]))
                        err["r010"].extend(np.abs([row.upper-U,row.l0-L,row.other-A,row.p0-q]))
                        assert row.direction=={-1:"below",0:"inside",1:"above"}[mode]
                        assert row.same_n==sum(v[0]==mode for v in groups[h])
                        for policy,p in choices(q,comb,mode,groups[h]).items():
                            v=lookup[key+(policy,)]
                            assert v.l0==row.l0 and v.other==row.other
                            ev=A-p*(L+A)
                            action=(A>0) and (p<A/(A+L))
                            assert v.call==action and v.filled==(action and z.paired)
                            err["prob"].append(abs(v.p-p))
                            err["ev"].append(abs(v.ev-ev))
                            pending.append(((h,policy),v,p,action))
                    if mode is not None:
                        groups[h].append((mode,None,q,comb,forecast))
                outcome=spot.at[u.expiry]>U
                Y=z.cash_bp+z.settle_bp
                assert abs(Y-(z.roll-z.buy)*1e4)<1e-8
                for ix,v,p,flag in pending:
                    b,g=book.setdefault(ix,([],[]))
                    assert v.high==outcome
                    b.append((p-float(outcome))**2)
                    g.append(Y if flag else 0.)
                    err["pnl"].append(abs(v.gain_bp-g[-1]))
                for j,h in enumerate(ranges,2):
                    if groups[h] and groups[h][-1][1] is None:
                        last=groups[h][-1]
                        groups[h][-1]=(last[0],outcome,*last[2:])
                    if outcome and z.paired:
                        ranges[h].append(x[-1][j])
                events.append(outcome)
                moves.append((spot.at[u.expiry]/closes[-1]-1)/u.v)
                if z.paired:
                    errors.append((z.cash_bp-raw)/u.unit)
            for ix,(b,g) in book.items():
                u=s.loc[(sc,stage,*ix)]
                assert u.calendar==134 and u.n==len(b)==16-len(omit)
                err["brier"].append(abs(sum(b)/len(b)-u.brier))
                err["policy"].append(abs(sum(g)/134-u.vs_buy_bp))
            print(sc,stage,len(events),"eligible",len(book),"strategies")
    assert len(err["prob"])==19008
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
