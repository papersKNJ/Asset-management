"""Independent sign, cash flow and quadrature check for R010, using raw K200 and R001 legs."""
import argparse
from pathlib import Path
from math import exp,sqrt,log,pi
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
from .r001 import sha


def check(root,out):
    source=Path("runs/R009/verification_inputs.sha256").read_text().splitlines()
    keys=[s for s in source if "aux_index" not in s]
    for s in keys:
        h,k=s.split(maxsplit=1)
        assert sha(root/k[2:] if k.startswith("V/") else Path(k))==h
    (out/"verification_inputs.sha256").write_text("\n".join(keys)+"\n",encoding="utf8")
    S=pd.read_parquet(root/"data/interim/k200_ohlc.parquet").close
    cd=pd.read_parquet(root/"data/interim/rates.parquet")["CD(91일)"].dropna()/100
    z=pd.read_csv("runs/R003/panel.csv").query("m==5").set_index("date").z
    legs=pd.read_csv("runs/R001/legs.csv").query("m in [5,8]").sort_values(["date","m","leg"])
    ledger=pd.read_csv(out/"decisions.csv").set_index(["stage","base"])
    error={k:[] for k in ("state","mark","bounds","mass","region_bp","EV","realized_bp")}
    paths=[]
    residual={"E":[],"L":[]}
    diff={"E":[],"L":[]}
    hits=0
    for base,book in legs.groupby("base"):
        dates=S.loc[base:book.expiry.iloc[0]].index
        ds=dates.strftime("%Y-%m-%d").tolist()
        k=book[book.step==0].k.to_numpy()
        start=next((i for i in range(1,len(ds)-1) if S.at[ds[i]]>=k[:2].mean()),None)
        if start is None:
            continue
        hits+=1
        t=ds[start]
        u=book[book.date==t]
        valid=len(k)==4 and np.all(k[:2]<k[2:]) and start+3<len(ds)-1 and u.iv_valid.all()
        assert bool(ledger.at[("E",base),"ready"])==valid
        if not valid:
            continue
        s=S.at[t]
        B=S.at[base]
        r=cd.asof(dates[start-1])
        T=(dates[-1]-dates[start]).days/365
        vol=u.iv.to_numpy()*.01*sqrt(T)
        v=vol[:2].mean()
        d1=np.log(s*z.at[t]*exp(r*T)/k)/vol+.5*vol
        f=ndtr(d1[2:]).sum()/ndtr(d1[:2]).sum()
        factor=1e4/B
        def cash_at(q,idx):
            prices=q.close.to_numpy()
            roll=prices[:2].mean()-prices[2:].mean()+2*S.at[ds[idx]]/10000
            buy=(1-f)*(prices[:2].mean()+S.at[ds[idx]]/10000)
            return (buy-roll)*factor
        def intrinsic(x):
            return factor*(f*(max(x-k[0],0)+max(x-k[1],0))-(max(x-k[2],0)+max(x-k[3],0)))/2
        def bound(c):
            fn=lambda x:c+intrinsic(x)
            x=k[2] if f<=.5 else k[3]
            assert fn(x)>0
            return (0. if c>0 else brentq(fn,0,x)),brentq(fn,x,100*s)
        raw=cash_at(u,start)*exp(r*T)
        size=factor*s*v
        for stage,lag in (("E",1),("L",3)):
            row=ledger.loc[(stage,base)]
            assert t==row.signal and row.n_z==len(paths) and row.n_pairs==len(residual[stage])
            assert row.forecast==(len(paths)>=8)
            error["state"].extend(np.abs([v-row.v,f-row.f,r-row.r]))
            adj=raw+size*np.mean(residual[stage]+[0.]*8)
            error["mark"].append(abs(adj-row.cash_hat))
            a,b=bound(adj)
            error["bounds"].extend(np.abs([a-row.lower,b-row.upper]))
            # Integrate Gaussian density directly over the split normal variate.
            def to_x(w):
                return s*exp(v*w-v*v/2)
            def to_w(x):
                return (log(x/s)+v*v/2)/v if x>0 else -12.
            knots=[-12.,to_w(a),to_w(b),12.]
            prev=[s*(1+j*v) for j in paths]
            val=[]
            for j,name in enumerate(("low","in","high")):
                left,right=knots[j:j+2]
                def area(payout):
                    def integrand(w):
                        return exp(-.5*w*w)/sqrt(2*pi)*((adj+intrinsic(to_x(w))) if payout else 1.)
                    continuous=quad(integrand,left,right,points=[to_w(x) for x in k if left<to_w(x)<right],
                                    epsabs=1e-10,epsrel=1e-11)[0]
                    empirical=sum((intrinsic(x)+adj if payout else 1.) for x in prev
                                  if (0 if x<=a else (1 if x<b else 2))==j)
                    return (continuous*8+empirical)/(8+len(prev))
                p=area(False)
                amount=area(True)
                val.append(amount)
                error["mass"].append(abs(p-row["p_"+name]))
                error["region_bp"].append(abs(amount-row["bp_"+name]))
                if j==1:
                    assert row.call_p==bool(len(paths)>=8 and p>.5)
            error["EV"].append(abs(sum(val)-row.ev))
            assert row.call_ev==bool(len(paths)>=8 and sum(val)>0)
            j=start+lag
            order=book[book.date==ds[j]]
            ok=((order.volume>0)&(order.close>0)).all()
            assert ok==row.paired and row.order_date==ds[j]
            if ok:
                actual=cash_at(order,j)
                for m in range(j+1,len(ds)):
                    actual*=1+cd.asof(dates[m-1])*(dates[m]-dates[m-1]).days/365
                residual[stage].append((actual-raw)/size)
                realized=actual+intrinsic(S.at[ds[-1]])
                error["realized_bp"].extend(np.abs([actual-row.cash_bp,realized-row.y]))
                low,high=bound(actual)
                error["bounds"].extend(np.abs([low-row.actual_low,high-row.actual_high]))
                diff[stage].append(realized*row.call_ev)
        paths.append((S.at[ds[-1]]/s-1)/v)
    counts=(legs.base.nunique(),hits,len(paths),len(diff["E"]),len(diff["L"]))
    print("Calendar, hits, eligible, early/late fills:",counts)
    assert counts==(134,31,24,23,24)
    for k,v in error.items():
        limit=1e-8 if k in ("mass","state") else 1e-6
        print(k,len(v),"max abs error",max(v),"limit",limit)
        assert np.isfinite(v).all() and max(v)<limit
    print("vs buy, per 134:",{k:float(sum(v)/134) for k,v in diff.items()})
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    check(args.root,args.out)
