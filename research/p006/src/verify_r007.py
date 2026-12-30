"""Rebuild signals and returns from contract records and verify fits with alternative solvers."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import expit
from scipy.optimize import least_squares
from .r001 import sha


def source(v,out):
    used=Path("runs/R006/verification_inputs.sha256").read_text().splitlines()
    used+= [x for x in Path("runs/R006/inputs.sha256").read_text().splitlines() if x.endswith("R003/panel.csv")]
    used+= [x for x in Path("runs/R001/manifest.sha256").read_text().splitlines() if x.endswith("R001/price_flags.csv")]
    for row in used:
        h,k=row.split()
        assert sha(v/k[2:] if k.startswith("V/") else k)==h
    (out/"verification_inputs.sha256").write_text("\n".join(used)+"\n",encoding="utf8")
    d=v/"data/interim"
    s=pd.read_parquet(d/"k200_ohlc.parquet").close
    tr=pd.read_parquet(d/"aux_index.parquet")["코스피 200 TR"]
    cd=pd.read_parquet(d/"rates.parquet")["CD(91일)"].dropna()/100
    z=pd.read_csv("runs/R003/panel.csv").query("m==5").set_index("date").z
    leg=pd.read_csv("runs/R001/legs.csv").query("m in [5,8]").sort_values(["date","m","leg"])
    return s,tr,cd,z,leg


def forecast(a,b,t):
    n=len(a)
    x=np.asarray(a)
    mu=x.mean(axis=0)
    sd=x.std(axis=0)
    z=(x-mu)/sd
    v=np.r_[1.,(t-mu)/sd]
    w=np.c_[np.ones(n),z]
    penalty=np.diag(np.r_[0.,np.full(4,n**.5)])
    coef=np.linalg.lstsq(np.r_[w,penalty],np.r_[b,np.zeros(5)],rcond=None)[0]
    def score(theta):
        res=w.T@(expit(w@theta)-(np.asarray(b)>0))
        return res+np.r_[2*expit(theta[0])-1,n*theta[1:]/4]
    fit=least_squares(score,np.zeros(5),gtol=1e-12,xtol=1e-12,ftol=1e-12)
    assert fit.success and abs(fit.fun).max()<1e-8
    return v@coef,expit(v@fit.x)


def main(root,out):
    S,tr,cd,prepaid,legs=source(root,out)
    book=pd.read_csv(out/"cycles.csv").set_index(["stage","base"])
    flags=pd.read_csv("runs/R001/price_flags.csv")
    originals=pd.read_csv("runs/R006/cycles.csv")
    for name in ["E","L"]:
        assert set(flags[flags.stage==name].base)==set(originals[(originals.stage==name)&originals.roll_flag.eq(True)].base)
    errors=[]
    fits=[]
    features=[]
    for stage,lag in [("E",1),("L",3)]:
        x,y=[],[]
        for base,g in legs.groupby("base"):
            row=book.loc[(stage,base)]
            T=g.expiry.iloc[0]
            dates=S.loc[base:T].index
            days=dates.strftime("%Y-%m-%d").tolist()
            k=g[g.step==0].k.to_numpy()
            s0=S.at[base]
            j=next((i for i,day in enumerate(days[1:-1],1) if S.at[day]>=k[:2].mean()),None)
            eligible=j is not None and j+3<len(days)-1 and len(k)==4 and all(k[:2]<k[2:])
            assert row.scheduled==eligible
            growth=np.ones(len(dates))
            for i in range(2,len(dates)):
                growth[i]=growth[i-1]*(1+cd.asof(dates[i-1])*(dates[i]-dates[i-1]).days/365)
            marks=g[g.date==days[1]].close.to_numpy()
            credit=(marks[:2].mean()-1e-4*S.at[days[1]])*growth[-1]
            settle=np.maximum(S.at[T]-k,0.)
            hold=tr.at[T]/tr.at[base]-1+(credit-settle[:2].mean())/s0
            r=b=hold
            action="hold"
            if eligible:
                t=days[j]
                q=g[g.date==t]
                assert t==row.signal and row.order_date==days[j+lag] and t==row["asof"]
                ok=q.iv_valid.all() and prepaid.at[t]>0
                assert ok==row.ready
                if ok:
                    s=S.at[t]
                    z=prepaid.at[t]
                    dte=(dates[-1]-dates[j]).days
                    tau=dte/365.
                    sd=q.iv.to_numpy()/100*np.sqrt(tau)
                    d1=(np.log(s*z/k)+cd.asof(dates[j-1])*tau)/sd+sd/2
                    delta=z*norm.cdf(d1)
                    gamma=z*norm.pdf(d1)/s/sd
                    f=delta[2:].mean()/delta[:2].mean()
                    scale=s/(s0*tr.at[t]/tr.at[base])
                    a=np.array([q.iv.iloc[:2].mean(),dte,100*(1-scale*delta[:2].mean()),-s*scale*gamma[:2].mean()])
                    features.append(abs(np.r_[a,f]-row[["iv","dte","delta","gamma","keep"]].to_numpy(float)))
                    assert row.n_train==len(y)
                    if len(y)>=8:
                        pred,p=forecast(x,y,a)
                        fits.append(abs(np.array([pred-row.pred,p-row.prob])))
                        action="roll" if pred>0 else "buy"
                    else:
                        action="buy"
                    # Only look at quotes after the action has been fixed.
                    q=g[g.date==days[j+lag]]
                    trade=(q.volume>0)&(q.close>0)
                    assert bool(trade.all())==row.fill_r and bool(trade.iloc[:2].all())==row.fill_b
                    cost=S.at[days[j+lag]]/10000
                    factor=growth[-1]/growth[j+lag]
                    P=q.close.iloc[:2].mean()
                    if trade.all():
                        cash=credit+(q.close.iloc[2:].mean()-P-2*cost)*factor
                        r=tr.at[T]/tr.at[base]-1+(cash-settle[2:].mean())/s0
                    if trade.iloc[:2].all():
                        cash=credit-(1-f)*(P+cost)*factor
                        b=tr.at[T]/tr.at[base]-1+(cash-f*settle[:2].mean())/s0
                    if trade.all() and r!=b:
                        x.append(a)
                        y.append((r-b)*10000)
            assert row.action==action
            chosen={"roll":r,"buy":b,"hold":hold}[action]
            errors.append(abs(np.r_[hold,r,b,chosen]-row[["H","roll","buy","chosen"]].to_numpy(float)))
    print("Stage-cycle rows and maximum return errors (H, roll, buy, choice)",len(errors),np.max(errors,axis=0))
    print("Signal features per stage (IV, dte, delta, gamma, f)",len(features),np.max(features,axis=0))
    print("Predictions checked (ridge bp, logistic probability)",len(fits),np.max(fits,axis=0))
    assert (len(errors),len(features),len(fits))==(268,48,32)
    assert np.max(errors)<1e-11 and np.max(features)<1e-9 and np.max(fits)<1e-7
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    main(args.root,args.out)
