"""Independent R006 check with R001 contract quotes and separate index/rate files."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm
from .r001 import sha

ARMS=["H","roll","buy","roll5","prior","half"]


def finite(q,s,z,r,t,s0,tr):
    """Derivatives of two long baskets versus a relative spot move. No analytic Greek calls."""
    k=q.k.to_numpy()
    sd=q.iv.to_numpy()*.01*np.sqrt(t)
    def value(h):
        f=s*(1+h)*z*np.exp(r*t)
        u=np.log(f/k)/sd+.5*sd
        price=np.exp(-r*t)*(f*norm.cdf(u)-k*norm.cdf(u-sd))
        return price.reshape(2,2).mean(axis=1)/(s0*tr)
    h=.00005
    a,b,c,d,e=[value(i*h) for i in range(-2,3)]
    cut=(a-8*b+8*d-e)/(12*h)
    gamma=(-a+16*b-30*c+16*d-e)/(12*h*h)
    return cut,gamma


def verify(root,out):
    used=[]
    for line in Path("runs/R002/inputs.sha256").read_text().splitlines():
        h,k=line.split(maxsplit=1)
        if k.startswith("V/") or k.endswith("/legs.csv"):
            assert sha(root/k[2:] if k.startswith("V/") else k)==h
            used.append(line)
    (out/"verification_inputs.sha256").write_text("\n".join(used)+"\n",encoding="utf8")
    folder=root/"data/interim"
    S=pd.read_parquet(folder/"k200_ohlc.parquet").close
    tr=pd.read_parquet(folder/"aux_index.parquet")["코스피 200 TR"]
    cd=pd.read_parquet(folder/"rates.parquet")["CD(91일)"].dropna()
    quotes=pd.read_csv("runs/R001/legs.csv").query("m in [5,8]").sort_values(["date","m","leg"])
    z=pd.read_csv("runs/R003/panel.csv").query("m==5").set_index("date").z
    cycle=pd.read_csv(out/"cycles.csv")
    exp=pd.read_csv(out/"exposures.csv").set_index(["stage","when","base"])
    history=pd.read_csv(out/"paths.csv").set_index(["stage","date"])
    errs=[]
    risk=[]
    obs=[]
    for base,g in quotes.groupby("base"):
        expiry=g.expiry.iloc[0]
        days=S.loc[base:expiry].index
        dates=days.strftime("%Y-%m-%d").tolist()
        s0=S.at[base]
        groups={day:q for day,q in g.groupby("date")}
        k=groups[base].k.to_numpy()
        sig=next((j for j in range(1,len(days)-1) if S.at[days[j]]>=k[:2].mean()),None)
        active=sig is not None and sig+3<len(days)-1 and len(k)==4 and all(k[2:]>k[:2])
        for stage,lag in [("E",1),("L",3)]:
            row=cycle[(cycle.base==base)&(cycle.stage==stage)].iloc[0]
            assert row.scheduled==active
            keep={}
            if active:
                assert dates[sig+lag]==row.order_date and dates[sig]==row.signal
                for label,i in [("signal",sig),("order_date",sig+lag)]:
                    day=dates[i]
                    q=groups[day]
                    good=(q.volume>0)&(q.close>0)
                    v=exp.loc[(stage,label,base)]
                    ok=q.iv_valid.all() and z.at[day]>0 and (label=="signal" or good.all())
                    assert v.valid==ok
                    if not ok:
                        continue
                    cut,gamma=finite(q,S.at[day],z.at[day],cd.asof(days[i-1])*.01,
                                     (days[-1]-days[i]).days/365,s0,tr.at[day]/tr.at[base])
                    f=cut[1]/cut[0]
                    keep[label]=f
                    risk.append([abs(f-v.keep),abs((1-cut[1])*100-v.roll_E),
                                 abs((1-f*cut[0])*100-v.buy_E),abs(gamma[1]+v.roll_G),abs(gamma[0]*f+v.buy_G)])
                assert row.matched==("order_date" in keep)
            # Positive qty denotes contracts short. Maintain cash separately by strategy and contract.
            qty=np.zeros((6,len(k)))
            cash=np.zeros(6)
            for i,day in enumerate(dates[1:],1):
                if i>1:
                    cash*=1+cd.asof(days[i-1])*(days[i]-days[i-1]).days/36500
                marks=groups[day].close.to_numpy() if day!=expiry else np.maximum(S.at[day]-k,0.)
                new=qty.copy()
                if i==1:
                    new[:,:2]=.5/s0
                if active and i==sig+lag:
                    if good.all():
                        new[3]=[0,0,.5/s0,.5/s0]
                    if "order_date" in keep:
                        new[1]=new[3]
                        new[2]*=keep["order_date"]
                    if good.iloc[:2].all():
                        new[4]*=keep.get("signal",1.)
                        new[5]*=.5
                change=new-qty
                cash+=np.where(change!=0,change*marks,0.).sum(axis=1)-np.abs(change).sum(axis=1)*S.at[day]*.0001
                qty=new
                nav=tr.at[day]/tr.at[base]+cash-np.where(qty!=0,qty*marks,0.).sum(axis=1)
                if row.matched and i>=sig:
                    ref=history.loc[(stage,day),["H_nav","roll_nav","buy_nav"]].to_numpy(float)
                    np.testing.assert_array_equal(np.isnan(nav[:3]),np.isnan(ref))
                    obs.append(abs(nav[:3]-ref))
            errs.append(abs(nav-1-row[ARMS].to_numpy(float)))
    ge=np.max(risk,axis=0)
    print("Risk checks (stage, clock, cycle)",len(risk),"max abs error [f, roll E pp, buy E pp, roll G, buy G]",ge)
    print("Monthly returns",len(errs)*6,"max abs errors",dict(zip(ARMS,map(float,np.max(errs,axis=0)))))
    print("Daily paths",len(obs),"max abs error H, roll, buy",np.nanmax(obs,axis=0))
    assert len(errs)==268 and len(obs)==len(history)
    assert ge[0]<1e-8 and max(ge[1:3])<1e-6 and max(ge[3:])<1e-5
    assert np.max(errs)<1e-9 and np.nanmax(obs)<1e-9
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    verify(args.root,args.out)
