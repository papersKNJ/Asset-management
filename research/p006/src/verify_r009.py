"""Independent chronological reconstruction using K200 index files, R001 legs and R003 z."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import softmax
from scipy.stats import norm
from .r001 import sha


def solve(x,y,t):
    # Full symmetric intercept representation, sum-to-zero gauge.
    v=(np.vstack([x,t])-x.mean(0))/x.std(0)
    a=np.c_[np.ones(len(v)),v]
    design=a[:-1]
    Y=np.eye(6)[np.asarray(y)]
    def equations(b):
        u=b.reshape(-1,6)
        score=design.T@(softmax(design@u,axis=1)-Y)
        score[0]+=3*softmax(u[0])-.5
        score[1:]+=len(y)/6*u[1:]
        return np.r_[score.ravel(),u[0].sum()]
    ans=least_squares(equations,np.zeros(a.shape[1]*6),ftol=1e-12,xtol=1e-12,gtol=1e-12)
    assert max(abs(ans.fun))<1e-7
    return softmax(a[-1]@ans.x.reshape(-1,6))


def main(root,out):
    files=Path("runs/R007/verification_inputs.sha256").read_text().splitlines()
    used=[l for l in files if "price_flags" not in l]
    for line in used:
        h,k=line.split(maxsplit=1)
        assert sha(root/k[2:] if k.startswith("V/") else k)==h
    (out/"verification_inputs.sha256").write_text("\n".join(used)+"\n",encoding="utf8")
    folder=root/"data/interim"
    S=pd.read_parquet(folder/"k200_ohlc.parquet").close
    tr=pd.read_parquet(folder/"aux_index.parquet")["코스피 200 TR"]
    cd=pd.read_parquet(folder/"rates.parquet")["CD(91일)"].dropna()/100
    z=pd.read_csv("runs/R003/panel.csv").query("m==5").set_index("date").z
    legs=pd.read_csv("runs/R001/legs.csv").query("m in [5,8]").sort_values(["date","m","leg"])
    path=pd.read_csv(out/"paths.csv").set_index("base")
    cycle=pd.read_csv(out/"cycles.csv").set_index(["stage","base"])
    nav=pd.read_csv(out/"nav_daily.csv").set_index(["stage","date"])
    forecasts=pd.read_csv(out/"forecasts.csv").set_index("base")
    X,L=[],[]
    prob_err,marks,pay,state,walk=[],[],[],[],[]
    for base,g in legs.groupby("base"):
        row=path.loc[base]
        T=row.expiry
        dates=S.loc[base:T].index
        ds=dates.strftime("%Y-%m-%d").tolist()
        k=g.loc[g.step==0,"k"].to_numpy()
        quotes={j:t for j,t in g.groupby("date")}
        j=next((i for i,d in enumerate(ds[1:-1],1) if S.at[d]>=k[:2].mean()),None)
        assert (j is not None)==row.hit
        if j is None:
            continue
        day=ds[j]
        assert day==row.signal
        u=quotes[day]
        v=u.iv.iloc[:2].mean()/100*np.sqrt((dates[-1]-dates[j]).days/365)
        a=S.loc[day:T].to_numpy()
        scale=a[0]*v
        depth=max((a[i]-a[l])/scale for l in range(len(a)) for i in range(l+1))
        end=(a[-1]-a[0])/scale
        lab=(0 if end<=0 else (2 if end<=1 else 4))+int(depth>=.5)
        walk.append(abs(np.array([depth-row.draw_v,end-row.z_end])))
        assert lab==row.label
        eligible=(j+3<len(ds)-1 and len(k)==4 and (k[:2]<k[2:]).all() and u.iv_valid.all())
        assert row.ready==eligible
        if not eligible:
            continue
        sd=u.iv.to_numpy()/100*np.sqrt((dates[-1]-dates[j]).days/365)
        fwd=S.at[day]*z.at[day]*np.exp(cd.asof(dates[j-1])*(dates[-1]-dates[j]).days/365)
        delt=z.at[day]*norm.cdf(np.log(fwd/k)/sd+sd/2)
        f=delt[2:].sum()/delt[:2].sum()
        net=100*(1-S.at[day]/S.at[base]*tr.at[base]/tr.at[day]*delt[:2].mean())
        last=S.loc[:day].tail(21).to_numpy()
        daily=np.diff(np.log(last))
        rv=daily.std(ddof=1)
        x=np.array([100*v,net,np.log(last[-1]/last[-6])/(rv*np.sqrt(5)),100*rv*np.sqrt(252)/u.iv.iloc[:2].mean()])
        state.append(abs(x-row[["v_pct","delta","trend","rv_iv"]].to_numpy(float)))
        if len(L)>=8:
            for model,dim in [("full",4),("two",2)]:
                prediction=solve(np.array(X)[:,:dim],L,x[:dim])
                ref=forecasts.loc[base,[f"{model}_p{i}" for i in range(6)]].to_numpy(float)
                prob_err.append(abs(prediction-ref))
        X.append(x)
        L.append(lab)
        for stage,lag in [("E",1),("L",3)]:
            ref=cycle.loc[(stage,base)]
            i=j+lag
            assert ds[i]==ref.order_date
            q=quotes[ds[i]]
            good=((q.volume>0)&(q.close>0)).all()
            assert ref.paired==good
            if not good:
                continue
            qty=np.zeros((2,4))
            cash=np.zeros(2)
            for n,date in enumerate(ds[1:],1):
                if n>1:
                    cash*=1+cd.asof(dates[n-1])*(dates[n]-dates[n-1]).days/365
                px=quotes[date].close.to_numpy() if date!=T else np.maximum(S.at[T]-k,0.)
                before=qty.copy()
                if n==1:
                    qty[:,:2]=.5/S.at[base]
                if n==i:
                    qty[0]=[0.,0.,.5/S.at[base],.5/S.at[base]]
                    qty[1]*=f
                diff=qty-before
                cash+=np.where(diff!=0,diff*px,0.).sum(axis=1)-abs(diff).sum(axis=1)*S.at[date]*.0001
                if n<i:
                    continue
                values=tr.at[date]/tr.at[base]+cash-np.where(qty!=0,qty*px,0.).sum(axis=1)
                obs=nav.loc[(stage,date),["roll_nav","buy_nav"]].to_numpy(float)
                np.testing.assert_array_equal(np.isnan(obs),np.isnan(values))
                marks.append(abs(values-obs))
            pay.append(abs((values[0]-values[1])*10000-ref.y))
    print("Paths, signals, stage fills, daily marks, probability vectors:",len(walk),len(X),len(pay),len(marks),len(prob_err))
    print("Max errors (draw, terminal):",np.max(walk,axis=0))
    print("Max errors (v, delta, trend, rv/iv):",np.max(state,axis=0))
    print("Max errors (Y bp, NAV, forecast):",max(pay),np.nanmax(marks),np.max(prob_err))
    assert (len(walk),len(X),len(pay),len(marks),len(prob_err))==(31,24,47,len(nav),32)
    assert np.max(walk)<1e-10 and np.max(state)<1e-8
    assert max(pay)<1e-8 and np.nanmax(marks)<1e-10 and np.max(prob_err)<1e-6
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    main(args.root,args.out)
