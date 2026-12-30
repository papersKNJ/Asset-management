"""Verify the five model paths with historical R003 & R006 tables, QR and root solving."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import expit
from scipy.stats import norm
from .r001 import sha


def fit(x,t,y):
    n,k=x.shape
    z=(np.vstack([x,t])-x.mean(0))/x.std(0)
    u=np.c_[np.ones(n+1),z]
    a=u[:-1]
    penalty=np.diag([0.]+[np.sqrt(n)]*k)
    coef=np.linalg.lstsq(np.vstack([a,penalty]),np.r_[y,np.zeros(k+1)],rcond=None)[0]
    def fun(w):
        return a.T@(expit(a@w)-(y>0))+np.r_[2*expit(w[0])-1,n*w[1:]/4]
    ans=least_squares(fun,np.zeros(k+1),gtol=1e-13,xtol=1e-13,ftol=1e-13)
    assert np.max(abs(ans.fun))<1e-8
    return expit(u[-1]@ans.x),u[-1]@coef


def build(rows,point):
    # Rows are v, D, gamma and two-control approximation.
    a=np.vstack([rows,point])
    def orth(q):
        b=np.c_[np.ones(len(q)),q]
        h,r=np.linalg.qr(b[:-1])
        return a[:,2]-b@np.linalg.solve(r,h.T@a[:-1,2])
    x=a[:,:2]
    m=a[:,[0,1,3]]
    return dict(B=x,G=a[:,:3],R=np.c_[x,orth(x)],P=m,N=np.c_[m,orth(m)])


def verify(out):
    checks=[]
    for folder,fn in [("R003","panel"),("R006","cycles")]:
        f=Path("runs")/folder/(fn+".csv")
        known={k:h for h,k in (s.split(maxsplit=1) for s in (f.parent/"manifest.sha256").read_text().splitlines())}
        assert sha(f)==known[f.as_posix()]
        checks.append(sha(f)+"  "+f.as_posix()+"\n")
    (out/"verification_inputs.sha256").write_text("".join(checks),encoding="utf8")
    old=pd.read_csv("runs/R003/panel.csv").query("m==5").set_index("date")
    ref=pd.read_csv("runs/R006/cycles.csv")
    expected=pd.read_csv(out/"cycles.csv").set_index(["stage","base"])
    errors=[]
    quotes=[]
    forecast=[]
    rows=0
    for stage,g in ref.groupby("stage"):
        h=[]
        y=[]
        for r in g.sort_values("base").itertuples():
            rows+=1
            now=expected.loc[(stage,r.base)]
            assert r.expiry==now.expiry
            valid=r.scheduled and pd.notna(r.keep_t)
            assert now.ready==valid
            if not valid:
                assert now.H==now.buy==now.roll
                continue
            v=old.loc[r.signal]
            mv=(v.iv1+v.iv2)/2*np.sqrt((pd.Timestamp(r.expiry)-pd.Timestamp(r.signal)).days/365)
            approx=-norm.pdf(norm.ppf(v.E))/(mv*.01)
            a=np.array([mv,100*v.E,v.G,approx])
            quotes.append(abs(a-now[["move_iv","delta","gamma","proxy"]].to_numpy(float)))
            assert now.n_train==len(h)
            if len(h)>=8:
                for key,w in build(np.array(h),a).items():
                    p,b=fit(w[:-1],w[-1],np.array(y))
                    forecast.append([abs(p-now["p_"+key]),abs(b-now["y_"+key])])
                    assert (p>.5)==now["roll_p_"+key] and (b>0)==now["roll_y_"+key]
            if not (r.executed and r.prior_done):
                assert now.y==0 and not now.test
                continue
            # Cash and settlement in index points, scaled by initial spot.
            old_pay=np.mean(np.maximum(r.st-np.array([r.k1,r.k2]),0.))
            new_pay=np.mean(np.maximum(r.st-np.array([r.new1,r.new2]),0.))
            f=r.keep_t
            loan=(r.sell_pt-f*r.buy_pt-(1+f)*r.order_spot/10000)*r.bank_to_end
            delta=(loan+f*old_pay-new_pay)*1e4/r.s0
            errors.append(abs(delta-now.y))
            if delta!=0:
                h.append(a)
                y.append(delta)
    print("Rows, states, two-leg pairs with settlement, model fits",rows,len(quotes),len(errors),len(forecast))
    print("Max state errors v, D, G, P:",np.max(quotes,axis=0))
    print("Max payoff difference (bp):",max(errors))
    print("Max errors predicted probability, predicted bp:",np.max(forecast,axis=0))
    assert (rows,len(quotes),len(errors),len(forecast))==(268,48,47,160)
    assert np.max(quotes)<1e-9 and max(errors)<1e-8
    assert np.max(np.array(forecast)[:,0])<1e-7 and np.max(np.array(forecast)[:,1])<1e-6
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    verify(ap.parse_args().out)
