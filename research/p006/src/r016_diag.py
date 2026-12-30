"""Retrospective Firth diagnostic. No coefficients exported to the forecast engine."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize,brentq
from scipy.spatial import Delaunay,distance
from scipy.stats import chi2
from .r002 import save
from .r016 import KEY,OCT,MAIN


def obj(b,X,o,y):
    eta=o+X@b
    p=expit(eta)
    w=p*expit(-eta)
    info=X.T@(X*w[:,None])
    sign,ld=np.linalg.slogdet(info)
    if sign<=0:
        raise ArithmeticError("rank")
    h=w*((X@np.linalg.inv(info))*X).sum(1)
    val=np.sum(y*eta-np.logaddexp(0,eta))+.5*ld
    return -val,-X.T@(y-p+h*(.5-p))


def firth(Z,o,y,low):
    X=np.c_[np.ones(len(y)),Z,low]
    assert np.linalg.matrix_rank(X)==X.shape[1]
    def fit(b0,fix=None):
        def f(b):
            if fix is None:
                return obj(b,X,o,y)
            value,grad=obj(np.r_[b,fix],X,o,y)
            return value,grad[:-1]
        r=minimize(f,b0,jac=True,method="BFGS",options={"gtol":1e-9})
        assert np.max(np.abs(r.jac))<2e-6,(r.x,r.jac)
        return r.fun,r.x
    v,b=fit(np.zeros(X.shape[1]))
    threshold=.5*chi2.ppf(.95,1)
    def gap(a):
        return fit(b[:-1],a)[0]-v-threshold
    def bound(side):
        step=1
        while gap(b[-1]+step*side)<0:
            step*=2
            assert step<=64
        return brentq(gap,b[-1],b[-1]+step*side,xtol=1e-8)
    lo,hi=bound(-1),bound(1)
    eta=o+X[:,:-1]@b[:-1]
    return dict(beta=b[-1],odds_ratio=np.exp(b[-1]),lower=np.exp(lo),upper=np.exp(hi),
                marginal=np.mean(expit(eta+b[-1])-expit(eta)),profile_stat=2*(gap(0)+threshold),
                intercept=b[0],trend=b[1] if Z.shape[1] else np.nan,regime=b[2] if Z.shape[1]>1 else np.nan)


def diagnostics(c):
    rows,neighbors=[],[]
    for (sc,st,h),g in c[c.forecast&c.scenario.isin(["base","oct"])].groupby(KEY):
        for tag in [sc]+(["direct_oct"] if sc=="base" else []):
            q=g[(g.expiry!=OCT)|(tag!="direct_oct")].reset_index(drop=True)
            meta=dict(scenario=tag,stage=st,horizon=h)
            binary=q.low.to_numpy(bool)
            Z=q[MAIN].to_numpy()
            Z=(Z-Z.mean(0))/Z.std(0)
            mix=Delaunay(Z[~binary]).find_simplex(Z[binary])>=0
            D=distance.cdist(Z[binary],Z[~binary])
            nearest=np.flatnonzero(~binary)[D.argmin(axis=1)]
            for i,j,inside,d in zip(np.flatnonzero(binary),nearest,mix,D.min(axis=1)):
                a,b=q.iloc[i],q.iloc[j]
                neighbors.append(dict(**meta,expiry=a.expiry,mom20=a.mom20,rv60=a.rv60,high=a.high,
                            inside=inside,nearest=b.expiry,near_mom20=b.mom20,near_rv60=b.rv60,
                            near_high=b.high,distance=d))
            res=firth(Z,logit(q.p0.to_numpy()),q.high.to_numpy(float),binary)
            rows.append(dict(**meta,n=len(q),n_low=binary.sum(),event_low=q.high[binary].sum(),
                      n_rest=(~binary).sum(),event_rest=q.high[~binary].sum(),
                      inside=mix.sum(),med_distance=np.median(D.min(axis=1)),
                      max_distance=D.min(axis=1).max(),**res))
    return pd.DataFrame(rows),pd.DataFrame(neighbors)


def main(out):
    f,n=diagnostics(pd.read_csv(out/"cycles.csv"))
    save(f,out,"firth")
    save(n,out,"overlap")
    print(f.query("stage=='E'")[["scenario","horizon","n_low","event_low","event_rest","inside",
         "med_distance","odds_ratio","lower","upper","marginal"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
