"""One-day loss ES for R004. Run from P002_VaR."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import skew,kurtosis
from src.risk.lee import call
from src.empirical import MODELS


def analytic(a,b,s,k,p):
    # a=absolute linear exposure; b=positive quadratic loss coefficient
    z = ndtri(p)
    m = np.exp(-z*z/2)/np.sqrt(2*np.pi)/(1-p)
    sd = np.hypot(a,np.sqrt(2)*b)
    c3 = k/24-s*s/18
    c2 = s/6
    c1 = 1-k/8+5*s*s/36
    cf = c3*z**3+c2*(z*z-1)+c1*z
    tail = m*(c3*(z*z+2)+c1)+c2*z*m
    # derivative minimum on [z,infinity)
    vertex = -c2/(3*c3) if c3>0 else z
    x = max(z,vertex)
    bad = c3<0 or 3*c3*x*x+2*c2*x+c1<0
    return [(a*z,a*m,False),(a*z+b*z*z,a*m+b*(1+z*m),False),
            (sd*cf,sd*tail,bad)]


def mc_tail(loss,k,p,n):
    # Exact top k plus the next order statistic for linear VaR interpolation.
    top = np.partition(loss,-k-1)[-k-1:]
    v = top[0]+((n-1)*p-(n-k-1))*(top[1:].min()-top[0])
    return v,top[1:].mean(),False


def scenarios(x,h,gap,z):
    # Convex partial losses have maxima at either end. Full coverage makes
    # full loss nonincreasing in spot. Only the extreme shocks are needed.
    assert x.gamma<=0 and x.n>0 and x.spot+h*z[0]>0
    ds = h*z
    partial = -x.delta*ds-.5*x.gamma*ds**2
    ds = ds[:len(ds)//2]
    full = -x.n*ds
    for k,v in ((x.k1,x.iv1),(x.k2,x.iv2)):
        now = call(x.spot,k,x.dte/365,v,x.rate,0)[0]
        future = call(x.spot+ds,k,(x.dte-gap)/365,v,x.rate,0)[0]
        full += x.n/2*(future-now)
    return partial,full


def calculate(b,f):
    n = 100000
    z = np.sort(np.random.default_rng(42).standard_normal(n))
    z = np.r_[z[:2501],z[-2501:]]
    rates = b.loss_rate.dropna()
    w = np.lib.stride_tricks.sliding_window_view(rates.to_numpy(),250)
    moments = pd.DataFrame(dict(s=skew(w,axis=1),k=kurtosis(w,axis=1)),
                           index=rates.index[249:]).reindex(b.index).ffill()
    books = {x.Index:x for x in b.itertuples()}
    rows = []
    for r in f.itertuples():
        x = books[r.date]
        h = r.sigma*x.spot
        s,k = moments.loc[r.date]
        partial,full = scenarios(x,h,(r.next_date-r.date).days,z)
        for p in (.99,.975):
            count = round(n*(1-p))
            pairs = analytic(abs(x.delta)*h,-.5*x.gamma*h*h,s,k,p)
            pairs += [mc_tail(arr,count,p,n) for arr in (partial,full)]
            for name,(var,es,bad) in zip(MODELS,pairs):
                rows.append((r.date,r.next_date,r.method,name,p,r.level,r.loss,var,es,
                             r.valid,bad,getattr(r,name) if p==.99 else np.nan))
    d = pd.DataFrame(rows,columns='date next_date method model confidence nav loss var es valid cf_nonmonotone r004_var'.split())
    main = d[d.confidence==.99]
    np.testing.assert_allclose(main['var'],main.r004_var,atol=1e-8,rtol=1e-9,equal_nan=True)
    d['hit'] = (d.loss>d['var']).astype('boolean').where(d.valid)
    d['gap_pct'] = (100*(d['var']+(d.loss-d['var']).clip(lower=0)/(1-d.confidence)-d.es)/d.nav).where(d.valid)
    return d


def summarize(d):
    out=[]
    for (p,method,model),g in d.groupby(['confidence','method','model'],sort=False):
        starts=np.random.default_rng(42).integers(len(g),size=(2000,(len(g)+20)//21))
        idx=((starts[:,:,None]+np.arange(21))%len(g)).reshape(2000,-1)[:,:len(g)]
        lo,hi=np.quantile(np.nanmean(g.gap_pct.to_numpy()[idx],axis=1),[.025,.975])
        a=g[g.valid]
        assert np.isfinite(a[['var','es','loss','nav']]).all().all()
        t=a[a.hit]
        out.append(dict(confidence=p,method=method,model=model,n=len(a),hits=len(t),
                        var_pct=100*(a['var']/a.nav).mean(),es_pct=100*(a.es/a.nav).mean(),
                        hit_loss_pct=100*(t.loss/t.nav).mean(),hit_es_pct=100*(t.es/t.nav).mean(),
                        gap_pct=a.gap_pct.mean(),lower=lo,upper=hi,
                        below_var=(a.es+1e-9<a['var']).sum(),cf_nonmonotone=a.cf_nonmonotone.sum()))
    return pd.DataFrame(out)


if __name__=='__main__':
    src,out=map(Path,sys.argv[1:])
    b=pd.read_csv(src/'daily.csv',parse_dates=['date'],index_col='date')
    f=pd.read_csv(src/'forecasts.csv',parse_dates=['date','next_date'])
    d=calculate(b,f)
    stats=summarize(d)
    d.to_csv(out/'daily_es.csv',index=False)
    stats.to_csv(out/'summary.csv',index=False)
    print(stats.round(4).to_string(index=False))
