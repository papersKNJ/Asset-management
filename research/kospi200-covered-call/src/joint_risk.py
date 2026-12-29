"""R012 joint Gaussian spot, prepaid basis and two log-IV innovations."""
from pathlib import Path
import os
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import skew,kurtosis
from src.risk.lee import Z
from src.empirical import MODELS
OUT=Path('runs/R012')
EXTRA=['basis_full','iv_full']
def history(b):
    same=b.expiry.eq(b.expiry.shift())
    assert (same==~b.roll).all()
    assert b[['k1','k2']].diff()[same].eq(0).all().all()
    beta=np.log(b.A/b.spot)
    x=np.log(b[['iv1','iv2']]).diff()
    x['basis']=beta-beta.shift()*b.dte/b.dte.shift()
    x.loc[~same]=np.nan
    x['spot']=b.spot.pct_change()
    return x[['spot','basis','iv1','iv2']]

def loading(x,lam):
    w=lam**np.arange(249,-1,-1)
    ok=np.isfinite(x).all(axis=1)
    y=x[ok]
    cov=(y.T*w[ok])@y/w[ok].sum()
    scale=np.sqrt(np.average(x[:,0]**2,weights=w)/cov[0,0])
    cov[0]*=scale
    cov[:,0]*=scale
    return np.linalg.cholesky(cov)

def deriv(a):
    # Loss derivatives with respect to simple return, log basis, log IVs.
    g=np.array([-a.n*a.spot,0.,0.,0.])
    H=np.zeros((4,4))
    t=a.dte/365
    for i,(k,v) in enumerate([(a.k1,a.iv1),(a.k2,a.iv2)],2):
        w=v*np.sqrt(t)
        d=np.log(a.F/k)/w+w/2
        u=a.n/2*a.A*ndtr(d)
        p=a.n/2*a.A*np.exp(-d*d/2)/np.sqrt(2*np.pi)
        g[:2]+=u
        g[i]=p*w
        H[:2,:2]+=p/w+u
        H[0,0]-=u
        H[i,i]=p*w*(1+d*(d-w))
        H[:2,i]=H[i,:2]=-p*(d-w)
    return g,H

def init():
    global z
    rng=np.random.default_rng(42)
    z=rng.standard_normal((4,100000))

def simulate(a,L,g,H,gap,cv):
    if gap==a.dte:
        L=L.copy()
        L[1:]=0
    h=L.T@g
    Q=L.T@H@L
    sd=np.linalg.norm(h)
    direction=h/sd if sd else np.zeros(4)
    dn=Z*sd
    dg=dn+.5*Z**2*(direction@Q@direction)
    vol=np.sqrt(sd**2+.5*np.sum(Q*Q))
    x=L@z
    part=g@x+.5*np.sum(x*(H@x),axis=0)
    s=a.spot*(1+x[0])
    assert s.min()>0
    t=(a.dte-gap)/365
    assert t>=0
    base=-a.n*a.spot*x[0]-a.n/2*(a.call1+a.call2)
    def full(basis,iv):
        total=base.copy()
        A=s*np.exp(-a.q*t+basis)
        for j,(k,v) in enumerate([(a.k1,a.iv1),(a.k2,a.iv2)],2):
            if t==0:
                c=np.maximum(s-k,0)
            else:
                K=k*np.exp(-a.rate*t)
                w=v*np.sqrt(t)*(np.exp(x[j]) if iv else 1.)
                d=np.log(A/K)/w+w/2
                c=A*ndtr(d)-K*ndtr(d-w)
            total+=a.n/2*c
        return np.quantile(total,.99)
    joint=full(x[1],True)
    return dict(delta_normal=dn,delta_gamma=dg,partial_symmetric=Z*vol,cornish_fisher=cv*vol,
        partial_mc=np.quantile(part,.99),full_mc=joint,
        basis_full=full(x[1],False) if t else joint,iv_full=full(0.,True) if t else joint)

def run(task):
    a,x,gap,cv=task
    g,H=deriv(a)
    np.testing.assert_allclose([g[0],H[0,0]],[-a.delta*a.spot,-a.gamma*a.spot**2],atol=1e-8)
    out=[]
    for method,lam in [('EW',1.),('EWMA',.94)]:
        L=loading(x,lam)
        vals=simulate(a,L,g,H,gap,cv)
        cov=L@L.T
        out.append(dict(date=a.Index,method=method,n_same=np.isfinite(x[:,1]).sum(),
             **{f'cov{i}{j}':cov[i,j] for i in range(4) for j in range(i+1)},**vals))
    return out

def main():
    from multiprocessing import Pool
    b=pd.read_csv('runs/R011/daily.csv',index_col='date',parse_dates=['date','expiry'])
    x=history(b)
    x.to_csv(OUT/'innovations.csv')
    rates=b.loss_rate.dropna()
    w=np.lib.stride_tricks.sliding_window_view(rates.to_numpy(),250)
    s,k=skew(w,axis=1),kurtosis(w,axis=1)
    cv=Z+(Z**2-1)*s/6+(Z**3-3*Z)*k/24-(2*Z**3-5*Z)*s*s/36
    co=pd.Series(cv,index=rates.index[249:]).reindex(b.index).ffill()
    tasks=[(SimpleNamespace(**a._asdict()),x.iloc[i-249:i+1].to_numpy(),(b.index[i+1]-a.Index).days,co.iloc[i])
           for i,a in enumerate(b.iloc[250:-1].itertuples(),250)]
    rows=[]
    with Pool(6,initializer=init) as pool:
        for i,pair in enumerate(pool.imap(run,tasks,chunksize=8)):
            rows.extend(pair)
            if i%500==0: print(i,flush=True)
    f=pd.DataFrame(rows)
    ref=pd.read_csv('runs/R011/forecasts.csv',parse_dates=['date'])
    p=ref.iloc[:,:10].merge(f,on=['date','method'],validate='1:1')
    np.testing.assert_allclose(p.sigma**2,p.cov00,atol=1e-14)
    p['valid']=p.loss.notna()&p[MODELS].notna().all(axis=1)
    assert p.valid.equals(ref.valid)
    for m in MODELS+EXTRA:
        p[m+'_hit']=(p.loss>p[m]).astype('boolean').where(p.valid)
        if m in MODELS:
            a=p.roll_next
            np.testing.assert_allclose(p.loc[a,m],ref.loc[a,m],atol=1e-8)
    p.to_csv(OUT/'forecasts.csv',index=False)
    print(p.groupby('method')[[m+'_hit' for m in MODELS+EXTRA]].sum().to_string())

if __name__=='__main__':
    for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
        os.environ[key]='1'
    main()
