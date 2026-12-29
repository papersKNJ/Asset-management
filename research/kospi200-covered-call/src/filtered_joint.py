"""R014: filter lagged changes inside each original 250-session window."""
import os
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew,kurtosis
from src import joint_risk as j
from src.risk.lee import Z
OUT=Path('runs/R014')

def cv(y):
    s,k=skew(y),kurtosis(y)
    return Z+(Z**2-1)*s/6+(Z**3-3*Z)*k/24-(2*Z**3-5*Z)*s*s/36

def worker(task):
    a,x,ok,gap,c0,c1=task
    g,H=j.deriv(a)
    x[~ok,1:]=np.nan
    rows=[]
    for method,lam in [('EW',1.),('EWMA',.94)]:
        L=j.loading(x,lam)
        w=lam**np.arange(249,-1,-1)
        for version,c in [('cov_only',c0),('strict',c1)]:
            if version=='strict':
                L[0,0]=np.sqrt(np.average(x[ok,0]**2,weights=w[ok]))
            cov=L@L.T
            vals=j.simulate(a,L,g,H,gap,c)
            rows.append(dict(date=a.Index,method=method,version=version,cf_factor=c,
                **{f'cov{i}{k}':cov[i,k] for i in range(4) for k in range(i+1)},**vals))
    return rows

def main():
    from multiprocessing import Pool
    b=pd.read_csv('runs/R011/daily.csv',index_col='date',parse_dates=['date','expiry'])
    legs=pd.read_csv('runs/R004/legs.csv',parse_dates=['date'])
    clean=(legs.iv_source.eq('krx')&legs.iv.gt(0)).groupby(legs.date).sum().eq(2)
    assert clean.equals(~b.iv_proxy)
    pair=clean&clean.shift(fill_value=False)
    x=j.history(b)
    sample=pd.read_csv('runs/R013/sample.csv',index_col='date',parse_dates=['date'])
    sample=sample[sample.krx_legs==2]
    assert len(sample)==2378
    ids=b.index.get_indexer(sample.index)
    assert ids.min()>=250
    tasks=[]; stats=[]
    for i in ids:
        a=next(b.iloc[[i]].itertuples())
        sl=slice(i-249,i+1)
        ok=pair.iloc[sl].to_numpy()
        same=x.basis.iloc[sl].notna().to_numpy()
        loss=b.loss_rate.iloc[sl][ok].dropna().to_numpy()
        old=b.loss_rate.iloc[:i+1].dropna().tail(250).to_numpy()
        assert len(old)==250 and clean.iloc[i]
        tasks.append((SimpleNamespace(**a._asdict()),x.iloc[sl].to_numpy(copy=True),ok,
            (b.index[i+1]-a.Index).days,cv(old),cv(loss)))
        stats.append(dict(date=a.Index,start=b.index[i-249],original=same.sum(),joint=(ok&same).sum(),
            removed=(same&~ok).sum(),spot=ok.sum(),cf=len(loss),proxy_days=(~clean.iloc[sl]).sum()))
    stats=pd.DataFrame(stats)
    stats.to_csv(OUT/'windows.csv',index=False)
    print(stats.describe().to_string(),flush=True)
    rows=[]
    with Pool(6,initializer=j.init) as pool:
        for i,res in enumerate(pool.imap(worker,tasks,chunksize=6)):
            rows.extend(res)
            if i%500==0: print(i,flush=True)
    p=pd.DataFrame(rows).merge(sample.reset_index()[['date','next_date','loss','roll_next','deep']],on='date',validate='m:1')
    p['level']=p.date.map(b.nav)
    assert np.isfinite(p[j.MODELS+['level','loss']]).all().all()
    for m in j.MODELS:
        p[m+'_hit']=p.loss>p[m]
    p.to_csv(OUT/'forecasts.csv',index=False)
    print(p.groupby(['method','version'])[[m+'_hit' for m in j.MODELS]].sum().to_string())

if __name__=='__main__':
    for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
        os.environ[key]='1'
    main()
