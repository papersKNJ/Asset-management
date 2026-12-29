"""Matched 99% VaR comparisons, R004/R011/R012."""
from src.joint_risk import OUT,MODELS,EXTRA
import pandas as pd
import numpy as np

def read(tag,name='forecasts'):
    return pd.read_csv('runs/'+tag+'/'+name+'.csv',parse_dates=['date']).set_index('date')
b=read('R011','daily')
data={t:read(t) for t in ['R004','R011','R012']}
f=data['R012']
for t,a in data.items():
    assert a[['next_date','method','loss','valid','level','roll_next','iv_proxy']].equals(
        f[['next_date','method','loss','valid','level','roll_next','iv_proxy']])
assert np.isfinite(f[[m for m in MODELS+EXTRA if m!='cornish_fisher']]).all().all()
deep=b.spot/((b.k1+b.k2)/2)-1>.05
cases=read('R011','expiry5').index
rows=[]
changes=[]
blocks=[]
rng=np.random.default_rng(42)
idx=(rng.integers(0,2503,(2000,120,1))+np.arange(21)).reshape(2000,-1)[:,:2503]%2503
for method in ['EW','EWMA']:
    w=f[f.method==method]
    p=w[w.valid]
    assert len(p)==2426 and p.index.equals(w.index[w.valid])
    denom=w.valid.to_numpy()[idx].sum(axis=1)
    d=deep.loc[p.index]
    masks=dict(all=p.valid,deep=d,expiry=p.roll_next,live=~p.roll_next,krx=~p.iv_proxy,
               proxy=p.iv_proxy,deep_expiry=d&p.roll_next,last250=p.index>=p.index[-250],
               five=p.index.isin(cases))
    for m in MODELS:
        variants={tag:a.loc[(a.method==method)&a.valid,m] for tag,a in data.items()}
        if m=='full_mc':
            variants.update({col:p[col] for col in EXTRA})
        def stats(x):
            hit=p.loss>x
            score=(p.loss-x)*(hit.astype(float)-.01)*1e4/p.level
            return hit,score
        base=variants['R011']
        h0,s0=stats(base)
        for tag,x in variants.items():
            h,s=stats(x)
            for sample,mask in masks.items():
                a,c=h0[mask],h[mask]
                rows.append(dict(method=method,model=m,version=tag,sample=sample,n=len(c),
                  hits=c.sum(),pct=100*c.mean(),mean_bp=(x/p.level*1e4)[mask].mean(),score_bp=s[mask].mean(),
                  removed_vs_11=(a&~c).sum(),added_vs_11=(~a&c).sum(),negative=(x[mask]<0).sum()))
            if tag=='R012':
                changes.append(p[['next_date','loss','iv_proxy','roll_next','method']].assign(
                    model=m,deep=d,R004=variants['R004'],R011=base,R012=x,hit12=h,
                    basis_only=p.basis_full if m=='full_mc' else np.nan,
                    iv_only=p.iv_full if m=='full_mc' else np.nan)[(h!=h0)|(h!=(p.loss>variants['R004']))])
                for prior in ['R004','R011']:
                    hp,sp=stats(variants[prior])
                    for metric,v in [('pp',100*(h.astype(float)-hp)),('score_bp',s-sp)]:
                        arr=v.reindex(w.index,fill_value=0).to_numpy()
                        lo,hi=np.quantile(arr[idx].sum(axis=1)/denom,[.025,.975])
                        blocks.append([method,m,prior,metric,v.mean(),lo,hi])
u=pd.DataFrame(rows)
u.to_csv(OUT/'comparison.csv',index=False)
pd.concat(changes).to_csv(OUT/'changes.csv')
ci=pd.DataFrame(blocks,columns='method model prior metric change low high'.split())
ci.to_csv(OUT/'intervals.csv',index=False)
print(u[(u['sample']=='all')&((u.method=='EWMA')|(u.version=='R012'))].round(4).to_string(index=False))
print(u[(u['sample'].isin(['deep','krx','proxy','expiry','last250']))&(u.method=='EWMA')&(u.model=='full_mc')].round(3).to_string(index=False))
print(ci[(ci.method=='EWMA')&ci.model.isin(['cornish_fisher','full_mc'])].round(4).to_string(index=False))
print(w.n_same.min(),w.n_same.max(),w.roll_next.sum())
