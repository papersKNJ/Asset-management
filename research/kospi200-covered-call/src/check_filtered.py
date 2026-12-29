"""Separate CF window changes and check strict covariance by rolling sums."""
from src.filtered_joint import OUT,j,Z
import pandas as pd
import numpy as np
from scipy.stats import skew,kurtosis
def read(fn):
    return pd.read_csv(fn,index_col='date')
b=read('runs/R011/daily.csv')
x=read('runs/R012/innovations.csv')
q=read(OUT/'forecasts.csv')
win=read(OUT/'windows.csv')
r=read('runs/R012/forecasts.csv')
ok=~(b.iv_proxy|b.iv_proxy.shift(fill_value=True))
joint=ok&~b.roll
assert (joint.rolling(250).sum().loc[win.index]==win.joint).all()
assert (ok.rolling(250).sum().loc[win.index]==win.spot).all()
def moments(loss):
    z=np.lib.stride_tricks.sliding_window_view(loss.values,250)
    a=skew(z,axis=1,nan_policy='omit')
    k=kurtosis(z,axis=1,nan_policy='omit')
    return pd.Series(Z+(Z**2-1)*a/6+(Z**3-3*Z)*k/24-(2*Z**3-5*Z)*a*a/36,index=loss.index[249:]).reindex(win.index)
fixed=moments(b.loss_rate)
filtered=moments(b.loss_rate.where(ok))
summary=[]
for method,lam in [('EW',1.),('EWMA',.94)]:
    p=r[(r.method==method)&r.valid&~r.iv_proxy]
    a=q[(q.method==method)&(q.version=='strict')]
    def roll(v):
        return pd.Series(np.convolve(v.fillna(0).values,lam**np.arange(250),mode='valid'),index=v.index[249:]).loc[a.index]
    scale=roll((x.spot**2).where(ok))/roll(ok.astype(float))
    ratio=np.sqrt(scale/(roll((x.spot**2).where(joint))/roll(joint.astype(float))))
    errors=[]
    for i in range(4):
        for k in range(i+1):
            val=roll((x.iloc[:,i]*x.iloc[:,k]).where(joint))/roll(joint.astype(float))
            if i==0: val*=ratio
            if k==0: val*=ratio
            errors.append((val-a[f'cov{i}{k}']).abs().max())
    print(method,'max covariance error',max(errors))
    assert max(errors)<1e-12
    np.testing.assert_allclose(filtered,a.cf_factor,atol=1e-9)
    for label,v in [('R013',p.cornish_fisher),('new_sd',a.partial_symmetric*p.cornish_fisher/p.partial_symmetric),
                    ('fixed250',a.partial_symmetric*fixed/Z),('strict',a.cornish_fisher)]:
        h=p.loss>v
        summary.append([method,label,h.sum(),(v/p.level*1e4).mean(),((p.loss-v)*(h.astype(float)-.01)*1e4/p.level).mean()])
s=pd.DataFrame(summary,columns=['method','stage','hits','mean_bp','score_bp'])
s.to_csv(OUT/'cf_bridge.csv',index=False)
print(s.to_string(index=False))
