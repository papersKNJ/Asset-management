"""R011 matched comparisons and numerical checks. Run from P002."""
import numpy as np
import pandas as pd
from src.forward_risk import BASE,OUT,MODELS,G,greeks
from src.risk.lee import forecast

def read(d,name):
    return pd.read_csv(d/(name+'.csv'),parse_dates=['date']).set_index('date')

b=read(OUT,'daily')
o=read(BASE,'daily')
assert b.index.equals(o.index)
deep=b.spot/((b.k1+b.k2)/2)-1>.05
r=read(BASE,'forecasts')
f=read(OUT,'forecasts')
assert r[['method','next_date','loss','level','valid']].equals(f[['method','next_date','loss','level','valid']])
print('basis',b.basis_bp.describe(),'negative deltas',sum(b.delta<0))
rows=[]
for name,mask in [('all',b.n>0),('deep',deep),('expiry',b.roll.shift(-1,fill_value=False))]:
    for g in G:
        x=o.loc[mask,g]
        y=b.loc[mask,g]
        rows.append([name,g,len(x),x.mean(),y.mean(),(y-x).abs().mean(),(y-x).abs().median(),(y-x).abs().max()])
gs=pd.DataFrame(rows,columns='sample greek n old new mae median_abs max_abs'.split())
print(gs.head().to_string(index=False))
gs.to_csv(OUT/'greeks_comparison.csv',index=False)
rng=np.random.default_rng(42)
idx=(rng.integers(0,2503,(2000,120,1))+np.arange(21)).reshape(2000,-1)[:,:2503]%2503
rows=[]
flips=[]
cases=pd.read_csv('runs/R010/tables/cases.csv',parse_dates=['date']).set_index('date')
cases=cases.loc[cases.selected,['expiry','close_loss','black_loss','parity_loss','var']]
for method in ['EW','EWMA']:
    w=f[f.method==method]
    valid=w.valid.to_numpy()
    den=valid[idx].sum(axis=1)
    p=w[w.valid]
    z=r[(r.method==method)&r.valid]
    d=deep.loc[p.index]
    assert len(p)==2426 and d.sum()==56
    for m in MODELS:
        x,y=z[m],p[m]
        h,j=p.loss>x,p.loss>y
        assert np.array_equal(j,p[m+'_hit']) and np.array_equal(h,z[m+'_hit'])
        diff=(j.astype(int)-h.astype(int)).reindex(w.index,fill_value=0).to_numpy()
        lo,hi=np.quantile(diff[idx].sum(axis=1)/den*100,[.025,.975])
        def score(v):
            return ((p.loss-v)*((p.loss>v).astype(float)-.01)/p.level*1e4)
        for name,mask in [('all',p.valid),('deep',d),('expiry',p.roll_next),('deep_expiry',d&p.roll_next),('nondeep',~d)]:
            a,c=h[mask],j[mask]
            rows.append(dict(method=method,model=m,sample=name,n=len(a),old_hits=a.sum(),new_hits=c.sum(),
                removed=(a&~c).sum(),added=(~a&c).sum(),old_pct=a.mean()*100,new_pct=c.mean()*100,
                change_pp=(c.mean()-a.mean())*100,lo_pp=lo if name=='all' else None,hi_pp=hi if name=='all' else None,
                old_var_bp=(x/p.level*1e4)[mask].mean(),new_var_bp=(y/p.level*1e4)[mask].mean(),
                abs_change_bp=((y-x).abs()/p.level*1e4)[mask].mean(),score_old_bp=score(x)[mask].mean(),
                score_new_bp=score(y)[mask].mean(),negative_old=(x[mask]<0).sum(),negative_new=(y[mask]<0).sum()))
        flips.append(p[['next_date','method','loss','roll_next']].assign(model=m,old=x,new=y,new_hit=j,deep=d,
                     basis_bp=b.basis_bp,mad=b.mad,old_delta=o.delta,new_delta=b.delta,old_gamma=o.gamma,new_gamma=b.gamma)[h!=j])
        if method=='EWMA':
            cases[m+'_old']=x/b.n
            cases[m+'_new']=y/b.n
            cases[m+'_hit']=j
            np.testing.assert_allclose(cases.close_loss,(p.loss/b.n).loc[cases.index])
np.testing.assert_allclose(cases['var'],cases.cornish_fisher_old)
cases.to_csv(OUT/'expiry5.csv')
print(cases[['expiry','close_loss','var','cornish_fisher_new','full_mc_old','full_mc_new']])
u=pd.DataFrame(rows)
u.to_csv(OUT/'comparison.csv',index=False)
print(u[(u['sample']=='all')|((u.method=='EWMA') & u['sample'].isin(['deep','deep_expiry']))].round(4).to_string(index=False))
sw=pd.concat(flips)
sw.to_csv(OUT/'changes.csv')
print(sw[(sw.method=='EWMA') & sw.model.isin(['full_mc','cornish_fisher'])].round(5).to_string())
# Compare to original 100k path implementation on expiry cases, changes and regular dates.
ret=b.spot.pct_change()
test=cases.index.union(sw.index.unique()).union(p.index[::200]).union(b.index[b.delta<0].intersection(p.index))
for t in test:
    book=next(b.loc[[t]].itertuples())
    gap=(b.index[b.index.get_loc(t)+1]-t).days
    fresh=forecast(book,book.spot,[book.k1,book.k2],[book.iv1,book.iv2],book.dte,gap,book.rate,book.q,
                   ret.loc[:t].tail(250),b.loss_rate.loc[:t].dropna().tail(250))
    for row in f.loc[[t]].itertuples():
        for m in MODELS:
            np.testing.assert_allclose(getattr(row,m),fresh[row.method][m],atol=1e-8,rtol=1e-9)
print('full simulation checked',len(test))
a=pd.read_csv(OUT/'legs.csv',parse_dates=['date','expiry'])
def price(**kwargs):
    return greeks(a.assign(**kwargs),a.q).theory
for field,g,h,scale in [('spot','delta',.0001,1),('iv','vega',.000001,.01),('rate','rho',.000001,.01),
                         ('expiry','theta',.0001,-1)]:
    step=pd.Timedelta(days=h) if field=='expiry' else h
    est=(price(**{field:a[field]+step})-price(**{field:a[field]-step}))*scale/(2*h)
    print(g,(est-a[g]).abs().max())
    np.testing.assert_allclose(est,a[g],atol=1e-7,rtol=1e-6)
est=(greeks(a.assign(spot=a.spot+.0001),a.q).delta-greeks(a.assign(spot=a.spot-.0001),a.q).delta)/.0002
print('gamma',(est-a.gamma).abs().max())
np.testing.assert_allclose(est,a.gamma,atol=1e-7,rtol=1e-6)
# Post-hoc sensitivity. Keep paired dates and forecasts unchanged.
checks=[]
for method in ['EW','EWMA']:
    p=f[(f.method==method)&f.valid]
    z=r[(r.method==method)&r.valid]
    for m in MODELS:
        for name,mask in [('floor_zero',p.valid),('basis_le_100bp',b.loc[p.index,'basis_bp'].abs()<=100),
                          ('krx_iv',~p.iv_proxy),('last250valid',p.index>=p.index[-250])]:
            x,y=z.loc[mask,m],p.loc[mask,m]
            if name=='floor_zero':
                x,y=x.clip(lower=0),y.clip(lower=0)
            loss=p.loc[mask,'loss']
            checks.append([method,m,name,len(x),(loss>x).sum(),(loss>y).sum()])
check=pd.DataFrame(checks,columns='method model check n old_hits new_hits'.split())
check.to_csv(OUT/'sensitivity.csv',index=False)
print(check[(check.method=='EWMA')&check.model.isin(['cornish_fisher','full_mc'])].to_string(index=False))
print(b.loc[b.basis_bp.abs().nlargest(4).index,['spot','A','F','basis_bp','mad','dte']])
print('missing',b.nav.isna().sum(),len(w)-w.loss.count(),b.iv_proxy.sum(),p.next_date.min(),p.next_date.max())
x=b.loc[cases.index]
cap=x.spot-(x.k1+x.k2+x.call1+x.call2)/2
np.testing.assert_allclose(cap,cases.full_mc_new,atol=1e-9)
np.testing.assert_allclose(cap-b.interest.shift(-1).loc[x.index]/x.n,cases.black_loss,atol=1e-9)
print('expiry bridge max error',(cap-cases.full_mc_new).abs().max())
