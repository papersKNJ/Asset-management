"""R014 paired score and coverage comparison against R013 R012 rows."""
from src.filtered_joint import OUT,j
import pandas as pd
import numpy as np

def read(tag,name):
    return pd.read_csv('runs/'+tag+'/'+name+'.csv',index_col='date')
ref=read('R012','forecasts')
new=read('R014','forecasts')
windows=read('R014','windows')
oldstats=pd.read_csv('runs/R013/comparison.csv')
oldstats=oldstats[(oldstats.version=='R012')&(oldstats['sample']=='krx')].set_index(['method','model'])
idx=(np.random.default_rng(42).integers(2503,size=(2000,120,1))+np.arange(21)).reshape(2000,-1)[:,:2503]%2503
rows=[]; changes=[]
for method in ['EW','EWMA']:
    w=ref[ref.method==method]
    mask=w.valid&~w.iv_proxy
    denom=mask.to_numpy()[idx].sum(axis=1)
    p=w[mask]
    assert p.index.equals(windows.index)
    for version in ['strict','cov_only']:
        q=new[(new.method==method)&(new.version==version)]
        assert q.index.equals(p.index)
        assert p[['loss','level','next_date','roll_next']].equals(q[['loss','level','next_date','roll_next']])
        if version=='cov_only':
            np.testing.assert_allclose(q.cov00,p.cov00,atol=1e-13)
            np.testing.assert_allclose(q.cf_factor,p.cornish_fisher*j.Z/p.partial_symmetric,atol=1e-10)
        untouched=(windows.removed==0)|p.roll_next
        if version=='strict':
            untouched&=(windows.spot==250)&(windows.cf==250)
        np.testing.assert_allclose(q.loc[untouched,j.MODELS],p.loc[untouched,j.MODELS],atol=1e-8,rtol=1e-9)
        print(method,version,'unchanged controls',untouched.sum())
        for m in j.MODELS:
            a,c=p[m],q[m]
            h,k=p.loss>a,p.loss>c
            def score(v):
                return (p.loss-v)*((p.loss>v).astype(float)-.01)*1e4/p.level
            s,v=score(a),score(c)
            np.testing.assert_allclose([len(p),h.sum(),h.mean()*100,(a/p.level*1e4).mean(),s.mean()],
                oldstats.loc[(method,m),['n','hits','pct','mean_bp','score_bp']].to_numpy(float),atol=1e-10)
            row=dict(method=method,version=version,model=m,old=h.sum(),new=k.sum(),old_pct=h.mean()*100,
                pct=k.mean()*100,removed=(h&~k).sum(),added=(~h&k).sum(),old_bp=(a/p.level*1e4).mean(),
                new_bp=(c/p.level*1e4).mean(),old_score=s.mean(),new_score=v.mean(),
                deep_old=h[q.deep].sum(),deep_new=k[q.deep].sum(),last250_old=h.tail(250).sum(),last250_new=k.tail(250).sum())
            for metric,delta in [('pp',100*(k.astype(float)-h)),('score',v-s)]:
                arr=delta.reindex(w.index,fill_value=0).to_numpy()
                row[metric+'_lo'],row[metric+'_hi']=np.quantile(arr[idx].sum(axis=1)/denom,[.025,.975])
            rows.append(row)
            changes.append(q[['next_date','method','version','loss','roll_next','deep']].assign(
                model=m,old=a,new=c,new_hit=k,excluded=windows.removed,spot_n=windows.spot,cf_n=windows.cf)[h!=k])
u=pd.DataFrame(rows)
u.to_csv(OUT/'comparison.csv',index=False)
d=pd.concat(changes)
d.to_csv(OUT/'changes.csv')
print(u.round(4).to_string(index=False))
print(d[(d.method=='EWMA')&d.model.isin(['full_mc','cornish_fisher'])].round(4).to_string())
