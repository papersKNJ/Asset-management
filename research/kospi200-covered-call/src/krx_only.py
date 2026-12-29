"""R013: evaluate frozen forecasts on matched two-leg exchange IV dates."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.empirical import MODELS
out=Path('runs/R013')
tags=['R004','R011','R012']
def read(tag,name):
    return pd.read_csv(Path('runs')/tag/(name+'.csv'),index_col='date')
legs=read('R004','legs')
for col in ['strike','iv','iv_source']:
    assert legs[col].equals(read('R011','legs')[col])
assert legs.groupby(level=0).strike.nunique().eq(2).all()
assert legs.groupby(level=0).size().eq(2).all()
count=(legs.iv_source.eq('krx')&legs.iv.gt(0)&np.isfinite(legs.iv)).groupby(level=0).sum()
b=read('R011','daily')
deep=b.spot>1.05*(b.k1+b.k2)/2
five=read('R011','expiry5').index
f={tag:read(tag,'forecasts') for tag in tags}
cols=['next_date','method','loss','level','valid','roll_next','iv_proxy']
for a in f.values():
    assert a[cols].equals(f['R004'][cols])
    assert (a.iv_proxy==count.reindex(a.index).lt(2)).all()
    assert a.index.isin(count.index).all()
rows=[]; diffs=[]; changes=[]
for method in ['EW','EWMA']:
    data={t:a[a.method==method] for t,a in f.items()}
    p=data['R004']
    assert p.index.is_unique and p.index.equals(b.index[250:-1])
    mask=p.valid & count.loc[p.index].eq(2)
    assert mask.sum()==2378 and p.valid.sum()==2426
    if method=='EWMA':
        audit=p.loc[p.valid,['next_date','roll_next','loss']].assign(krx_legs=count,deep=deep)
        audit['selected5']=audit.index.isin(five)
        audit.to_csv(out/'sample.csv')
        print(audit.groupby('krx_legs').agg({'deep':['size','sum'],'roll_next':'sum','selected5':'sum'}))
        print(audit[mask.loc[audit.index]].next_date.iloc[[0,-1]])
    n=len(p)
    idx=(np.random.default_rng(42).integers(n,size=(2000,(n+20)//21,1))+np.arange(21)).reshape(2000,-1)[:,:n]%n
    denom=mask.to_numpy()[idx].sum(axis=1)
    for m in MODELS:
        vals={}
        for tag,a in data.items():
            x=a[m]
            h=p.loss>x
            assert np.array_equal(h[p.valid],a.loc[p.valid,m+'_hit'])
            s=(p.loss-x)*(h.astype(float)-.01)*1e4/p.level
            vals[tag]=(h,s)
            for key,use in [('krx',mask),('proxy',p.valid&~mask),('krx_deep',mask&deep.loc[p.index]),('krx_expiry',mask&p.roll_next)]:
                rows.append(dict(method=method,model=m,version=tag,sample=key,n=use.sum(),hits=h[use].sum(),
                    pct=100*h[use].mean(),mean_bp=(x/p.level*1e4)[use].mean(),score_bp=s[use].mean()))
        for new,old in [('R011','R004'),('R012','R004'),('R012','R011')]:
            h,s=vals[new]
            a,c=vals[old]
            change=mask&(h!=a)
            changes.append(p.loc[change,['next_date','loss']].assign(method=method,model=m,new=new,old=old,
                old_limit=data[old][m],new_limit=data[new][m],new_hit=h,deep=deep))
            row=dict(method=method,model=m,new=new,old=old,removed=(mask&a&~h).sum(),added=(mask&~a&h).sum())
            for metric,v in [('pp',100*(h.astype(float)-a)),('bp',s-c)]:
                est=v.where(mask,0).to_numpy()[idx].sum(axis=1)/denom
                row[metric]=v[mask].mean()
                row[metric+'_lo'],row[metric+'_hi']=np.quantile(est,[.025,.975])
            diffs.append(row)
u=pd.DataFrame(rows)
key=['method','model','version','sample']
ref=pd.read_csv('runs/R012/comparison.csv').set_index(key)
expected=u[u['sample'].isin(['krx','proxy'])].set_index(key)
np.testing.assert_allclose(expected,ref.loc[expected.index,expected.columns],atol=1e-10)
u.to_csv(out/'comparison.csv',index=False)
pd.concat(changes).to_csv(out/'changes.csv')
d=pd.DataFrame(diffs)
d.to_csv(out/'paired.csv',index=False)
print(d[(d.method=='EWMA')&d.model.isin(['full_mc','cornish_fisher'])].round(5).to_string(index=False))
print(u[(u.method=='EWMA')&(u['sample']=='krx_deep')&u.model.isin(['full_mc','cornish_fisher'])].to_string(index=False))
