"""R011: run under P001. Randomization is ex post, not executable."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
out=Path(__file__).parent
files=[Path('runs/'+name+'.csv') for name in ['R002/paths','R007/risk','R007/ledger','R007/summary','R010/cycles']]
for file in files+[Path(__file__)]:
    print(file.name,hashlib.sha256(file.read_bytes()).hexdigest())
p,r,l,ref,c=map(pd.read_csv,files)
l=l[l.group=='X']
n=133
I=np.arange(n)
b=p.groupby('roll').nth(0).set_index('roll').sort_index()
m=p.groupby('roll').size().values-1
cd=b.cd.values
assert len(b)==n and m.min()>10
tick=np.mean(1e4*(np.where(b.call<10,.01,.05)+np.where(b.put<10,.01,.05))/b.Kp)
print('tick',tick)
def matrix():return np.full((n,max(m)+1),np.nan)
P,G,V,H,C,L,F=[matrix() for _ in range(7)]
for i,(roll,g) in enumerate(p.groupby('roll')):
    z=r[r.roll==roll]
    assert np.array_equal(g.date.values[:-1],z.date.values)
    s=g.iloc[0]
    e=m[i]
    for day in [0]+list(range(2,e)):
        j=day or e
        P[i,day]=1e4*(s.call+s.put-(g['fill'].iloc[j] if day else s.pay))/s.Kp
        G[i,day]=z.gamma.iloc[:j].sum()
        V[i,day]=z.vega.iloc[:j].sum()
        H[i,day]=j
        C[i,day]=(pd.Timestamp(g.date.iloc[j])-pd.Timestamp(roll)).days
        L[i,day]=g.alt.iloc[j] if day else 0
        F[i,day]=z.imputed.iloc[:j].sum()
assert np.isfinite(P[I[:,None],np.where((np.arange(P.shape[1])>=2)&(np.arange(P.shape[1])<m[:,None]),np.arange(P.shape[1]),0)]).all()
X=P[:,0]
assert np.allclose(X,l[l.strategy=='XXX'].set_index('roll').loc[b.index].bp)
worst=np.argsort(X)[:7]
def original(key):
    a=l[l.strategy==key].set_index('roll').loc[b.index]
    t=np.where(a.day>0,a.sessions,0)
    assert (t<m).all()
    for mat,col in [(P,'bp'),(G,'gamma'),(V,'vega'),(L,'alt')]:
        assert np.allclose(mat[I,t],a[col],atol=1e-7,rtol=0)
    assert np.allclose(P[I,t]-X,c[c.strategy==key].set_index('roll').loc[b.index].effect)
    return t
def draw(t,rng,size,kind,idx=I):
    # iid permutations; reject complete draws infeasible for any early buyback.
    a=rng.permuted(np.broadcast_to(t,(size,len(t))),axis=1)
    if kind=='count':
        return np.where(a>0,rng.integers(2,m[idx],size=a.shape),0)
    if kind in ('held','risk'):
        active=np.empty_like(a,dtype=bool)
        for e in np.unique(m[idx]):
            mask=m[idx]==e
            active[:,mask]=rng.permuted(np.broadcast_to(t[mask]>0,(size,mask.sum())),axis=1)
        values=a[a>0]
        a.fill(0)
        a[active]=values
    return a[(a<m[idx]).all(axis=1)]
def exposure(a,idx=I):
    return np.stack([mat[idx,a].sum(axis=-1) for mat in (G,V)],axis=-1)

def swaps(t,seed):
    rng=np.random.default_rng(seed)
    d=t.tolist()
    limits=m.tolist()
    a=np.empty((10000,n),dtype=np.int16)
    valid=changed=0
    for block in range(101):
        count=10000 if block==0 else 13300
        pairs=rng.integers([n,n-1],size=(count,2)).tolist()
        for k,(i,j) in enumerate(pairs,1):
            j+=j>=i
            if d[j]<limits[i] and d[i]<limits[j]:
                valid+=1
                changed+=d[i]!=d[j]
                d[j],d[i]=d[i],d[j]
            if block and k%n==0:a[(block-1)*100+k//n-1]=d
    return a,valid/1340000,changed/1340000
def iid(t,seed,kind,idx=I,size=10000):
    rng=np.random.default_rng(seed)
    data=[]
    draws=kept=0
    while kept<size:
        batch=8000 if kind=='risk' else size
        a=draw(t,rng,batch,kind,idx)
        draws+=batch
        if kind=='risk':
            a=a[(abs(exposure(a,idx)/exposure(t,idx)-1)<=.01).all(axis=1)]
        data.append(a)
        kept+=len(a)
        if draws>4000000:raise ValueError('insufficient eligible schedules')
    return np.concatenate(data)[:size],kept/draws
def tail(x):return np.partition(x,6,axis=-1)[...,:7].mean(axis=-1)
def measures(a,t,idx=I):
    y=P[idx,a]
    nav=np.cumprod(1+cd[idx]+y/1e4,axis=1)
    dn=np.sqrt(np.mean(np.minimum(y,0)**2,axis=1))
    w=np.argsort(X[idx])[:7]
    return pd.DataFrame(dict(tail=tail(y),fixed7=y[:,w].mean(axis=1),defended=(y[:,w]>X[idx][w]+1e-7).sum(axis=1),
        avg=y.mean(axis=1),held=H[idx,a].mean(axis=1),calendar=C[idx,a].mean(axis=1),
        gamma=G[idx,a].sum(axis=1),vega=V[idx,a].sum(axis=1),alts=L[idx,a].sum(axis=1),
        imputed=F[idx,a].sum(axis=1),changes=(a!=t).sum(axis=1),hits=(a>0).sum(axis=1),
        cagr=100*(nav[:,-1]**(12/len(idx))-1),mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav,axis=1))-1).min(axis=1),
        sortino=np.divide(np.sqrt(12)*y.mean(axis=1),dn,out=np.full(len(y),np.nan),where=dn>1e-12)))
records=[];checks=[];drops=[];cases=[];series={}
def compare(key,kind,t,a,seed,accept=1,move=np.nan,idx=I):
    assert (a<m[idx]).all()
    if kind not in ['actual','XXX','fixed3','fixed_mean','count']:
        assert (np.sort(a,axis=1)==np.sort(t)).all()
    if kind in ['held','risk']:
        assert (np.sort(H[idx,a],axis=1)==np.sort(H[idx,t])).all()
    if kind=='count':assert ((a>0).sum(axis=1)==(t>0).sum()).all()
    if kind=='risk':assert np.max(abs(exposure(a,idx)/exposure(t,idx)-1))<=.01
    z=measures(a,t,idx)
    act=measures(t[None,:],t,idx).iloc[0]
    if kind=='actual':
        expected=ref[(ref.group=='X')&(ref.strategy==key)].iloc[0]
        for col in ['cagr','mdd','sortino','held','gamma','vega','hits']:assert abs(z[col].iloc[0]-expected[col])<1e-7
    med=z.median()
    records.append(dict(strategy=key,control=kind,seed=seed,N=len(a),**med.to_dict(),delta=act['tail']-med['tail'],
        q05=z['tail'].quantile(.05),q95=z['tail'].quantile(.95),pct=100*(z['tail']<act['tail']-1e-8).mean(),
        tied_pct=100*(abs(z['tail']-act['tail'])<1e-8).mean(),fixed7_pct=100*(z.fixed7<act.fixed7-1e-8).mean(),
        mean_diff=act.avg-med.avg))
    if len(z)==1:return
    checks.append(dict(strategy=key,control=kind,seed=seed,accept=accept,move=move,fixed=(a==t).all(axis=0).sum(),
        unique=len(np.unique(a,axis=0)),min_gamma=z.gamma.min(),max_gamma=z.gamma.max(),min_vega=z.vega.min(),max_vega=z.vega.max(),
        lag1=z['tail'].autocorr(),usable=z.sortino.notna().sum(),mean_tail=z['tail'].mean()))
    if seed!=4018 or len(idx)!=n:return
    series[key+'_'+kind]=a.astype(np.int8)
    y=P[I,a]
    for i in worst:
        cases.append(dict(strategy=key,control=kind,roll=b.index[i],xxx=X[i],actual=P[i,t[i]],actual_day=t[i],
            exit_prob=np.mean(a[:,i]>0),improve_prob=np.mean(y[:,i]>X[i]+1e-7),median_bp=np.median(y[:,i])))
    for count in [1,3]:
        removed=np.argsort(P[I,t]-X)[-count:]
        keep=np.setdiff1d(I,removed)
        tr=tail(y[:,keep])
        at=tail(P[keep,t[keep]])
        drops.append(dict(strategy=key,control=kind,drop=count,actual=at,control_median=np.median(tr),delta=at-np.median(tr),q95=np.quantile(tr,.95)))
for key in ['S1','S0']:
    t=original(key)
    for name,schedule in [('actual',t),('XXX',np.zeros(n,int)),('fixed3',np.full(n,3)),('fixed_mean',np.full(n,round(H[I,t].mean())))]:
        compare(key,name,t,schedule[None,:],4018)
    for seed in [4018,8018]:
        for kind in ['count','timing','held','risk']:
            if kind=='timing':a,acc,move=swaps(t,seed)
            else:
                a,acc=iid(t,seed,kind)
                move=np.nan
            compare(key,kind,t,a,seed,acc,move)
    idx=np.delete(I,np.argmax(P[I,t]-X))
    for kind in ['timing','held','risk']:
        a,acc=iid(t[idx],4018,kind,idx)
        compare(key,kind+'_refit1',t[idx],a,4018,acc,idx=idx)
np.savez_compressed(out/'assignments.npz',**series)
summary=pd.DataFrame(records)
for name,data in [('summary',records),('checks',checks),('drops',drops),('worst7',cases)]:
    pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
print(summary[summary.seed==4018][['strategy','control','tail','delta','q95','pct','fixed7','defended','avg','held','gamma','vega','alts','changes','cagr','mdd','sortino']].round(2).to_string(index=False))
