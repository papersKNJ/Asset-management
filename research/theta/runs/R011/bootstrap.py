"""Block resampling with fresh feasible permutations. From P001 directory."""
from pathlib import Path
import pandas as pd
import numpy as np
out=Path(__file__).parent
p=pd.read_csv('runs/R002/paths.csv')
l=pd.read_csv('runs/R007/ledger.csv')
l=l[l.group=='X']
n=133
m=p.groupby('roll').size().values-1
P=np.full((n,m.max()+1),np.nan)
for i,(_,g) in enumerate(p.groupby('roll')):
    a=g.iloc[0]
    P[i,0]=1e4*(a.call+a.put-a.pay)/a.Kp
    P[i,2:m[i]]=1e4*(a.call+a.put-g['fill'].values[2:-1])/a.Kp
def tail(y):return np.partition(y,6,axis=1)[:,:7].mean(axis=1)
def permutations(t,limits,size,rng):
    # Longest durations first. Eligible sets are nested; each feasible
    # assignment has the same probability for labelled days.
    long=np.sort(t[t>=limits.min()])[::-1]
    short=t[t<limits.min()]
    result=np.full((size,len(t)),-1,dtype=np.int16)
    for d in long:
        weights=rng.random(result.shape)
        weights[(result!=-1)|(limits<=d)]=-1
        slot=weights.argmax(axis=1)
        assert (weights[np.arange(size),slot]>=0).all()
        result[np.arange(size),slot]=d
    result[result==-1]=rng.permuted(np.broadcast_to(short,(size,len(short))),axis=1).ravel()
    return result
rng=np.random.default_rng(14018)
blocks=rng.integers(n,size=(2000,n))
for j in range(1,n):
    blocks[:,j]=np.where(rng.random(len(blocks))<1/3,blocks[:,j],(blocks[:,j-1]+1)%n)
schedules=np.load(out/'assignments.npz')
checks=[]
for key in ['S1','S0']:
    t=l[l.strategy==key].sort_values('roll')
    a=np.where(t.day>0,t.sessions,0)
    idx=np.arange(n)
    assert np.allclose(P[idx,a],t.bp)
    x=P[:,0]
    actual=tail(P[idx,a][None,:])[0]
    worst=np.argsort(x)[:7]
    print(key,'actual',actual)
    for name in ['count','timing','held','risk','permuted']:
        sh=permutations(a,m,10000,rng) if name=='permuted' else schedules[key+'_'+name]
        mat=P[idx,sh]
        assert np.isfinite(mat).all()
        d=tail(mat)
        effect=mat[:,worst]-x[worst]
        fixed=mat[:,worst].mean(axis=1)
        print(name,np.median(d),np.mean(d>=actual),np.mean((effect>0).sum(axis=1)>=5),np.mean(fixed>=P[idx,a][worst].mean()),np.median(fixed)-x[worst].mean())
        checks.append(dict(strategy=key,name=name,tail=np.median(d),equal_or_better=np.mean(d>=actual),at_least5=np.mean((effect>0).sum(axis=1)>=5),fixed_equal_or_better=np.mean(fixed>=P[idx,a][worst].mean()),fixed_gain=np.median(fixed)-x[worst].mean()))
    boot=[]
    for ind in blocks:
        sh=permutations(a[ind],m[ind],251,rng)
        boot.append(tail(P[ind,a[ind]][None,:])[0]-np.median(tail(P[ind,sh])))
    print('bootstrap',np.percentile(boot,[2.5,50,97.5]))
    pd.DataFrame({'delta_bp':boot}).to_csv(out/(key+'_boot.csv'),index=False)
pd.DataFrame(checks).to_csv(out/'confirm.csv',index=False)
