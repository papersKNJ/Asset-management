"""R018. Target holdings for momentum/downside beta sorts and industry overlays."""
from sort17 import ROOT,S,np,pd,tags,targets
R=ROOT/'runs/R018'
D=S/'R018'
def panel():
    z=pd.read_csv(S/'R017/panel.csv',dtype={'ticker':str,'industry':str})
    assert not z.duplicated(['signal','ticker']).any()
    assert (z.signal<z.entry).all() and (z.entry<z.exit).all()
    u=z.dropna(subset=['mom']).sort_values(['signal','ticker'])
    assert np.isfinite(u[['beta','downside','ret','supplemental_premium']]).all().all()
    q=u.dropna(subset=['industry'])
    assert q.industry.str.fullmatch('[0-9]{3}').all() and (q['last']<q.signal).all()
    return u
def bucket(x,k=5):
    return np.argsort(np.argsort(x,kind='stable'))*k//len(x)
def order(mom,down,k=5):
    m=bucket(mom,k);d=np.zeros(len(m),int)
    for i in range(k):d[m==i]=bucket(down[m==i])
    idx=m*5+d
    selection=np.eye(k*5)[idx]
    n=selection.sum(0)
    assert n.min()>0
    return m,d,selection/n,n
def neutral(w,codes):
    unique,ids=np.unique(codes,return_inverse=True)
    ind=np.eye(len(unique))[ids]
    cnt=ind.sum(0)
    excess=ind.T@w-cnt[:,None]/len(w)
    new=w-(excess/cnt[:,None])[ids]
    assert np.max(abs(ind.T@new-cnt[:,None]/len(w)))<1e-12
    return new,ind,unique,excess

def evaluate(g,case):
    g=g.sort_values('ticker')
    n=len(g);k=2 if case.startswith('half') else 5
    mom=g.mom.to_numpy()
    if case=='relative':mom=mom-g.groupby('sector').mom.transform('mean').values
    m,d,w,counts=order(mom,g.downside.values,k)
    cols=[f'M{i+1}D{j+1}' for i in range(k) for j in range(5)]
    x=g.ret.values*1e4;beta=g.beta.values
    p=g.supplemental_premium.iloc[0]*1e4
    meta=dict(signal=g.signal.iloc[0],entry=g.entry.iloc[0],exit=g.exit.iloc[0],observed=g.observed.iloc[0],
              scenario=case,n=n,market_excess=p)
    holdings=sectors=None
    if case=='full':
        variants=[('full',w)]
    else:
        codes=g.industry.values if case=='detail' else g.sector.values
        wn,ind,unique,excess=neutral(w,codes)
        variants=[('paired',w),('neutral',wn)] if case=='base' else [('half_before',w),('half_after',wn)] if case=='half' else [(case,wn)]
        if case=='base':
            # The corner contrast is M5D5 - M5D1 - M1D5 + M1D1.
            signed=np.array([1,-1,-1,1])
            where=[0,4,20,24]
            g0=w[:,where]@signed;g1=wn[:,where]@signed
            sectors=pd.DataFrame(dict(signal=meta['signal'],entry=meta['entry'],observed=meta['observed'],
                sector=unique,n=ind.sum(0),tilt=excess[:,where]@signed))
            for name,y in [('raw',x),('hedged',x-beta*p)]:
                sectors[name+'_before']=ind.T@(g0*y)
                sectors[name+'_after']=ind.T@(g1*y)
                sectors[name+'_industry']=sectors.tilt.values*(ind.T@y)/ind.sum(0)
                np.testing.assert_allclose(sectors[name+'_before']-sectors[name+'_after'],sectors[name+'_industry'],atol=1e-8)
            holdings=pd.concat([g[['signal','ticker','sector']].reset_index(drop=True),pd.DataFrame(wn,columns=cols)],axis=1)
    group=g[['signal','ticker']].copy()
    group['universe']=case;group['M']=m+1;group['D']=d+1;group['weight']=1/counts[m*5+d]
    cells=[];spreads=[]
    for scenario,weights in variants:
        assert np.max(abs(weights.sum(0)-1))<1e-12
        common={**meta,'scenario':scenario}
        cells.append(pd.DataFrame(dict(**common,M=np.repeat(np.arange(1,k+1),5),D=np.tile(np.arange(1,6),k),
            members=counts.astype(int),gross=np.abs(weights).sum(0),beta=weights.T@beta,
            raw=weights.T@x,hedged=weights.T@(x-beta*p))))
        ls=weights[:,4::5]-weights[:,::5]
        for name,mat in [(scenario,ls)]+([('unit',ls/(np.abs(ls).sum(0)/2))] if scenario=='neutral' else []):
            assert np.isfinite(mat).all() and np.max(abs(mat.sum(0)))<1e-12
            if name in ['neutral','unit']:assert np.max(abs(ind.T@mat))<1e-12
            spreads.append(pd.DataFrame(dict(**{**common,'scenario':name},M=np.arange(1,k+1),long=np.abs(mat).sum(0)/2,
                         beta=mat.T@beta,raw=mat.T@x,hedged=mat.T@(x-beta*p))))
    return pd.concat(cells),pd.concat(spreads),group,holdings,sectors

def build(smoke=False):
    z=panel()
    z['sector']=z.industry.str[:2]
    if smoke:z=z[z.signal==z.signal.max()]
    parts=[];coverage=[]
    for dt,g in z.groupby('signal'):
        h=g.dropna(subset=['industry'])
        sizes=h.groupby('sector').sector.transform('size')
        coverage.append([dt,g.entry.iloc[0],g.observed.iloc[0],len(g),len(h),h.sector.nunique(),(sizes==1).sum(),(sizes>=3).sum()])
        parts.append(evaluate(g,'full'))
        if len(h)==0:continue
        assert len(h)>=100
        for case in ['base','detail','relative','min3','clean','half']:
            u=h[sizes>=3] if case=='min3' else h[h.bought & ~h.flagged & ~h.locked] if case=='clean' else h
            parts.append(evaluate(u,case))
    cv=pd.DataFrame(coverage,columns='signal entry observed full paired sectors singletons min3'.split())
    print(cv.groupby('observed')[['full','paired','singletons']].sum())
    if not smoke:cv.to_csv(R/'coverage.csv',index=False)
    for name,pieces in zip(['cells','spreads','members','overlay','industries'],zip(*parts)):
        data=pd.concat(pieces,ignore_index=True)
        print(name,len(data))
        if not smoke:data.to_csv(D/f'{name}.csv',index=False)
if __name__=='__main__':
    import sys
    build('--smoke' in sys.argv)
