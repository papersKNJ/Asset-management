"""R014. Run from P001 with vol_forecast directory argument."""
import sys,hashlib,scipy,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr
out=Path(__file__).parent
root=Path(sys.argv[1])/'data/interim'
files=[Path('runs/'+s+'.csv') for s in ['R013/opportunities','R013/orders','R013/cuts','R009/paths','R007/risk','R007/targets','R012/ledger']]+[root/'k200_ohlc.parquet',root/'k200_options.parquet']
print(sys.version,np.__version__,pd.__version__,scipy.__version__)
for f in files+[Path(__file__)]:
    with f.open('rb') as stream:print(f.name,hashlib.file_digest(stream,'sha256').hexdigest())
def save(df,name):pd.DataFrame(df).to_csv(out/(name+'.csv'),index=False)
q,o,cuts,p,r,t,l=map(pd.read_csv,files[:7])
s=pd.read_parquet(files[7]).sort_index()
q=q[q.case=='main'].copy()
o=o[o.case=='main']
base=o[o.rule=='S1'].set_index('roll').sort_index()
drop=o[o.rule=='drop'].set_index('roll').sort_index()
idx=base.index
assert len(idx)==133 and drop.advanced.sum()==39 and drop.day.eq(7).sum()==4
l=l[l.case=='main']
lk=p.set_index(['roll','day'])
r['Gcum']=r.groupby('roll').gamma.cumsum()
r['Vcum']=r.groupby('roll').vega.cumsum()
r=r.rename(columns={'Cclose':'cv','Pclose':'pv'})
q=q.merge(p.drop(columns=['fill','minvol']),on=['roll','day','date'],validate='1:1').merge(r,on=['roll','day','date'],validate='1:1')
q['gap']=(q.S1goal-q.gain)*1e4/q.Kp
q['large']=q.gap>=q.day.map(cuts.set_index('day').gap)
q['orig']=q.roll.map(base.held)
q['alert']=q.roll.map(drop.day)
q['first']=(q.day==q.alert)
q['eligible']=(q.alert==0)|(q.day<=q.alert)
q['ahead']=q['fill']<q.orig
q['save100']=(q.effect>=100).astype(float)
assert (q.gap>0).all() and q.first.sum()==48 and (q['drop']==(4*q.minvol<=q.prior)).all()
ix=s.index.get_indexer(pd.to_datetime(q.date))
assert np.allclose(q.S,s.close.values[ix])
q['left']=p.groupby('roll').day.max().reindex(q.roll).values-q.day
h=q.days_left/365
rate=q.roll.map(t.set_index('roll').r0)
q['delta']=0.
for cp,sign in [('c',1),('p',-1)]:
    w=q[cp+'v']*np.sqrt(h)
    q.delta-=sign*ndtr(sign*((np.log(q.S/q['K'+cp])+rate*h)/w+w/2))
q['absdelta']=q.delta.abs()
close=s.close.values
rets=np.diff(np.log(close))
q['priorRV']=100*np.sqrt(252*(rets[ix[:,None]+np.arange(-3,0)]**2).mean(axis=1))
for n in [1,3,5]:
    q['RV'+str(n)]=100*np.sqrt(252*(rets[ix[:,None]+np.arange(n)]**2).mean(axis=1))
    q['abs'+str(n)]=100*np.abs(close[ix+n]/q.S-1)
    q['loss'+str(n)]=(-q.delta*(close[ix+n]-q.S)*1e4/q.Kp).clip(lower=0)
q['changeRV']=q.RV5-q.priorRV
q['change3']=q.RV3-q.priorRV
def tick(x):return .01 if x<10 else .05
def unit(row):
    b=lk.loc[(row.roll,0)]
    cost=tick(b.call)+tick(b.put)
    if row.fill<row.day+row.left:
        f=lk.loc[(row.roll,row.fill)]
        cost+=tick(f.Copen)+tick(f.Popen)
    return cost*1e4/b.Kp
q['unit']=np.array([unit(row) for row in q.itertuples()])
rules={'drop':q['drop'],'skip7':q['drop']&q.day.ne(7),'only7':q.first&q.day.eq(7),'all7':q.day.eq(7),
       'gap':q.large,'joint':q.large&q['drop'],'jointSkip7':q.large&q['drop']&q.day.ne(7),
       'joint7':q.first&q.day.eq(7)&q.large,'smallDrop':q['drop']&~q.large}
paths=[]
for name,mask in rules.items():
    first=q[mask].sort_values('day').drop_duplicates('roll').set_index('roll').reindex(idx)
    z=base[['cd','entered','unit','net','held']].copy()
    z['day']=first.day.fillna(0)
    z['held']=first['fill'].fillna(z.held)
    z['net']+=first.effect.fillna(0)
    z['unit']=first.unit.fillna(z.unit)
    assert z.held.le(base.held).all()
    if name=='drop':
        assert np.array_equal(z.day,drop.day) and np.array_equal(z.held,drop.held) and np.allclose(z.net,drop.net) and np.allclose(z.unit,drop.unit)
    paths.append(z.assign(rule=name))
for rule in ['S1','F8','H8']:
    a=l[l.plan==rule].set_index('roll').loc[idx]
    paths.append(a[['cd','entered','unit','held']].assign(rule=rule,net=a.gross-a.unit,day=a.order-1))
P=pd.concat(paths).reset_index()
P['advanced']=P.held<P.roll.map(base.held)
P['effect']=P.net-P.roll.map(base.net)
save(P,'paths')
def metrics(y,cd):
    nav=np.cumprod(1+y/1e4+cd)
    return dict(mean=y.mean(),cagr=100*(nav[-1]**(12/len(y))-1),mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav))-1).min(),
                tail=np.sort(y)[:int(np.ceil(.05*len(y)))].mean(),worst=min(y))
summary=[];influence=[]
for name,g in P.groupby('rule'):
    for period,z in [('full',g),('post',g[g.roll>='2021'])]:
        for ticks in [1,2]:
            y=(z.net-(ticks-1)*z.unit).values
            ref=(z.roll.map(base.net)-(ticks-1)*z.roll.map(base.unit)).values
            cd=z.cd.values
            d=y-ref
            winners=np.maximum(d,0)
            top=np.argsort(-d)
            summary.append(dict(rule=name,period=period,ticks=ticks,advanced=z.advanced.sum(),win=(d>1e-7).sum(),
              top2=winners[top[:2]].sum()/winners.sum() if winners.sum()>1e-6 else np.nan,**metrics(y,cd)))
            if ticks==1 and name!='S1':
                for n in [1,2,3]:
                    sel=np.sort(top[n:])
                    A=metrics(y[sel],cd[sel]);C=metrics(ref[sel],cd[sel])
                    influence.append(dict(rule=name,period=period,removed=n,events=' '.join(z.roll.iloc[top[:n]]),**{k:A[k]-C[k] for k in A}))
save(summary,'strategies')
save(influence,'removed')
d7=q[q.day==7]
assert len(d7)==54 and (d7['fill']==8).all()
# Exact enumeration of 4-of-54, using S1 fallback.
def enumerate7(g,tag):
    actual=metrics(P[P.rule=='only7'].net.values,base.cd.values)
    sel=np.array(list(itertools.combinations(range(len(g)),4)))
    top=base.net.nsmallest(11)
    # Only 4 observations can be changed, so 11 smallest suffice plus their replacements.
    rolls=idx.get_indexer(g.roll)[sel]
    orig=np.where((rolls[:,:,None]==idx.get_indexer(top.index)).any(axis=1),np.inf,top.values)
    new=(g.effect+g.roll.map(base.net)).values[sel]
    m=np.partition(np.c_[orig,new],6,axis=1)[:,:7].mean(axis=1)
    tot=g.effect.values[sel].sum(axis=1)
    return [dict(pool=tag,n=len(g),draws=len(sel),metric=key,actual=x,median=np.median(arr),q95=np.percentile(arr,95),atleast=(arr>=x-1e-6).mean()) for key,x,arr in [('tail',actual['tail'],m),('sum',d7[d7['drop']].effect.sum(),tot)]]
save(enumerate7(d7,'all')+enumerate7(d7[d7.eligible],'noEarlier'),'exact7')
print('strategies PASS',d7.eligible.sum(),q[q.first& q.ahead].imputed.sum())

# H028. Same calendar expiry and cp. Select the nearest listed strike on each side
# as of this close, hold these strikes fixed for all seven observations.
opt=pd.read_parquet(files[8],columns=['kind','date','expiry','cp','strike','volume']).query("kind=='monthly'")
opt=opt[opt.expiry.isin(pd.to_datetime(p.expiry.unique()))]
assert not opt.duplicated(['date','expiry','cp','strike']).any()
opt=opt[opt.date.isin(pd.to_datetime(p.date.unique()))]
data=[]
for (exp,cp),g in opt.groupby(['expiry','cp']):
    sub=q[(q.expiry==str(exp.date()))&(q.day>=3)]
    if not len(sub):continue
    v=g.pivot(index='date',columns='strike',values='volume')
    k=sub['K'+cp.lower()].to_numpy()
    dates=pd.DatetimeIndex(pd.to_datetime(sub.date))
    i=v.index.get_indexer(dates)
    j=v.columns.get_indexer(k)
    assert (i>=3).all() and (j>=0).all()
    vv=v.to_numpy()
    strikes=v.columns.to_numpy()
    live=np.isfinite(vv[i,:])
    lo=np.where(live&(strikes<k[:,None]),np.arange(len(strikes)),-1).max(axis=1)
    hi=np.where(live&(strikes>k[:,None]),np.arange(len(strikes)),len(strikes)).min(axis=1)
    assert (lo>=0).all() and (hi<len(strikes)).all()
    A=i[:,None]+np.arange(-3,4)
    ok=A<len(v)
    A=A.clip(max=len(v)-1)
    own=vv[A,j[:,None]]
    other=np.nansum(vv,axis=1)[A]-own
    adj=vv[A,lo[:,None]]+vv[A,hi[:,None]]
    assert np.array_equal(own[:,3],sub[cp+'volume'])
    assert np.array_equal(v.index.to_numpy()[A][ok],s.index.to_numpy()[(s.index.get_indexer(dates)[:,None]+np.arange(-3,4))[ok]])
    z=pd.DataFrame({'id':sub.index,'cp':cp,'strike':k,'lowK':strikes[lo],'highK':strikes[hi]})
    for name,ar in [('own',own),('other',other),('adj',adj),('total',own+other)]:
        for m in range(7):z[name+str(m)]=np.where(ok[:,m],ar[:,m],np.nan)
    # Other contracts within 2% of today's spot, using same strikes for all dates.
    atm=(np.abs(strikes/sub.S.to_numpy()[:,None]-1)<=.02)&(strikes!=k[:,None])
    for m in range(7):
        z['atm'+str(m)]=np.where(ok[:,m],np.nansum(vv[A[:,m],:]*atm,axis=1),np.nan)
        z['far'+str(m)]=z['other'+str(m)]-z['atm'+str(m)]
    data.append(z)
legs=pd.concat(data).set_index('id').sort_index()
assert (legs.groupby(level=0).size()==2).all() and len(legs)==2*(q.day>=3).sum()
legs.join(q[['roll','day','date']]).to_csv(out/'strikes.csv',index=False)
def migration(tab,prefix):
    global q
    q=q.copy()
    v={k:tab[[k+str(m) for m in range(7)]].to_numpy() for k in ['own','other','adj','total','atm','far']}
    v['share']=100*v['own']/np.where(v['total']>0,v['total'],np.nan)
    for key,mat in v.items():
        if key=='atm':q=q.copy()
        prior=np.median(mat[:,:3],axis=1)
        for name,now in [('now',mat[:,3]),('next',np.mean(mat[:,4:],axis=1))]:
            # Percentage change vs previous median; share is in percentage points.
            q.loc[tab.index,prefix+key+'_'+name]=(now-prior) if key=='share' else 100*(now/np.where(prior>0,prior,np.nan)-1)
            q.loc[tab.index,prefix+key+'Diff_'+name]=now-prior
    for name in ['now','next']:
        q[prefix+'up_'+name]=(q[prefix+'other_'+name]>0).astype(float).where(q[prefix+'other_'+name].notna())
        q[prefix+'rotate_'+name]=((q[prefix+'other_'+name]>0)&(q[prefix+'own_'+name]<0)).astype(float).where(q[prefix+'other_'+name].notna()&q[prefix+'own_'+name].notna())
migration(legs.drop(columns='cp').groupby(level=0).sum(min_count=2),'')
q=q.copy()
thin=legs.sort_values(['own3','cp']).groupby(level=0).head(1)
migration(thin,'leg_')
q=q.copy()
q.loc[thin.index,'thinleg']=thin.cp
print('migration rows',len(legs))
save(q,'signals')

# H026-H028, event-by-event fixed-risk-set matching.
n=len(idx)
rng=np.random.default_rng(14014)
z=rng.integers(n,size=(10000,n))
reset=rng.random(z.shape)<1/3
for j in range(1,n):z[:,j]=np.where(reset[:,j],z[:,j],(z[:,j-1]+1)%n)
W=np.zeros(z.shape)
np.add.at(W,(np.arange(len(z))[:,None],z),1)
fields=['gap','gamma','vega','Gcum','Vcum','priorRV','absdelta']
pool=q[q.eligible&q.ahead&q.day.ge(3)].copy()
Z=np.log1p(pool[fields])
Z=(Z-Z.mean())/Z.std()
basefields=fields[:3]
measures=['effect','save100','RV5','changeRV','abs5','loss5','RV1','RV3','change3','abs3','loss3','abs1','loss1']+fields+[k for k in q if k.endswith(('_now','_next'))]
res=[];links=[];balance=[]
def compare(tag,sample,cols,mode='nearest'):
    events=sample[sample['first']]
    non=sample[~sample['drop']]
    pairs=[]
    for i,e in events.iterrows():
        c=non[(non.day==e.day)&(non['fill']==e['fill'])]
        delta=(Z.loc[c.index,cols]-Z.loc[i,cols]).abs()
        dist=np.sqrt((delta**2).sum(axis=1)).sort_values()
        if mode=='tight':dist=dist[delta.max(axis=1)<=1]
        if mode!='all':dist=dist.iloc[:3]
        for j,distance in dist.items():
            pairs.append((i,j))
            links.append(dict(tag=tag,i=i,j=j,day=e.day,alert=e.roll,control=q.at[j,'roll'],weight=1/len(dist),dist=distance,maxdiff=delta.loc[j].max()))
    if not pairs:return
    m=pd.DataFrame(pairs,columns=['i','j'])
    for col in fields:
        balance.append(dict(tag=tag,field=col,mean_abs_z=np.mean([abs(Z.at[i,col]-Z.at[j,col]) for i,j in pairs]),
            diff_z=(Z.loc[m.i.unique(),col].mean()-Z.loc[m.j,col].groupby(m.i.values).mean().mean())))
    for name in measures:
        A=q.loc[m.i,name].to_numpy(float)
        C=q.loc[m.j,name].to_numpy(float)
        valid=np.isfinite(A+C)
        if not valid.any():continue
        r=m[valid].copy()
        r['A']=A[valid];r['C']=C[valid]
        sub=r.groupby('i')[['A','C']].mean()
        u,v=sub.A.mean(),sub.C.mean()
        lo=hi=np.nan;nb=0
        if name in ['effect','save100','RV5','changeRV','abs5','loss5','other_now','adj_now','other_next','rotate_now','leg_other_now','share_now','atm_now','far_now','loss3'] and len(sub)>=5:
            def remean(ids,values,weights):
                ix=idx.get_indexer(q.loc[ids,'roll'])
                sm=W@np.bincount(ix,weights=weights*values,minlength=n)
                den=W@np.bincount(ix,weights=weights,minlength=n)
                return sm/np.where(den>0,den,np.nan)
            diff=remean(sub.index,sub.A.to_numpy(),np.ones(len(sub)))-remean(r.j,r.C.to_numpy(),1/r.groupby('i').i.transform('size').to_numpy())
            lo,hi=np.nanpercentile(diff,[2.5,97.5]);nb=np.isfinite(diff).sum()
        res.append(dict(tag=tag,metric=name,events=len(events),used=len(sub),control_rolls=q.loc[r.j,'roll'].nunique(),observed=u,control=v,delta=u-v,med=sub.A.median(),control_med=sub.C.median(),lo=lo,hi=hi,reps=nb))
for name,sample,cols,mode in [
    ('day',pool,basefields,'all'),('match',pool,basefields,'nearest'),('tight',pool,basefields,'tight'),
    ('cumulative',pool,fields[:5],'nearest'),('extended',pool,fields,'nearest'),
    ('seven',pool[pool.day==7],basefields,'nearest'),('sevenTight',pool[pool.day==7],basefields,'tight'),
    ('other',pool[pool.day!=7],basefields,'nearest'),('otherTight',pool[pool.day!=7],basefields,'tight'),
    ('beforeExpiry',pool[pool.left>=5],basefields,'nearest'),('post',pool[pool.roll>='2021'],basefields,'nearest'),
    ('cleanIV',pool[pool.imputed==0],basefields,'nearest'),('remove2',pool[~pool.roll.isin(['2020-02-14','2025-10-10'])],basefields,'nearest')]:
    compare(name,sample,cols,mode)
save(links,'links');save(balance,'balance');save(res,'matched')
print('matches',len(links))

# Additional conditional portfolio draws and exact day-7 risk strata.
def stats(mat):
    nav=np.cumprod(1+base.cd.values+mat/1e4,axis=1)
    return dict(tail=np.partition(mat,6,axis=1)[:,:7].mean(axis=1),mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav,axis=1))-1).min(axis=1),cagr=100*(nav[:,-1]**(12/n)-1))
def portfolio(seed,lock=False):
    # Same feasible pool as R013, now conditioned on aggregate risk at selected alerts.
    u=q[q.ahead&(q['fill']==q.day+1)]
    feat=['gap','gamma','vega','Gcum','Vcum']
    tab=np.full((n,25,6),np.nan)
    tab[:,0]=0
    tab[idx.get_indexer(u.roll),u.day]=u[['effect']+feat].values
    days=np.where(drop.advanced,drop.day,0)
    I=np.arange(n)
    assert np.allclose(tab[I,days,0],drop.change)
    fixed=(days==7) if lock else np.zeros(n,bool)
    fulltarget=tab[I,days,1:].sum(axis=0)
    target=tab[I[~fixed],days[~fixed],1:].sum(axis=0)
    days=days.tolist()
    eligible=np.isfinite(tab[:,:,0]).tolist()
    pool=I[np.isfinite(tab[:,1:,0]).any(axis=1)&~fixed]
    rng=np.random.default_rng(seed)
    actual=metrics(drop.net.values,base.cd.values)
    result=[]
    for tol in [.1,.05]:
        assignment=days.copy()
        risk=tab[:,:,1:]/target
        dev=np.zeros(5)
        samples=np.empty((10000,n),np.int16)
        pairs=pool[rng.integers(len(pool),size=(1010000,2))].tolist()
        moved=0
        for step,(i,j) in enumerate(pairs):
            x,y=assignment[i],assignment[j]
            if x!=y and eligible[i][y] and eligible[j][x]:
                trial=dev+risk[i,y]+risk[j,x]-risk[i,x]-risk[j,y]
                if np.max(np.abs(trial))<=tol:
                    assignment[i],assignment[j]=y,x
                    dev=trial
                    moved+=1
            if step>=10000 and step%100==99:samples[(step-10000)//100]=assignment
        assert (np.sort(samples,axis=1)==np.sort(days)).all()
        selected=tab[I,samples]
        devs=(selected[:,:,1:].sum(axis=1)-fulltarget)/target
        assert (samples[:,fixed]==np.array(days)[fixed]).all()
        assert np.max(abs(devs))<tol+1e-8
        y=base.net.values+selected[:,:,0]
        for k,m in stats(y).items():
            result.append(dict(lock7=lock,seed=seed,tol=tol,measure=k,actual=actual[k],median=np.median(m),q95=np.quantile(m,.95),
               equal_better=(m>=actual[k]-1e-7).mean(),changes=np.median((samples!=days).sum(axis=1)),accept=moved/len(pairs),
               unique=len(np.unique(samples,axis=0)),lag=pd.Series(m).autocorr(),**{f:np.max(abs(devs[:,i])) for i,f in enumerate(feat)}))
    return result
save(portfolio(14015)+portfolio(14016)+portfolio(14015,True)+portfolio(14016,True),'portfolio')
g=d7[d7.eligible]
riskcols=basefields
a=g[riskcols].values
comb=np.array(list(itertools.combinations(range(len(g)),4)))
diff=abs(a[comb].sum(axis=1)/a[g['first']].sum(axis=0)-1).max(axis=1)
risk7=[]
for tol in [.05,.10,.20]:
    filt=comb[diff<=tol]
    x=g.effect.values[filt].sum(axis=1)
    value=g[g['first']].effect.sum()
    risk7.append(dict(tol=tol,N=len(x),atleast=(x>=value-1e-7).sum(),median=np.median(x),actual=value,disjoint=(~g['first'].values[filt].any(axis=1)).sum()))
save(risk7,'risk7')
print('portfolio PASS')
# Additional diagnostic: keep the actual four d7 assignments and reassign the other 35.
# Split other volume into near-spot and remaining strikes using a fixed window at signal.
