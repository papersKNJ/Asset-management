"""R012 from P001. Pass vol_forecast root."""
import hashlib,sys,platform
from pathlib import Path
import numpy as np,pandas as pd,scipy
from scipy.special import ndtr
out=Path(__file__).parent
root=Path(sys.argv[1])/'data/interim'
files=[Path('runs/'+x+'.csv') for x in ['R009/paths','R007/risk','R009/ledger','R011/summary','R007/targets']]+[root/'k200_ohlc.parquet',root/'k200_options.parquet']
print(platform.python_version(),np.__version__,pd.__version__,scipy.__version__)
for f in files+[Path(__file__)]:
    with f.open('rb') as stream:print(f.name,hashlib.file_digest(stream,'sha256').hexdigest())
p,r,old,ref,t=map(pd.read_csv,files[:5])
s=pd.read_parquet(files[5]).sort_index()
o=pd.read_parquet(files[6],columns=['kind','date','expiry','cp','strike','volume']).query("kind=='monthly'").set_index(['date','expiry','cp','strike']).volume
b=p[p.day==0].set_index('roll').sort_index()
assert len(b)==133 and not p.duplicated(['roll','date']).any() and o.index.is_unique
assert (b.expiry.values[:-1]<b.index.values[1:]).all()
ix=s.index.get_indexer(pd.to_datetime(b.index))
assert min(ix)>0
prev=s.index[ix-1]
b['previous']=prev
for cp in 'CP':
    b[cp+'prev']=o.reindex(pd.MultiIndex.from_arrays([prev,pd.to_datetime(b.expiry),[cp]*len(b),b['K'+cp.lower()]])).values
b['before']=b[['Cprev','Pprev']].fillna(0).min(axis=1)
b[['previous','Cprev','Pprev','before','minvol']].to_csv(out/'entry.csv')
print('missing prior',b[['Cprev','Pprev']].isna().sum().tolist(),'excluded',b[b.before<=5].index.tolist())
p['spot']=s.open.loc[pd.to_datetime(p.date)].values
p['rate']=p.roll.map(t.set_index('roll').r0)
p['rate']=365*np.log1p(p.cd)/(p.elapsed+p.days_left)  # R010 accounting, separate from R007 target
assert np.allclose(p.S1goal,p.elapsed*p.roll.map(t.set_index('roll').S1))
assert (p.S1pass==((p.prem-p.mark>=p.S1goal)&(p.minvol>0)&(p.day>0)&(p.days_left>0))).all()
def tick(x):return .01 if x<10 else .05
specs={'raw':('raw',0),'prev1':('prev',1),'main':('prev',5),'prev10':('prev',10),'all5':('all',5),'same5':('same',5),'same10':('same',10),'open':('all',0)}
plans=[('S1',99)]+[(a,k) for a in 'FH' for k in range(2,13)]
rows=[]
for roll,g in p.groupby('roll'):
    g=g.reset_index(drop=True)
    u=b.loc[roll]
    e=len(g)-1
    assert e>12 and np.array_equal(g.day,np.arange(e+1)) and g.date.is_monotonic_increasing
    z=r[r.roll==roll]
    assert np.array_equal(z.date,g.date[:-1])
    G,V=[np.r_[0,z[x].cumsum()] for x in ('gamma','vega')]
    d=g.day.values
    for scenario,(mode,n) in specs.items():
        enter=bool(u.openok and (u.before>n if mode=='prev' else u.minvol>n if mode=='same' else True))
        liquid=g.minvol.values>n
        valid=g.S1pass.values if mode=='raw' else g.S1pass.values & liquid & g.closeok.values
        signal=np.flatnonzero(valid)
        first=int(signal[0])+1 if signal.size else 99
        ok=np.ones(len(g),bool) if mode=='raw' else g.openok.values & (liquid if mode=='same' else np.r_[False,liquid[:-1]])
        avail=d[ok&(d<e)]
        for family,k in plans:
            j=k if family=='F' else min(k,first)
            planned=j<99 and enter
            feasible=avail[avail>=j]
            buy=planned and feasible.size>0
            h=int(feasible[0]) if buy else e if enter else 0
            a=g.iloc[h]
            fee=tick(u.call)+tick(u.put) if enter else 0.
            if buy:
                price=a['fill'] if mode=='raw' else a.Copen+a.Popen
                if mode!='raw':
                    assert abs(price-a['fill'])<1e-7 and a.alt==0
                    fee+=tick(a.Copen)+tick(a.Popen)
            else:price=u.pay if enter else 0.
            gross=(u.prem-price)*1e4/u.Kp if enter else 0.
            name=family+str(k) if k<99 else family
            rows.append(dict(case=scenario,plan=name,roll=roll,expiry=u.expiry,entered=int(enter),
                cause='cash' if not enter else 'settle' if not planned else 'signal' if family!='F' and first<=k else 'date',
                decision=g.date[j-1] if planned else '',order=j if planned else 0,end=a.date if enter else '',held=h,
                buy=int(buy),delay=int(planned and h>j),failed=int(planned and not buy),alt=a.alt if buy else 0,
                exitvol=a.minvol if buy else np.nan,price=price,gross=gross,unit=fee*1e4/u.Kp if mode!='raw' else 0.,
                cd=u.cd,gamma=G[h],vega=V[h]))
L=pd.DataFrame(rows)
L['year']=L.roll.str[:4].astype(int)
L.to_csv(out/'ledger.csv',index=False)
for case,mode,n in [('raw','base',0),('same5','entry_both',5),('same10','entry_both',10)]:
    a=L[(L.case==case)&(L.plan=='S1')]
    y=old[(old.strategy=='S1')&(old['mode']==mode)&(old.limit==n)]
    print('R009',case,'diff',sum(abs(a.gross.values-y.bp.values)>1e-7))
    expbuy=(y.filled.values==1) & (y.end.values==a.expiry.values)
    assert np.allclose(a.gross.values[~expbuy],y.bp.values[~expbuy])
    assert np.allclose(a.gross.values[expbuy],((b.prem-b.pay)*1e4/b.Kp).values[expbuy])
assert (L[L.plan=='F2'].gross.values==L[L.plan=='H2'].gross.values).all()
def metrics(y,cd):
    nav=np.cumprod(1+cd+y/1e4,axis=-1)
    dn=np.sqrt(np.minimum(y,0).__pow__(2).mean(axis=-1))
    k=int(np.ceil(y.shape[-1]*.05))
    return dict(cagr=100*(nav[...,-1]**(12/y.shape[-1])-1),mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav,axis=-1))-1).min(axis=-1),
        sortino=np.sqrt(12)*y.mean(axis=-1)/np.where(dn>0,dn,np.nan),avg=y.mean(axis=-1),tail=np.sort(y,axis=-1)[...,:k].mean(axis=-1))
for plan,label in [('S1','actual'),('F3','fixed3'),('F9','fixed_mean')]:
    a=L[(L.case=='raw')&(L.plan==plan)]
    v=ref[(ref.strategy=='S1')&(ref.control==label)].iloc[0]
    for col,num in metrics(a.gross.values,a.cd.values).items():assert abs(v[col]-num)<1e-7
print('R011 PASS')
def blocks(n):
    rng=np.random.default_rng(12012)
    z=rng.integers(n,size=(10000,n))
    restart=rng.random(z.shape)<1/3
    for i in range(1,n):z[:,i]=np.where(restart[:,i],z[:,i],(z[:,i-1]+1)%n)
    return z
stats=[]; picks=[];annual=[];ci=[];drops=[];paths=[]
for case,w in L.groupby('case'):
    for ticks in ([0] if case=='raw' else [0,1,2]):
        w=w.assign(net=w.gross-ticks*w.unit)
        book={key:g for key,g in w.groupby('plan')}
        def score(g):return metrics(g.net.values,g.cd.values)
        for family in 'FH':
            selected=[]
            for year in range(2021,2027):
                test=book['S1'].query('year==@year')
                start=test.roll.min()
                train={k:book[family+str(k)] for k in range(2,13)}
                train={k:g[g.expiry<start] for k,g in train.items()}
                scores={k:score(g)['sortino'] for k,g in train.items()}
                best=max(scores,key=scores.get)
                assert np.isfinite(list(scores.values())).all()
                picks.append(dict(case=case,ticks=ticks,year=year,family=family,k=best,start=start,through=train[best].expiry.max(),N=len(train[best]),**{'k'+str(k):v for k,v in scores.items()}))
                selected.append(book[family+str(best)].query('year==@year'))
            book[family+'W']=pd.concat(selected)
        for period in ['full','oos']:
            for name,g in book.items():
                if period=='full' and name.endswith('W'):continue
                if period=='oos':g=g[g.year>=2021]
                detail=dict(case=case,ticks=ticks,period=period,plan=name)
                stats.append(dict(**detail,N=len(g),entered=g.entered.sum(),bought=g.buy.sum(),signals=(g.cause=='signal').sum(),
                    delayed=g.delay.sum(),failed=g.failed.sum(),thin=(g.exitvol<=5).sum(),held=g.held.sum()/g.entered.sum(),
                    gamma=g.gamma.sum(),vega=g.vega.sum(),cost=ticks*g.unit.mean(),**score(g)))
                if period!='oos' or name not in ('FW','HW','S1'):continue
                paths.append(g.assign(ticks=ticks,rule=name))
                for year,a in g.groupby('year'):annual.append(dict(**detail,year=year,**score(a)))
                if case!='main' or ticks!=1 or name=='S1':continue
                for base in (['S1','FW'] if name=='HW' else ['S1']):
                    h=book[base].query('year>=2021')
                    assert np.array_equal(g.roll,h.roll)
                    idx=blocks(len(g))
                    x,y,c=g.net.values,h.net.values,g.cd.values
                    A,B=metrics(x[idx],c[idx]),metrics(y[idx],c[idx])
                    for key in A:
                        diff=A[key]-B[key]
                        ci.append(dict(plan=name,base=base,measure=key,delta=score(g)[key]-score(h)[key],valid=np.isfinite(diff).sum(),lo=np.nanpercentile(diff,2.5),hi=np.nanpercentile(diff,97.5)))
                    for k in [1,3]:
                        kill=np.argsort(y-x)[:k]
                        keep=np.delete(np.arange(len(x)),kill)
                        U,W=metrics(x[keep],c[keep]),metrics(y[keep],c[keep])
                        drops.append(dict(plan=name,base=base,drop=k,rolls=' '.join(g.roll.iloc[kill]),**{j:U[j]-W[j] for j in U}))
for name,obj in [('summary',stats),('selection',picks),('annual',annual),('ci',ci),('drops',drops)]:pd.DataFrame(obj).to_csv(out/(name+'.csv'),index=False)
pd.concat(paths).to_csv(out/'walk.csv',index=False)
print('strategies PASS',len(stats))

# Open-to-open marginal hold. Missing marks cannot certify a continuous miss.
p['clean']=(p.minvol>0)&p.closeok
p['hist']=((p.day==0)|p.clean).groupby(p.roll).cummin()
p['hit']=p.S1pass.groupby(p.roll).cummax()
p['state']=np.where(p.hit,'hit',np.where(p.hist,'miss','unknown'))
p['priorstate']=p.groupby('roll').state.shift()
p['liq']=(p.roll.map(b.before)>5)&((p.day==0)|((p.minvol>5)&p.closeok)).groupby(p.roll).cummin().groupby(p.roll).shift(fill_value=False)
p['nextdate']=p.groupby('roll').date.shift(-1)
p['q']=p.days_left/365
p['Snext']=p.groupby('roll').spot.shift(-1)
p['qnext']=p.groupby('roll').q.shift(-1)
p['liquid']=p.liq & (p.minvol>5) & (p.groupby('roll').minvol.shift(-1)>5)
p['band']=np.select([p.day<=4,p.day<=8,p.day<=12],['early','mid','late'],default='after')
p['legok']=True
scale=1e4/p.Kp
h,s,k0,r0=p.q,p.spot,p.Kp,p.rate
ds=p.Snext-s
cols=['D','G','T','V','net','convex','costdiff']
for j in cols:p[j]=0.
for cp,c in [('C',1),('P',-1)]:
    k=p['K'+cp.lower()]
    px=p[cp+'open']
    def value(S,v):
        w=v*np.sqrt(np.maximum(h,1.e-15))
        d=(np.log(S/k)+r0*h)/w+w/2
        return c*(S*ndtr(c*d)-k*np.exp(-r0*h)*ndtr(c*(d-w)))
    lo=np.full(len(p),1e-5)
    hi=np.full(len(p),6.)
    good=(px>value(s,lo))&(px<value(s,hi))&(h>0)
    for _ in range(50):
        mid=(lo+hi)/2
        test=px>value(s,mid)
        lo,hi=np.where(test,mid,lo),np.where(test,hi,mid)
    v=pd.Series(mid,index=p.index).where(good)
    assert abs(value(s,v)-px).max()<1e-7
    nv=v.groupby(p.roll).shift(-1)
    p['legok'] &= good & nv.notna()
    p[cp+'sigma']=v
    width=v*np.sqrt(h)
    d=(np.log(s/k)+r0*h)/width+width/2
    phi=np.exp(-d*d/2)/np.sqrt(2*np.pi)
    delta=c*ndtr(c*d)
    theta=-s*phi*v/(2*np.sqrt(h))-c*r0*k*np.exp(-r0*h)*ndtr(c*(d-width))
    p['D']-=delta*ds*scale
    p['G']-=.5*phi/(s*width)*ds**2*scale
    p['V']-=s*phi*np.sqrt(h)*(nv-v)*scale
    p['T']+=theta*(p.qnext-h)*scale
    p['net']+=(px-px.groupby(p.roll).shift(-1))*scale
    p['convex']+=(px-value(p.Snext,v)+delta*ds)*scale
    p['costdiff']+=(px.map(tick)-px.groupby(p.roll).shift(-1).map(tick))*scale
p['E']=p.net-p[['D','G','V','T']].sum(axis=1)
p['loss']=(-p.D-p.G).clip(lower=0)
p['downD']=(-p.D).clip(lower=0)
p['exact']=(-p.D-p.convex).clip(lower=0)
p['net1']=p.net+p.costdiff
a=p[(p.day>=2)&(p.qnext>0)].copy()
a['days']=(a.q-a.qnext)*365
a[['roll','day','date','nextdate','priorstate','legok','liquid','band','spot','Snext','Csigma','Psigma','days']+cols+['E','loss','downD','exact','net1']].to_csv(out/'intervals.csv',index=False)
a=a[a.legok].copy()
assert a.G.max()<=0 and a.convex.max()<1e-7
assert np.allclose(a.net,a.D+a.G+a['T']+a.V+a.E)
def summarize(g):
    U=g['T'].sum()
    return dict(N=len(g),cycles=g.roll.nunique(),ratio=g.loss.sum()/U if U>0 else np.nan,exact_ratio=g.exact.sum()/U if U>0 else np.nan,
        **g[['D','G','T','V','E','net','loss','downD','net1','days']].mean().to_dict(),tail=g.net.nsmallest(int(np.ceil(.05*len(g)))).mean())
greeks=[];daily=[];boot=[];bootval={}
for subset,data in [('full',a),('oos',a[a.roll>='2021']),('liquid',a[a.liquid]),('paired',a)]:
    for state in ['all','miss','hit']:
        x=data if state=='all' else data[data.priorstate==state]
        if subset=='paired':
            common=set(x[x.band=='early'].roll)&set(x[x.band=='late'].roll)
            x=x[x.roll.isin(common)]
        for band,g in x.groupby('band'):
            greeks.append(dict(subset=subset,state=state,band=band,**summarize(g)))
        for day,g in x[x.day<=12].groupby('day'):
            daily.append(dict(subset=subset,state=state,day=day,**summarize(g)))
        ids=b.index if subset!='oos' else b.index[b.index>='2021']
        idx=blocks(len(ids))
        J={}
        for band in ['early','late']:
            q=x[x.band==band].assign(n=1).groupby('roll')[['T','loss','net','n']].sum().reindex(ids,fill_value=0)
            T,A,Y,N=[q[j].values[idx].sum(axis=1) for j in q]
            J[band]=np.array([A/np.where(T>0,T,np.nan),Y/np.where(N>0,N,np.nan)])
        bootval[state]=J['late']-J['early']
    bootval['miss_minus_hit']=bootval['miss']-bootval['hit']
    for state,val in bootval.items():
        for key,arr in zip(['ratio','net'],val):
            boot.append(dict(subset=subset,state=state,key=key,valid=np.isfinite(arr).sum(),lo=np.nanpercentile(arr,2.5),hi=np.nanpercentile(arr,97.5)))
for name,obj in [('bands',greeks),('daily',daily),('greek_ci',boot)]:pd.DataFrame(obj).to_csv(out/(name+'.csv'),index=False)
print('Greeks PASS',len(a[a.day<=12]),'of',133*11)

# Post-run diagnostics. Freeze the one-tick selection, then change costs or match deadlines.
walk=pd.concat(paths)
locked=walk[(walk.case=='main')&(walk.ticks==1)].copy()
extra=[]
for rule,g in locked.groupby('rule'):
    for ticks in [0,1,2]:
        net=(g.gross-ticks*g.unit).values
        extra.append(dict(test='freeze',rule=rule,ticks=ticks,**metrics(net,g.cd.values)))
    if rule=='S1':continue
    opposite='H' if rule=='FW' else 'F'
    lookup=g[['roll','plan']].copy()
    lookup.plan=opposite+lookup.plan.str[1:]
    pair=lookup.merge(L[L.case=='main'],on=['roll','plan'],validate='1:1')
    assert np.array_equal(g.roll,pair.roll)
    extra.append(dict(test='match_'+rule,rule=opposite,ticks=1,**metrics((pair.gross-pair.unit).values,g.cd.values)))
pd.DataFrame(extra).to_csv(out/'locked.csv',index=False)
checks=[]
for part,u in [('one_day',a[np.isclose(a.days,1)]),('pre26',a[a.roll<'2026']),('main_entry',a[a.roll.map(b.before)>5])]:
    for band,g in u[(u.priorstate=='miss') & (u.day<=12)].groupby('band'):
        checks.append(dict(test=part,band=band,**summarize(g)))
pd.DataFrame(checks).to_csv(out/'clock.csv',index=False)
# Compare the actually executable cap with the baseline on affected rolls.
u=L[L.case=='main'].copy()
u['net']=u.gross-u.unit
base=u[u.plan=='S1'].set_index('roll')
pairs=[]
for k in range(2,13):
    h=u[u.plan=='H'+str(k)].set_index('roll')
    for period in ['full','oos']:
        m=(h.cause=='date')&(h.held<base.held)
        if period=='oos':m &= h.year>=2021
        delta=h.net[m]-base.net[m]
        pairs.append(dict(day=k,period=period,n=m.sum(),win=(delta>0).sum(),mean=delta.mean(),median=delta.median(),worst=delta.min(),best=delta.max()))
pd.DataFrame(pairs).to_csv(out/'effect.csv',index=False)
print('Supplement PASS')
