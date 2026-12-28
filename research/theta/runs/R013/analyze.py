"""P001 R013. From P001 root, with vol_forecast venv."""
from pathlib import Path
from itertools import permutations
import sys,hashlib,scipy
import pandas as pd,numpy as np
from scipy.special import ndtr
out=Path(__file__).parent
files=[Path('runs/'+x+'.csv') for x in ['R009/paths','R006/paths','R007/risk','R007/targets','R012/entry','R012/ledger','R009/ledger']]
print(sys.version,np.__version__,pd.__version__,scipy.__version__)
for f in files+[Path(__file__)]:print(f,hashlib.sha256(f.read_bytes()).hexdigest())
p,x,r,t,ent,L,old=map(pd.read_csv,files)
def save(df,name):
    pd.DataFrame(df).to_csv(out/(name+'.csv'),index=False)
t=t.set_index('roll')
ent=ent.set_index('roll')
idx=ent.index
assert len(idx)==133 and idx.is_monotonic_increasing and (ent.previous<idx).all()
L=L[L.plan.isin(['S1','H4'])]
def ledger(case,plan='S1'):return L[(L.case==case)&(L.plan==plan)].set_index('roll').loc[idx]
raw=ledger('raw')
main=ledger('main')
assert raw.buy.sum()==82 and main.buy.sum()==77
assert np.allclose(raw.gross,old[(old.strategy=='S1')&(old['mode']=='base')].set_index('roll').loc[idx].bp)
keys=['roll','day','date']
a=p[p.days_left>0].merge(x[keys+['S0','h0','h']],on=keys,validate='1:1').merge(r[keys+['Cclose','Pclose']].rename(columns={'Cclose':'cv','Pclose':'pv'}),on=keys,validate='1:1')
assert len(a)==len(p)-133 and np.allclose(a.h,a.days_left/365)
a['live']=((a.day==0)|((a.minvol>0)&a.closeok&~a.S1pass)).groupby(a.roll).cummin()
a['markbp']=a.gain*1e4/a.Kp
a['gap']=(a.S1goal-a.gain)*1e4/a.Kp
a['distance']=100*np.minimum(a.Kc-a.S,a.S-a.Kp)/a.S
a['attainable']=a.S1goal<a.prem
a['next_possible']=a.groupby('roll').S1goal.shift(-1)<a.prem
a['dIV']=50*(a.cv+a.pv-a.roll.map(t.Copen)-a.roll.map(t.Popen))
rate=a.roll.map(t.r0)
scale=1e4/a.Kp
a['delta']=0.
for field in ['time','spot','iv']:a[field]=0.
orders=[]
for cp,c in [('C',1),('P',-1)]:
    k=a['K'+cp.lower()]
    v=a[cp.lower()+'v']
    v0=a.roll.map(t[cp+'open'])
    def price(h,s,vol):
        w=vol*np.sqrt(h)
        d=(np.log(s/k)+rate*h)/w+w/2
        return c*(s*ndtr(c*d)-k*np.exp(-rate*h)*ndtr(c*(d-w)))
    states=[[a.h0,a.h],[a.S0,a.S],[v0,v]]
    vals=[price(*[pair[i>>bit&1] for bit,pair in enumerate(states)]) for i in range(8)]
    assert abs(vals[0]-a['call' if c==1 else 'put']).max()<1e-7
    assert abs(vals[7]-a[cp+'close'])[a.closeok].max()<1e-7
    w=v*np.sqrt(a.h)
    a['delta']-=c*ndtr(c*((np.log(a.S/k)+rate*a.h)/w+w/2))
    for n,seq in enumerate(permutations(range(3))):
        if cp=='C':orders.append([0.,0.,0.])
        i=0
        for bit in seq:
            j=i|1<<bit
            diff=(vals[j]-vals[i])*scale
            orders[n][bit]+=diff
            a[['time','spot','iv'][bit]]+=diff/6
            i=j
def label(S,V):
    return np.select([S.isna()|V.isna(),(S<=0)&(V<=0),(V>S)],['missing','other','IV'],default='spot')
a['driver']=label(a.spot,a.iv)
a['robust']=np.logical_and.reduce([label(o[1],o[2])==a.driver for o in orders])
a['dominant']=np.maximum(a.spot,a.iv)>=2*np.maximum(np.minimum(a.spot,a.iv),0)
a['absdelta']=a.delta.abs()
a['timegap']=a.S1goal*scale+a.time
a['error']=a.gap-a.timegap-a.spot-a.iv
assert a[a.live&a.day.gt(0)].error.abs().max()<1e-6
a['final']=a.roll.map(raw.gross)
a['alt']=a.roll.map(raw.alt)
a['more']=a.final-a.markbp
a['bad']=(a.more<=-100).astype(float)
a['positive']=(a.final>0).astype(float)
a['hitday']=a.roll.map(raw.order)-1
a['recover']=(a.hitday>a.day).astype(float)
a['within5']=((a.hitday>a.day)&(a.hitday<=a.day+5)).astype(float)
a['realgoal']=((a.recover==1)&(a.final>=a.roll.map(t.S1)*(pd.to_datetime(a.roll.map(raw.decision))-pd.to_datetime(a.roll)).dt.days*scale)).astype(float)
a['nextbp']=(a.prem-a.groupby('roll')['fill'].shift(-1))*scale
a['nextok']=a.groupby('roll').openok.shift(-1,fill_value=False)
a['hold']= (a.final-a.nextbp).where(a.nextok&(a.alt==0))
a['holdbad']=a.hold.le(-100).where(a.hold.notna()).astype(float)
a['liquid']=(a.roll.map(main.entered)==1)&((a.day==0)|((a.minvol>5)&a.closeok)).groupby(a.roll).cummin()
a['mainmore']=(a.roll.map(main.gross-main.unit)-a.markbp).where(a.liquid)
a['mainbad']=a.mainmore.le(-100).where(a.liquid).astype(float)
a['mainrecover']=(a.roll.map(main.order)>0).where(a.liquid).astype(float)
a['post']=a.roll>='2021'
a=a[a.live & a.day.gt(0)].copy()
assert (a.gap>0).all() and ((a.hitday<0)|(a.hitday>a.day)).all()
a['gap_prem']=a.gap/(a.prem*1e4/a.Kp)
fields=['gap','absdelta','distance','dIV']
cuts=[]
for field in fields:
    thresh=a[~a.post].groupby('day')[field].median()
    a[field+'Risk']=(a[field]<a.day.map(thresh) if field=='distance' else a[field]>=a.day.map(thresh)).where(a[field].notna()&a.day.map(thresh).notna()).astype(float)
    cuts.append(thresh)
save(pd.concat(cuts,axis=1).reset_index(),'cuts')
cols=['roll','day','date','expiry','post','minvol','gap','gap_prem','distance','delta','absdelta','dIV','timegap','spot','iv','error','driver','robust','dominant','attainable','next_possible','hitday','recover','within5','realgoal','positive','final','markbp','more','bad','alt','hold','holdbad','liquid','mainmore','mainbad','mainrecover']+[k+'Risk' for k in fields]
save(a[cols],'events')
def blocks(n):
    rng=np.random.default_rng(13013)
    ii=rng.integers(n,size=(10000,n))
    restart=rng.random(ii.shape)<1/3
    for i in range(1,n):ii[:,i]=np.where(restart[:,i],ii[:,i],(ii[:,i-1]+1)%n)
    return ii
B=blocks(len(idx))
def summary(g):
    z=g[['gap','absdelta','distance','dIV','spot','iv','timegap','recover','within5','realgoal','positive','bad','more','hold','holdbad','mainbad','mainmore','mainrecover']].mean().to_dict()
    return dict(n=len(g),hit=int(g.recover.sum()),loss=int(g.bad.sum()),live_n=int(g.liquid.sum()),hold_n=g.hold.count(),med=g.more.median(),tail=g.more.nsmallest(int(np.ceil(.1*len(g)))).mean(),**z)
def bootmeans(g):
    x=g.set_index('roll')[['recover','bad','more']].reindex(idx).values
    den=np.isfinite(x[:,0])[B].sum(axis=1)
    return np.nan_to_num(x)[B].sum(axis=1)/np.where(den>0,den,np.nan)[:,None]
reports=[];ci=[]
for day in [1,3,5,8,11]:
    u=a[a.day==day]
    for period,g in [('full',u),('post',u[u.post]),('early',u[~u.post]),('possible',u[u.next_possible]),('strict',u[u.dominant&u.robust]),('small',u[u.gapRisk==0]),('large',u[u.gapRisk==1]),('rise',u[u.dIV>0]),('valid',u[u.alt==0])]:
        if day!=3 and period not in ['full','post']:continue
        for key in ['total']+fields+['driver','riseIV']:
            if key=='total':groups={'all':g}
            elif key=='driver':groups={x:g[g.driver==x] for x in ['spot','IV','other','missing']}
            elif key=='riseIV':groups={'nonrise':g[g.dIV<=0],'rise':g[g.dIV>0]}
            else:groups={i:g[g[key+'Risk']==i] for i in [0,1]}
            for group,f in groups.items():
                if len(f):reports.append(dict(day=day,period=period,feature=key,group=group,**summary(f)))
            if day==3 and period=='full' and key!='total':
                left,right=list(groups.values())[:2]
                dif=bootmeans(right)-bootmeans(left)
                for j,metric in enumerate(['recover','bad','more']):
                    ci.append(dict(feature=key,metric=metric,diff=right[metric].mean()-left[metric].mean(),lo=np.nanpercentile(dif[:,j],2.5),hi=np.nanpercentile(dif[:,j],97.5),valid=np.isfinite(dif[:,j]).sum()))
save(reports,'groups')
save(ci,'contrasts')
print('landmarks',a[a.day.isin([1,3,5,8,11])].groupby('day').size().to_dict(),'max gap error',a.error.abs().max())

# Early liquidity warning at close. After an order, keep retrying.
def tick(x):return .01 if x<10 else .05
orders_out=[];opps=[]
for case,n in [('main',5),('prev1',1),('prev10',10),('all5',5)]:
    bench=ledger(case)
    cap=ledger(case,'H4')
    for roll,g in p.groupby('roll'):
        g=g.reset_index(drop=True)
        e=len(g)-1
        b=g.iloc[0]
        base=bench.loc[roll]
        levels=g.minvol.values
        liquid=levels>n
        active=g.closeok.values&liquid
        trade=g.openok.values & np.r_[False,liquid[:-1]] & (g.day.values<e)
        prior=g.minvol.shift().rolling(3).median().values
        signal=np.flatnonzero(active & g.S1pass.values)
        stop=signal[0] if len(signal) else e
        miss=(g.day.values>0)&(g.day.values<stop)&active&(g.gain.values<g.S1goal.values)&bool(base.entered)
        if base.entered:assert (stop+1 if stop<e else 0)==base.order
        low=np.flatnonzero((~liquid)&(g.day.values<e))
        firstlow=low[0] if len(low) else e
        rules={'W20':levels<=20,'W10':levels<=10,'W50':levels<=50,'drop':levels<=prior*.25}
        for d in np.flatnonzero(miss):
            eligible=np.flatnonzero(trade & (g.day.values>d))
            j=eligible[0] if len(eligible) else e
            pay=g.Copen[j]+g.Popen[j] if j<e else b.pay
            cost=tick(b.call)+tick(b.put)+(tick(g.Copen[j])+tick(g.Popen[j]) if j<e else 0.)
            opps.append(dict(case=case,roll=roll,day=d,date=g.date[d],minvol=levels[d],prior=prior[d],fill=j,firstlow=firstlow,
                  before=d<firstlow,thin5=any((low>d)&(low<=d+5)),preempt=j<firstlow<e,
                  effect=(b.prem-pay-cost)*1e4/b.Kp-base.gross+base.unit,**{k:v[d] for k,v in rules.items()}))
        for rule in ['S1','H4']+list(rules):
            trial=cap.loc[roll] if rule=='H4' else base
            hits=np.flatnonzero(miss&rules[rule]) if rule in rules else []
            d=hits[0] if len(hits) else 0
            j=trial.held
            gross,unit=trial.gross,trial.unit
            if d:
                candidates=np.flatnonzero(trade&(g.day.values>d))
                j=candidates[0] if len(candidates) else e
                assert j<=base.held and j>d
                pay=g.Copen[j]+g.Popen[j] if j<e else b.pay
                gross=(b.prem-pay)*1e4/b.Kp
                unit=(tick(b.call)+tick(b.put)+(tick(g.Copen[j])+tick(g.Popen[j]) if j<e else 0.))*1e4/b.Kp
            orders_out.append(dict(case=case,roll=roll,rule=rule,entered=base.entered,day=d,alert=g.date[d] if d else '',firstlow=firstlow if firstlow<e else np.nan,
                end=g.date[j] if base.entered else '',held=j,original=base.held,advanced=int(j<base.held),filled=int(d>0 and j<e),
                preempt=int(d>0 and j<firstlow<e and firstlow<=base.held),danger5=int(d>0 and any((low>d)&(low<=d+5))),
                gross=gross,unit=unit,cd=b.cd,net=gross-unit,change=gross-unit-base.gross+base.unit))
O=pd.DataFrame(orders_out)
Q=pd.DataFrame(opps)
save(O,'orders')
save(Q,'opportunities')
def metrics(y,c):
    nav=(1+c+y/1e4).cumprod()
    return dict(tail=y.nsmallest(int(np.ceil(.05*len(y)))).mean(),worst=y.min(),avg=y.mean(),cagr=100*(nav.iloc[-1]**(12/len(y))-1),
                mdd=100*(nav/nav.cummax().clip(lower=1)-1).min())
records=[]
for (case,rule),group in O.groupby(['case','rule']):
    for period,g in [('full',group),('post',group[group.roll>='2021'])]:
        for fees in [1,2]:
            z=g.gross-fees*g.unit
            records.append(dict(case=case,rule=rule,period=period,ticks=fees,N=len(g),entries=g.entered.sum(),warn=g.day.gt(0).sum(),filled=g.filled.sum(),
                   advanced=g.advanced.sum(),danger5=g.danger5.sum(),preempt=g.preempt.sum(),**metrics(z,g.cd)))
save(records,'liquidity')
# Distinct months with first liquidity break while still holding S1.
breaks=[]
for row in O[(O.rule=='S1')&(O.entered==1)&(O.firstlow<=O.held)].itertuples():
    y=Q[(Q.case==row.case)&(Q.roll==row.roll)&Q.before]
    cand=y[y.preempt]
    breaks.append(dict(case=row.case,roll=row.roll,firstlow=row.firstlow,held=row.held,baseline=row.net,observed=len(y),possible=len(cand),
                     first_gain=cand.effect.iloc[0] if len(cand) else np.nan,last_gain=cand.effect.iloc[-1] if len(cand) else np.nan))
save(breaks,'breaks')
print('liquidity',len(O),'decisions',len(Q),'breaks',len(breaks))

# Exploratory follow-up after looking at W20 and drop. Reassign actual advanced
# (alert day, execution day) pairs among eligible misses, no reuse of cycles.
def match(rule,period,seed):
    base=O[(O.case=='main')&(O.rule==rule)].set_index('roll').loc[idx]
    if period=='post':base=base[base.index>='2021']
    q=Q[(Q.case=='main')&Q.roll.isin(base.index)].copy()
    q=q[q['fill']<q.roll.map(base.original)]
    keys=sorted(set(zip(q.day,q['fill'])))
    keymap={key:i+1 for i,key in enumerate(keys)}
    mat=np.full((len(base),len(keys)+1),np.nan)
    mat[:,0]=0
    for t0 in q.itertuples():mat[base.index.get_loc(t0.roll),keymap[t0.day,t0.fill]]=t0.effect
    act=np.array([keymap[row.day,row.held] if row.advanced else 0 for row in base.itertuples()])
    I=np.arange(len(act))
    assert np.allclose(mat[I,act],base.change)
    pool=I[np.isfinite(mat[:,1:]).any(axis=1)]
    valid=np.isfinite(mat).tolist()
    current=act.tolist()
    rng=np.random.default_rng(seed)
    draws=10000
    paths=np.empty((draws,len(base)),dtype=np.int16)
    thin=100
    pairs=pool[rng.integers(len(pool),size=(draws*thin+10000,2))].tolist()
    moves=0
    for step,(i,j) in enumerate(pairs):
        u,v=current[i],current[j]
        if u!=v and valid[i][v] and valid[j][u]:
            current[i],current[j]=v,u
            moves+=1
        if step>=10000 and step%thin==thin-1:paths[(step-10000)//thin]=current
    assert (np.sort(paths,axis=1)==np.sort(act)).all()
    pnl=(base.net-base.change).values+mat[I,paths]
    assert np.isfinite(pnl).all()
    nav=np.cumprod(1+pnl/1e4+base.cd.values,axis=1)
    stats=dict(tail=np.sort(pnl,axis=1)[:,:int(np.ceil(.05*len(base)))].mean(axis=1),avg=pnl.mean(axis=1),
        mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav,axis=1))-1).min(axis=1),
        cagr=100*(nav[:,-1]**(12/len(base))-1))
    real=metrics(base.net,base.cd)
    for metric,sim in stats.items():
        matches.append(dict(rule=rule,period=period,seed=seed,metric=metric,actual=real[metric],median=np.median(sim),
            q05=np.percentile(sim,5),q95=np.percentile(sim,95),equal_better=(sim>=real[metric]-1e-7).mean(),
            lag=pd.Series(sim).autocorr(),moved=moves/len(pairs),unique=len(np.unique(paths,axis=0))))
matches=[]
for rule in ['drop','W20']:
    for period in ['full','post']:
        for seed in [13014,13015]:match(rule,period,seed)
save(matches,'matched')
# Full vs removing best rescues plus liquidity event linkage
impact=[]
for rule in ['drop','W20','W50']:
    z=O[(O.case=='main')&(O.rule==rule)]
    for period,g in [('full',z),('post',z[z.roll>='2021'])]:
        for count in [0,1,2,3]:
            h=g.drop(g.nlargest(count,'change').index)
            res=metrics(h.net,h.cd)
            ref=metrics(h.net-h.change,h.cd)
            impact.append(dict(rule=rule,period=period,drop=count,**{k:res[k]-ref[k] for k in res}))
save(impact,'impact')
samp=a[a.day==3].copy()
save(samp[fields].corr(method='spearman').reset_index(),'rank')
# Additional event sizes, premium normalization, observed short-horizon reversal
ss=p.set_index(['roll','day'])
ivclose=r.set_index(['roll','day'])
ranks=[]
for j in [1,3,5]:
    ix=pd.MultiIndex.from_arrays([samp.roll,samp.day+j])
    iv=ivclose.reindex(ix)
    samp['ivchg'+str(j)]=50*(iv.Cclose.values+iv.Pclose.values-samp.cv-samp.pv)
    samp['under'+str(j)]=100*(np.abs(ss.S.reindex(ix).values/samp.S0-1)-np.abs(samp.S/samp.S0-1))
samp['relative']=(samp.gap_prem>=samp[~samp.post].gap_prem.median()).astype(int)
samp['joint']=samp.gapRisk.astype(int).astype(str)+'_'+samp.driver
for key in ['gapRisk','driver','relative','joint','absdeltaRisk','distanceRisk','dIVRisk']:
    for group,g in samp.groupby(key):
        ranks.append(dict(key=key,group=group,n=len(g),loss50=(g.more<=-50).mean(),loss200=(g.more<=-200).mean(),
            loss500=(g.more<=-500).mean(),anyloss=(g.more<0).mean(),recovery=g.recover.mean(),bad=g.bad.mean(),
            **{f:g[f].mean() for j in [1,3,5] for f in ['ivchg'+str(j),'under'+str(j)]}))
save(ranks,'sensitivity')
print('post checks',len(matches),len(samp))
