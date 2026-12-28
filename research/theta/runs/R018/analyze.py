"""P001 R018 v1. Run from P001. Uses prior immutable outputs only."""
import hashlib,sys
from pathlib import Path
import pandas as pd
import numpy as np
out=Path(__file__).parent
def trace(f): print(f,hashlib.sha256(f.read_bytes()).hexdigest())
print(sys.version,np.__version__,pd.__version__)
trace(Path(__file__))
def read(k):
    f=out.parent/(k+'.csv')
    trace(f)
    return pd.read_csv(f)
def save(t,k): pd.DataFrame(t).to_csv(out/(k+'.csv'),index=False)
d=read('R017/inputs').set_index('roll').sort_index()
weights=read('R017/schedule').set_index('roll')
l=read('R012/ledger').query("case=='main'").copy()
fw=read('R012/walk').query("case=='main' and ticks==1 and rule=='FW'")
q=read('R014/signals').sort_values(['roll','day'])
risk=read('R007/risk')
prices=read('R009/paths')
old=read('R015/variants')
l['net']=l.gross-l.unit
s=l[l.plan=='S1'].set_index('roll').loc[d.index]
post=d[d.year>=2021]
idx=post.index
assert len(d)==133 and len(post)==68 and np.array_equal(idx,weights.index)
assert s.entered.sum()==128 and np.allclose(d.main,s.net)
assert (d.known<d.index).all() and (d.expiry.values[:-1]<d.index[1:]).all()
assert not q.duplicated(['roll','day']).any() and q['case'].eq('main').all()
q=q[['roll','date','day','expiry','gap','effect','unit','fill','orig']].copy()
q['high']=q.roll.map(d.A).astype(int)
q['year']=q.roll.map(d.year)
q['trigger']=q.roll.map(s.order)>0
q['repurchased']=q.roll.map(s.buy)==1
q['netS']=q.roll.map(s.net)
q['now']=q.netS+q.effect
q['gain']=-q.effect
q['positive']=q.gain>1e-7
q['adverse']=q.gain< -1e-7
q['tail']=q.gain<=-100
q['flip']=(q.now<0)&(q.netS>0)
q['continuous']=q.groupby('roll').cumcount()+1==q.day
assert ((q['fill']>q.day)&(q['fill']<=q.orig)).all()
assert (q.loc[q.trigger,'date']<q.loc[q.trigger,'roll'].map(s.decision)).all()
a=q[(q.day==3)&q.continuous].copy()
med=a.loc[a.year<2021,'gap'].median()
q['large']=q.gap>=med
save(q,'decisions')
def blocks(n):
    rng=np.random.default_rng(18018)
    I=rng.integers(n,size=(10000,n))
    reset=rng.random(I.shape)<1/3
    for j in range(1,n):I[:,j]=np.where(reset[:,j],I[:,j],(I[:,j-1]+1)%n)
    return I
def ci(x,m=1):
    v=x[1:][np.isfinite(x[1:])]
    a,b,c,e=np.quantile(v,[.025,.975,.025/m,1-.025/m]) if len(v) else [np.nan]*4
    return dict(value=x[0],lo=a,hi=b,adjL=c,adjH=e,valid=len(v))
def desc(g):
    return dict(n=len(g),target=g.trigger.sum(),buy=g.repurchased.sum(),p_target=g.trigger.mean(),
        win=g.positive.sum(),p_win=g.positive.mean(),negative=g.adverse.sum(),n100=g['tail'].sum(),p100=g['tail'].mean(),
        mean=g.gain.mean(),median=g.gain.median(),worst=g.gain.min(),flip=g['flip'].sum(),gapMedian=g.gap.median(),
        profit=g.gain.clip(lower=0).sum(),loss=g.gain.clip(upper=0).sum(),
        rank_corr=g.gap.rank().corr(g.gain.rank()) if len(g)>2 and g.gain.nunique()>1 else np.nan)
groups=[];stats=[];cells=[];byday=[]
for label,frame in [('all',d),('pre',d[d.year<2021]),('post',post)]:
    frameq=q[q.roll.isin(frame.index)]
    I=blocks(len(frame))
    for key,z in [('first',frameq.drop_duplicates('roll')),('day3',frameq[(frameq.day==3)&frameq.continuous]),('day7',frameq[(frameq.day==7)&frameq.continuous])]:
        assert z.roll.is_unique
        def draw(g,v):
            x=g.set_index('roll')[v].reindex(frame.index).to_numpy(float)
            b=x[I]
            n=np.isfinite(b).sum(axis=1)
            return np.r_[g[v].mean(),np.nansum(b,axis=1)/np.where(n>0,n,np.nan)]
        h={}
        for risklevel in [0,1]:
            g=z[z.high==risklevel]
            groups.append(dict(period=label,key=key,high=risklevel,**desc(g)))
            h[risklevel]={v:draw(g,v) for v in ['trigger','positive','gain','tail']}
            for v,x in h[risklevel].items():
                stats.append(dict(period=label,key=key,contrast=str(risklevel),metric=v,**ci(x)))
            if key=='day3':
                for flag in [False,True]:
                    cell=g[g.large==flag]
                    cells.append(dict(period=label,high=risklevel,large=flag,cut=med,**desc(cell)))
                h[risklevel]['slope']=draw(g[g.large],'tail')-draw(g[~g.large],'tail')
        for v in h[0]:
            stats.append(dict(period=label,key=key,contrast='high-low',metric=v,**ci(h[1][v]-h[0][v])))
    for (day,k),g in frameq[frameq.day<=12].groupby(['day','high']):
        byday.append(dict(period=label,day=day,high=k,**desc(g)))
save(groups,'recovery_risk');save(stats,'risk_ci');save(cells,'interaction');save(byday,'days')
print('PASS H042-043',len(a),med)

# Annual expanding day-specific thresholds. No risk-specific re-fitting.
trainlog=[];alerts=[]
Q=q[q.day<=12].copy()
for yr,frame in post.groupby('year'):
    past=Q[Q.expiry<frame.index.min()]
    assert past.year.max()<yr
    by=past.groupby('day').gap
    t=by.quantile([.25,.5,.75]).unstack()
    t.columns=['p25','p50','p75']
    t['n']=by.size()
    assert len(t)==12 and t.notna().all().all()
    trainlog.append(t.reset_index().assign(year=yr,first=frame.index.min(),through=past.expiry.max()))
    alerts.append(Q[Q.year==yr].join(t,on='day'))
save(pd.concat(trainlog),'thresholds')
u=pd.concat(alerts)
columns=['entered','net','unit','cd','held','end','year']
def fixed(g):
    z=g.set_index('roll').loc[idx,columns].copy()
    z['alert']=0
    z['signal']=''
    return z
book={'S1':fixed(l[l.plan=='S1']),'FW':fixed(fw)}
for k in range(2,13):book['F'+str(k)]=fixed(l[l.plan=='F'+str(k)])
dates=prices.set_index(['roll','day']).date
rules={'D':(50,50),'M':(75,25),'looseLow':(75,50),'tightHigh':(50,25),'reverse':(25,75),'D25':(25,25),'D75':(75,75)}
for key,(lo,hi) in rules.items():
    z=book['S1'].copy()
    cutoff=np.where(u.high==1,u['p'+str(hi)],u['p'+str(lo)])
    for row in u[u.gap>=cutoff].drop_duplicates('roll').itertuples():
        end=dates.loc[row.roll,row.fill]
        assert end>row.date
        z.loc[row.roll,['net','unit','held','end','alert','signal']]=[row.now,row.unit,row.fill,end,row.day,row.date]
    assert (z.held<=book['S1'].held).all()
    book[key]=z
for key,name in [('D','gap_1_50'),('D75','gap_1_75')]:
    z=old[old.rule==name].set_index('roll').loc[idx]
    assert np.allclose(book[key].net,z.net) and np.array_equal(book[key].held,z.held)
for k,g in book.items():
    assert np.array_equal(g.entered,post.enter)
    r=risk[risk.day<risk.roll.map(g.held)]
    g[['gamma','vega','imputed']]=r.groupby('roll')[['gamma','vega','imputed']].sum().reindex(idx,fill_value=0)
    g['high']=post.A.astype(int)
    g['weight']=weights.S1
    g['charge']=g.weight*post.stress
save(pd.concat(book,names=['rule','roll']).reset_index(),'ledger')
print('PASS paths',len(book))


def metrics(y,c):
    nav=np.cumprod(1+c+y/1e4,axis=-1)
    dn=np.sqrt(np.mean(np.minimum(y,0)**2,axis=-1))
    return dict(cagr=100*(nav[...,-1]**(12/y.shape[-1])-1),
        mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav,axis=-1))-1).min(axis=-1),
        sortino=np.sqrt(12)*y.mean(axis=-1)/np.where(dn>1e-10,dn,np.nan),
        avg=y.mean(axis=-1),tail=np.sort(y,axis=-1)[...,:int(np.ceil(.05*y.shape[-1]))].mean(axis=-1),
        worst=y.min(axis=-1),big=(y<=-100).sum(axis=-1))
def benefit(y,h,key,ref):
    late=h['S1']>h[ref]
    diff=y['S1']-y[ref]
    opp=np.where(late&(diff>1e-7),diff,0.)
    pos=np.where(h[key]>h[ref],y[key]-y[ref],0.)
    saved=np.minimum(opp,np.maximum(pos,0))
    return opp,saved,np.minimum(pos,0)
cash=post.cd.values
h={key:g.held.values for key,g in book.items()}
I=blocks(len(idx))
perf=[];recovery=[];path=[];deltas=[];drops=[];impact=[];annual=[]
for case,ticks in [('main',1),('double',2),('half',1)]:
    w=weights.S1.to_numpy() if case!='half' else .5*post.enter.values
    y={key:w*(g.net-(ticks-1)*g.unit).values for key,g in book.items()}
    sums={}
    for key,g in book.items():
        m=metrics(y[key],cash)
        perf.append(dict(case=case,rule=key,ticks=ticks,rms=np.sqrt(np.mean((w*post.stress)**2)),
            n=(w>0).sum(),alerts=(g.alert>0).sum(),earlier=(g.held<book['S1'].held).sum(),
            held=w@g.held/w.sum(),gamma=w@g.gamma,vega=w@g.vega,cost=w@g.unit*ticks,**m))
        saved={}
        for ref in ['F8','D']:
            pot,sav,loss=benefit(y,h,key,ref)
            saved[ref]=sav
            flip=(y[ref]<0)&(y['S1']>0)&(pot>0)
            recovery.append(dict(case=case,rule=key,ref=ref,n=(pot>0).sum(),potential=pot.sum(),kept=(sav>1e-7).sum(),
                amount=sav.sum(),share=sav.sum()/pot.sum(),flip=flip.sum(),turned=(flip&(y[key]>0)&(sav>0)).sum(),
                extraLoss=loss.sum(),total=(y[key]-y[ref]).sum()))
            if case=='main':
                path.append(pd.DataFrame(dict(rule=key,ref=ref,roll=idx,high=post.A.values,net=y[key],base=y[ref],s1=y['S1'],
                    potential=pot,saved=sav,lateLoss=loss,turned=flip&(y[key]>0)&(sav>0))))
        if case!='main':continue
        for yr in post.year.unique():
            sel=post.year.values==yr
            annual.append(dict(year=yr,rule=key,n=sel.sum(),total=y[key][sel].sum(),worst=y[key][sel].min(),saved=saved['F8'][sel].sum()))
        if key in ['M','D','S1','FW','F8','looseLow','tightHigh','reverse','D25','D75']:
            a=metrics(y[key][I],cash[I])
            sums[key]={k:np.r_[m[k],a[k]] for k in a}
            for ref,v in saved.items():sums[key]['saved'+ref]=np.r_[v.sum(),v[I].sum(1)]
    if case!='main':continue
    for ref in sums:
        if ref=='M':continue
        for metric,v in sums['M'].items():
            deltas.append(dict(ref=ref,metric=metric,**ci(v-sums[ref][metric],4)))
        delta=y['M']-y[ref]
        for side in ['best','worst']:
            order=np.argsort(-delta if side=='best' else delta,kind='stable')
            for n in [1,2]:
                keep=np.sort(order[n:])
                aa,bb=[metrics(y[k][keep],cash[keep]) for k in ['M',ref]]
                saved=[benefit(y,h,k,'F8')[1][keep].sum() for k in ['M',ref]]
                drops.append(dict(ref=ref,side=side,drop=n,rolls=' '.join(idx[order[:n]]),savedF8=saved[0]-saved[1],**{k:aa[k]-bb[k] for k in aa}))
        for j in np.flatnonzero((h['M']!=h[ref])|(abs(delta)>1e-7)):
            impact.append(dict(ref=ref,roll=idx[j],high=post.A.iloc[j],heldM=h['M'][j],heldRef=h[ref][j],
                M=y['M'][j],other=y[ref][j],change=delta[j]))
    for k,lo,hi in [('M','looseLow','tightHigh'),('M','D75','D25')]:
        assert np.allclose(y[k],np.where(post.A==0,y[lo],y[hi]))
    assert np.allclose(y['M']-y['D'],(y['looseLow']-y['D'])+(y['tightHigh']-y['D']))
for k,t in [('performance',perf),('preserved',recovery),('opportunities',pd.concat(path)),('comparison',deltas),
            ('removed',drops),('changes',impact),('annual',annual)]:
    save(t,k)
print('PASS H044-045',len(perf),len(deltas))


# Post hoc small-cell and concentration diagnostics.
from scipy.stats import fisher_exact
import scipy
print('scipy',scipy.__version__)
day3=q[(q.day==3)&q.continuous]
sensitivity=[]
for segment,g in [('all',day3),('large',day3[day3.large])]:
    table=pd.crosstab(g.high,g['tail']).reindex(index=[0,1],columns=[False,True],fill_value=0)
    assert table.loc[0,True]==0
    p=fisher_exact(table.values,alternative='two-sided').pvalue
    upper=1-.05**(1/table.loc[0].sum())
    z=g[g.high==1].sort_values('gain')
    for n in range(3):
        sensitivity.append(dict(segment=segment,p=p,upper=upper,drop=n,rolls=' '.join(z.roll.iloc[:n]),remaining=len(z)-n,
             highMean=z.gain.iloc[n:].mean(),highTail=z['tail'].iloc[n:].mean()))
save(sensitivity,'small_sample')
print('PASS sensitivity')
