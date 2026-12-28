"""P001 R010. Use from P001 with vol_forecast root argument."""
import sys,hashlib
from pathlib import Path
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.special import ndtr
out=Path(__file__).parent
files=[Path('runs/'+s+'.csv') for s in ['R009/paths','R007/ledger','R009/ledger','R007/summary']]+[Path(sys.argv[1])/'data/interim/k200_ohlc.parquet']
for f in files+[Path(__file__)]:
    with f.open('rb') as fd: print(f.name,hashlib.file_digest(fd,'sha256').hexdigest())
p,l,liq,ref=map(pd.read_csv,files[:4])
s=pd.read_parquet(files[4])
p['spot']=s.close.loc[pd.to_datetime(p.date)].values
p['opening']=s.open.loc[pd.to_datetime(p.date)].values
p['r']=365*np.log1p(p.cd)/(p.elapsed+p.days_left)
assert np.allclose(p.loc[p.days_left>0,'spot'],p.loc[p.days_left>0,'S'])
b=p[p.day==0].set_index('roll')
last=p[p.days_left==0].set_index('roll')
assert len(b)==133 and np.allclose(np.maximum(last.spot-last.Kc,0)+np.maximum(last.Kp-last.spot,0),b.pay)
l=l[l.group=='X']
xxx=l[l.strategy=='XXX'].set_index('roll')
w=l[l.strategy.isin(['S0','S1'])].copy()
w['hit']=w.day>0
w['xxx']=w.roll.map(xxx.bp)
w['effect']=w.bp-w.xxx
w['hold']=-w.effect
w['tail']=w.roll.isin(xxx.nsmallest(7,'bp').index)
w['fill']=p.set_index(['roll','date']).loc[list(zip(w.roll,w.end)),'fill'].values
w.loc[~w.hit,'fill']=np.nan
assert w[~w.hit].effect.abs().max()<1e-9
assert (w.effect-(w.roll.map(b.pay)-w['fill'])*1e4/w.roll.map(b.Kp)).abs().max()<1e-7
ids=['strategy','roll']
data=w[w.hit & (w.alt==0)][ids+['end']].merge(p,on='roll')
data=data[data.date>=data.end].copy()
assert data[data.date==data.end].days_left.min()>0
data=pd.concat([data[data.date==data.end].assign(first=1),data.assign(first=0)]).sort_values(ids+['day','first'],ascending=[True,True,True,False])
stack=[]
for cp,k,c in [('C','Kc',1),('P','Kp',-1)]:
    f=data.copy()
    f['cp']=cp
    f['c']=c
    f['K']=f[k]
    f['S']=np.where(f['first']==1,f.opening,f.spot)
    f['price']=np.where(f['first']==1,f[cp+'open'],np.where(f.days_left==0,np.maximum(c*(f.spot-f.K),0),f[cp+'close']))
    f['vol']=f[cp+'volume']
    stack.append(f[ids+['cp','c','K','Kp','S','price','date','first','days_left','r','vol']])
a=pd.concat(stack,ignore_index=True)
a['position']=a.groupby(ids+['cp']).cumcount()
cols=['T','D','G','V','E','time','linear','convex','iv','net']
def decompose(clock,carry=False):
    u=a.copy()
    u['h']=(u.days_left+clock*u['first'])/365
    def value(h,s,v,k,r,c):
        w=v*np.sqrt(np.maximum(h,1e-18))
        d=(np.log(s/k)+r*h)/w+w/2
        return np.where(h==0,np.maximum(c*(s-k),0),c*(s*ndtr(c*d)-k*np.exp(-r*h)*ndtr(c*(d-w))))
    h,s,k,r,c,px=u[['h','S','K','r','c','price']].values.T
    lo=np.full(len(u),1e-5)
    hi=np.full(len(u),6.)
    good=(value(h,s,lo,k,r,c)<px)&(value(h,s,hi,k,r,c)>px)
    for _ in range(54):
        mid=(lo+hi)/2
        test=value(h,s,mid,k,r,c)<px
        lo,hi=np.where(test,mid,lo),np.where(test,hi,mid)
    assert good[u['first']==1].all()
    assert abs(value(h,s,mid,k,r,c)[good]-px[good]).max()<1e-8
    u['sigma']=np.where(good,mid,np.nan)
    if not clock:u.loc[~good & (u.h>0)].to_csv(out/'skipped.csv',index=False)
    if carry:
        u['sigma']=u.groupby(ids+['cp']).sigma.ffill()
        u['price']=value(h,s,u.sigma.values,k,r,c)
    else:
        u=u[good|(u.h==0)].copy()
    keys=ids+['cp']

    u['sigma']=u.groupby(keys).sigma.ffill()
    y=u.groupby(keys).shift()
    mask=u['first']==0
    z=u[mask].copy()
    y=y[mask]
    for field in ['date','price','S','h','sigma','vol']:z['start_'+field]=y[field]
    z['skipped']=z.position-y.position-1
    z['terminal']=z.h==0
    h,s,v=y[['h','S','sigma']].values.T
    j,t,m=z[['h','S','sigma']].values.T
    k,r,c=z[['K','r','c']].values.T
    scale=1e4/z.Kp
    width=v*np.sqrt(h)
    d=(np.log(s/k)+r*h)/width+width/2
    phi=np.exp(-d*d/2)/np.sqrt(2*np.pi)
    delta=c*ndtr(c*d)
    gamma=phi/(s*width)
    vega=s*phi*np.sqrt(h)
    theta=-s*phi*v/(2*np.sqrt(h))-c*r*k*np.exp(-r*h)*ndtr(c*(d-width))
    z['D']=-delta*(t-s)*scale
    z['G']=-.5*gamma*(t-s)**2*scale
    z['V']=-vega*(m-v)*scale
    z['T']=theta*(j-h)*scale
    z['net']=(y.price-z.price)*scale
    z['E']=z.net-z[['D','G','V','T']].sum(axis=1)
    states=[[h,j],[s,t],[v,m]]
    vals={i:value(*[pair[(i>>b)&1] for b,pair in enumerate(states)],k,r,c) for i in range(8)}
    for key in ['time','linear','convex','iv']: z[key]=0.
    for order in permutations(range(3)):
        i=0
        for bit in order:
            n=i|(1<<bit)
            change=(vals[i]-vals[n])*scale/6
            if bit==1:
                tau=states[0][i&1]
                sig=states[2][i>>2]
                w0=sig*np.sqrt(np.maximum(tau,1e-18))
                x=(np.log(s/k)+r*tau)/w0+w0/2
                slope=np.where(tau==0,c*(np.sign(c*(s-k))+1)/2,c*ndtr(c*x))
                linear=-slope*(t-s)*scale/6
                z.linear+=linear
                z.convex+=change-linear
            else:z['time' if bit==0 else 'iv']+=change
            i=n
    assert z.convex.max()<1e-7
    assert (z.net-z[['time','linear','convex','iv']].sum(axis=1)).abs().max()<1e-6
    agg=z.groupby(ids)[cols].sum()
    agg['bridges']=z.skipped.gt(0).groupby([z.strategy,z.roll]).sum()
    agg['terminal_E']=z.E.where(z.terminal,0).groupby([z.strategy,z.roll]).sum()
    return z,agg
steps,agg=decompose(0)
steps.to_csv(out/'intervals.csv',index=False)
q=w.join(agg,on=ids)
assert q.net.count()==168 and (q.hold-q.net).abs().max()<1e-6
q.to_csv(out/'cycles.csv',index=False)
q[q['tail']].to_csv(out/'worst7.csv',index=False)
groups=[]
for clock,sub in [(0,q),(.25,w.join(decompose(.25)[1],on=ids))]:
    for key,g in sub[sub.net.notna()].groupby('strategy'):
        for label,z in [('all',g),('clean',g[g.bridges==0]),('tail',g[g['tail']]),('benefit',g[g.effect>0]),('cost',g[g.effect<0]),('drop3',g.drop(g.effect.nlargest(3).index))]:
            groups.append(dict(clock=clock,strategy=key,sample=label,n=len(z),**z[cols+['terminal_E']].mean().to_dict()))
summary=pd.DataFrame(groups)
summary.to_csv(out/'greeks.csv',index=False)
_,carry=decompose(0,True)
assert (carry.net-agg.net).abs().max()<1e-6
carry.groupby('strategy')[cols].mean().to_csv(out/'carry.csv')
print('skipped',steps.skipped.sum(),'max_error',abs(q.hold-q.net).max())
def metrics(bp,cd):
    y=np.asarray(bp)/1e4
    nav=np.cumprod(1+cd+y,axis=-1)
    dd=nav/np.maximum(1,np.maximum.accumulate(nav,axis=-1))-1
    dn=np.sqrt((np.minimum(y,0)**2).mean(axis=-1))
    with np.errstate(divide='ignore',invalid='ignore'):
        return dict(mean_bp=y.mean(axis=-1)*1e4,cagr=100*(nav[...,-1]**(12/y.shape[-1])-1),mdd=100*dd.min(axis=-1),sortino=np.where(dn>0,np.sqrt(12)*y.mean(axis=-1)/dn,np.nan))
def paired(g):
    u=metrics(g.bp,g.cd.to_numpy())
    v=metrics(g.xxx,g.cd.to_numpy())
    return {**u,**{'xxx_'+k:v[k] for k in u},**{'diff_'+k:u[k]-v[k] for k in u}}
rng=np.random.default_rng(10010)
idx=rng.integers(133,size=(10000,133))
for j in range(1,133):
    idx[:,j]=np.where(rng.random(10000)<1/3,idx[:,j],(idx[:,j-1]+1)%133)
events=[]; risk=[]; ci=[]; loo=[]; details=[]
for key,g in q.groupby('strategy'):
    g=g.set_index('roll').sort_index()
    h=g[g.hit]
    assert abs(g.effect.mean()-len(h)/133*h.effect.mean())<1e-9
    for label in [key,'XXX']:
        mt=metrics(g.bp if label==key else g.xxx,g.cd.to_numpy())
        for name,val in mt.items():assert abs(val-ref[(ref.group=='X')&(ref.strategy==label)][name].iloc[0])<1e-7
    gains=h.effect.clip(lower=0).sum()
    print(key,'n helpful, median,mean,gross,gross_cost,net',len(h[h.effect>0]),h.effect.median(),h.effect.mean(),gains,h.effect.clip(upper=0).sum(),h.effect.sum())
    print(g.nlargest(6,'effect')[['bp','xxx','effect','bridges']].round(2))
    for k in [0,1,2,3,5]:
        removed=g.nlargest(k,'effect')
        z=g.drop(removed.index)
        events.append(dict(strategy=key,drop=k,positive_share=removed.effect.sum()/gains,**paired(z)))
    for roll in g.index:loo.append(dict(strategy=key,omit=roll,**paired(g.drop(roll))))
    for name,w in [('hit',h),('unclosed',g[~g.hit]),('all',g)]:
        risk.append(dict(strategy=key,group=name,n=len(w),neg=(w.bp<0).sum(),neg_rate=(w.bp<0).mean(),avg=w.bp.mean(),loss=-w.bp.clip(upper=0).sum(),loss_share=w.bp.clip(upper=0).sum()/g.bp.clip(upper=0).sum(),
           downside_share=(w.bp.clip(upper=0)**2).sum()/(g.bp.clip(upper=0)**2).sum(),tail_n=g.nsmallest(7,'bp').index.isin(w.index).sum(),tail_avg=w.bp.nsmallest(7).mean(),xxx_avg=w.xxx.mean(),xxx_neg=(w.xxx<0).sum(),xxx_loss_share=w.xxx.clip(upper=0).sum()/g.xxx.clip(upper=0).sum()))
    left=metrics(g.bp.values[idx],g.cd.values[idx])
    right=metrics(g.xxx.values[idx],g.cd.values[idx])
    for name in left:
        diff=left[name]-right[name]
        ci.append([key,name,np.isfinite(diff).sum(),*np.nanpercentile(diff,[2.5,97.5])])
    for label,u in [('all',g),('no_alt',g[g.alt==0]),('no_bridges',g[~g.hit|(g.bridges==0)]),('pre2026',g[g.index<'2026']),('no_july',g.drop('2026-07-10'))]:
        details.append(dict(strategy=key,sample=label,n=len(u),**paired(u)))
    for (mode,n),u in liq[(liq.strategy==key)&liq['mode'].isin(['signal','both','high','entry_both'])].groupby(['mode','limit']):
        u=u.set_index('roll')
        base=g.xxx.where(u.entered.eq(1),0)
        z=g.assign(bp=u.bp,xxx=base,change=u.bp-base)
        for k in [0,3]:
            details.append(dict(strategy=key,sample=f'{mode}_{n}_drop{k}',n=len(z)-k,**paired(z.drop(z.nlargest(k,'change').index))))
for name,rows in [('events',events),('risk',risk),('sensitivity',details),('leave_one',loo)]:
    df=pd.DataFrame(rows)
    df.to_csv(out/(name+'.csv'),index=False)
    if name in ['events','risk']:print(df.round(3).to_string(index=False))
intervals=pd.DataFrame(ci,columns='strategy metric valid lower upper'.split())
intervals.to_csv(out/'ci.csv',index=False)
print(intervals)

# Cross-check outcome buckets, signs and approximation errors
buckets=[]
for key,g in q.groupby('strategy'):
    h=g[g.hit]
    for name,u in [('all',h),('expiry_loss',h[h.xxx<0]),('expiry_nonloss',h[h.xxx>=0]),('avoided',h[h.effect>0]),('foregone',h[h.effect<0]),('alt',h[h.alt>0])]:
        buckets.append(dict(strategy=key,bucket=name,n=len(u),total=u.effect.sum(),average=u.effect.mean(),median=u.effect.median(),strategy_bp=u.bp.sum(),expiry_bp=u.xxx.sum()))
    assert (h.effect>0).sum()+(h.effect<0).sum()==len(h)
    leg=steps[steps.strategy==key]
    for label,u in [('all',leg),('expiry',leg[leg.terminal]),('joined',leg[leg.skipped>0])]:
        print(key,label,len(u),'signed errors and abs error ratios',u.E.sum()/h.net.count(),u.E.abs().sum()/u.net.abs().sum())
    print(key,'fixed tail',g[g['tail']][['bp','xxx','effect']].mean().to_dict())
    assert np.allclose(h[h.alt==0].effect,-h[h.alt==0][['T','D','G','V','E']].sum(axis=1),atol=1e-6,rtol=0)
    assert abs(h.effect.sum()+h.net.sum()-h[h.alt>0].effect.sum())<1e-6
    assert abs(g.bp.sum()-g.xxx.sum()-g.effect.sum())<1e-6
pd.DataFrame(buckets).to_csv(out/'buckets.csv',index=False)
print('PASS: ledger, settlement, zero differences, paired means, R007 metrics, leg sums and six-order repricing')
