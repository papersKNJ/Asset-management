"""P001 R019 v1. Run from project root with vol_forecast directory as argument."""
from pathlib import Path
import sys, hashlib, platform
import pandas as pd
import numpy as np
import scipy, pyarrow
from scipy.special import ndtr

out=Path('runs/R019')
idx=Path(sys.argv[1])/'data/interim/k200_ohlc.parquet'
inputs=[idx,Path(__file__),Path('tests/test_R019.py')]
def read(key):
    f=Path('runs')/(key+'.csv')
    inputs.append(f)
    return pd.read_csv(f)
def save(df,key):
    df.to_csv(out/(key+'.csv'),index=False)
def first(mask,default):
    t=np.flatnonzero(mask)
    return int(t[0]) if len(t) else default

p=read('R009/paths').sort_values(['roll','day'])
states=read('R002/states').set_index('date')
a=read('R017/inputs').set_index('roll').sort_index()
before=read('R012/entry').set_index('roll').before
spot=read('R006/paths').query('day==0').set_index('roll').S0
tar=read('R007/targets').set_index('roll')
risk=read('R007/risk').set_index(['roll','day'])
px=pd.read_parquet(idx).sort_index().close
rv=np.log(px).diff().rolling(21).std()*np.sqrt(252)*100
a['rv21']=rv.loc[pd.to_datetime(a.known)].values
assert np.array_equal(a.C,states.loc[a.known,'C'])
assert len(a)==133 and np.array_equal(a.index,p.roll.unique())
print(platform.python_version(),pd.__version__,np.__version__,scipy.__version__,pyarrow.__version__)
q=p[p.day.isin([1,2])].copy().reset_index(drop=True)
valid=(q.skip==0)&q.closeok
assert len(q)==266 and np.array_equal(valid,q.minvol>0)
t=tar.loc[q.roll].reset_index(drop=True)
h=q.days_left/365
s0=q.roll.map(spot)
z=risk.loc[pd.MultiIndex.from_frame(q[['roll','day']])].reset_index()
assert (z.loc[valid,'imputed']==0).all()
def value(s,iv):
    v=0.
    for c,k,l in [(1,q.Kc,'C'),(-1,q.Kp,'P')]:
        vol=t[l+'open'] if iv=='entry' else z[l+'close']
        w=vol*np.sqrt(h)
        d=(np.log(s/k)+t.r0*h)/w+w/2
        v+=c*(s*ndtr(c*d)-k*np.exp(-t.r0*h)*ndtr(c*(d-w)))
    return v
prices=dict(obs=q.mark,flatIV=value(q.S,'entry'),flatS=value(s0,'close'),time=value(s0,'entry'))
err=(value(q.S,'close')-q.mark)[valid].abs().max()
print('close inversion max err',err)
assert err<1e-7
q['div']=((z.Cclose+z.Pclose-t.Copen-t.Popen)*50).where(valid)
q['iv_bp']=((prices['flatIV']-q.mark)*1e4/q.Kp).where(valid)
for k,v in prices.items():
    q[k]=v.where(valid)
    for m in ['S1','S0']:
        flag=valid&(q.prem-v>=q[m+'goal']-1e-8)
        if k=='obs': assert (flag==q[m+'pass']).all()
        q[m+k]=flag.astype(int)
save(q[['roll','date','day','div','iv_bp','minvol','S1goal','S0goal','prem',*prices,
        *[m+k for m in ['S1','S0'] for k in prices]]],'days')
def tick(x):return .01 if x<10 else .05
detail=[]
for roll,gg in p.groupby('roll'):
    g=gg.reset_index(drop=True)
    e=len(g)-1
    b=g.iloc[0]
    assert np.array_equal(g.day,np.arange(e+1))
    s=px.loc[pd.to_datetime(g.date)].to_numpy()
    assert np.allclose(s[:-1],g.S[:-1])
    move=abs(s/spot[roll]-1)
    j=first(move>=.02,e+1)
    back=first(move[j+1:j+6]<=.01,6)+j+1 if j+5<=e else e+9
    a.loc[roll,'breach']=j
    a.loc[roll,'back']=int(j+5<=e and back<=j+5)
    for m in ['S1','S0']:
        hits=g[m+'pass'].values[:e]
        day=first(hits,e)
        a.loc[roll,m+'hit']=day if day<e else 0
        a.loc[roll,m+'later']=int(hits[3:].any())
        a.loc[roll,m+'before']=int(day<min(j,e))
        a.loc[roll,m+'return']=int(back<=j+5 and back<=day<e)
    B=np.diff(states.loc[[a.at[roll,'known'],*g.date[:e]],'B'])==1
    SL=(s[:e]>=b.Kc)|(s[:e]<=b.Kp)
    eligible=int(before[roll]>5 and b.openok)
    assert eligible==a.at[roll,'enter']
    for rule,mask in [('B',B),('SL',SL)]:
        for policy in ['keep','rescan']:
            sig=first(mask if policy=='keep' else mask&(g.skip.values[:e]==0),e)
            for mode in (['orig','settle','valid']+(['v0','v1','v5','v10'] if policy=='keep' else [])):
                d=min(sig+1,e)
                if mode.startswith('v'):
                    ok=g.openok&(g.day>sig)&(g.day<e)
                    if mode!='valid':ok &= g.minvol.shift(1)>int(mode[1:])
                    d=first(ok,e)
                buy=d<e or (sig<e and mode=='orig')
                row=g.iloc[d]
                alt=int(row.alt) if buy else 0
                price=(row['fill'] if mode in ['orig','settle'] else row.Copen+row.Popen) if buy else b.pay
                gross=(b.prem-price)*1e4/b.Kp
                cost=tick(b.call)+tick(b.put)
                if buy and not alt: cost+=tick(row.Copen)+tick(row.Popen)
                net=gross-cost*1e4/b.Kp if not alt else np.nan
                detail.append(dict(roll=roll,rule=rule,policy=policy,mode=mode,enter=eligible,
                    sig=sig if sig<e else -1,signal=g.date[sig] if sig<e else '',
                    vol=g.minvol[sig] if sig<e else np.nan,end=row.date,held=d,buy=int(buy),
                    wait=max(0,d-sig-1),alt=alt,price=price,gross=gross,net=net))
ledger=pd.DataFrame(detail)
save(ledger,'ledger')
assert np.isfinite(ledger.gross).all()


cyc=(a.C==0).values
a['skew']=(tar.Popen-tar.Copen)*100
a['dte']=p.groupby('roll').days_left.first()
a['target']=tar.S1/p.groupby('roll').prem.first()
for d in (1,2):
    block=q[q.day==d].set_index('roll')
    for col in ('minvol','div','iv_bp'):
        a[col+str(d)]=block[col]
# Broad denominators, including months with no liquid close.
frequency=[]
reg=[]
for m in ('S1','S0'):
    for label,cut,use in [('all',0,np.ones(len(a),bool)),('gt5',5,np.ones(len(a),bool)),
                          ('pre',0,a.year<2021),('post',0,a.year>=2021)]:
        hits={k:((q[m+k]==1)&(q.minvol>cut)).values.reshape(-1,2) for k in prices}
        late=p[(p.day>2)&(p.date<p.expiry)&(p.minvol>cut)&p[m+'pass']].roll.unique()
        f=pd.DataFrame(index=a.index)
        for k,y in hits.items():
            f[k]=y.any(axis=1).astype(int)
        f['d1']=hits['obs'][:,0].astype(int)
        f['d2']=f.obs-f.d1
        f['iv_contrib']=(f.obs-f.flatIV+f.flatS-f.time)/2
        f['spot_contrib']=f.obs-f.time-f.iv_contrib
        f['later']=f.index.isin(late).astype(int)
        f['latefirst']=(1-f.obs)*f.later
        f['total']=f.obs+f.latefirst
        f['hybrid']=np.maximum(f.later,f.flatIV)
        f['added']=f.obs*(1-f.flatIV)
        f['lost']=(1-f.obs)*f.flatIV
        f['accelerated']=f.added*f.later
        f['delayed']=f.lost*f.later
        if label=='all':
            assert np.array_equal(f.total,a[m+'hit']>0)
            assert np.array_equal(f.later,a[m+'later'])
            for key in ['return','before']: f[key]=a[m+key]
            for key in f:a[m+'_'+key]=f[key]
        for c in [0,1]:
            sub=f.loc[use&(a.C==c)]
            frequency.append(dict(goal=m,sample=label,C=c,n=len(sub),**sub.sum().to_dict()))
    controls=['iv','skew','rv21','dte','target']
    g=a.dropna(subset=controls+['div1','div2'])
    for label,cols in [('complete',[]),('entry',controls),('with_IV',controls+['div1','div2'])]:
        X=np.column_stack((np.ones(len(g)),1-g.C,g[cols]))
        beta,_,rank,_=np.linalg.lstsq(X,100*g[m+'_obs'],rcond=None)
        assert rank==X.shape[1]
        reg.append(dict(goal=m,spec=label,n=len(g),cyc_pp=beta[1]))
save(pd.DataFrame(reg),'lpm')
fr=pd.DataFrame(frequency)
save(fr,'frequency')
print(fr[fr['sample']=='all'].T)
print(pd.DataFrame(reg))
summary=[]
for c,g in a.groupby('C'):
    for d in ['1','2']:
        x=g['div'+d].dropna()
        summary.append(dict(C=c,day=d,n=len(x),mean=x.mean(),median=x.median(),decline=(x<0).mean(),iv_bp=g['iv_bp'+d].mean()))
print(pd.DataFrame(summary))
save(pd.DataFrame(summary),'iv')
a=a.copy()
stats=[]
for (pol,mode),l in ledger.groupby(['policy','mode']):
    u=l[l.rule=='B'].set_index('roll')
    w=l[l.rule=='SL'].set_index('roll')
    key=pol+'_'+mode
    a[key]=u.gross-w.gross
    for sample,mask in [('all',a.enter>=0),('common',a.enter==1),('cash',a.enter==1)]:
        den=len(a) if sample=='cash' else mask.sum()
        x,y=u.loc[mask],w.loc[mask]
        def avg(s):return s.sum(skipna=False)/den
        stats.append(dict(policy=pol,mode=mode,sample=sample,n=den,entered=len(x),
            B=avg(x.gross),SL=avg(y.gross),gap=avg(x.gross-y.gross),Bnet=avg(x.net),
            SLnet=avg(y.net),gapnet=avg(x.net-y.net),Bbuy=x.buy.sum(),SLbuy=y.buy.sum(),
            Bwait=(x.wait>0).sum(),SLwait=(y.wait>0).sum(),Balt=(x.alt>0).sum(),SLalt=(y.alt>0).sum()))
stats=pd.DataFrame(stats)
save(stats,'comparison')
print(stats[stats['sample']=='all'].round(3).to_string(index=False))
a['rescan_change']=a.rescan_orig-a.keep_orig
a['signal_effect']=(a.rescan_change+a.rescan_valid-a.keep_valid)/2
a['expiry_effect']=(a.keep_settle-a.keep_orig+a.rescan_settle-a.rescan_orig)/2
a['open_effect']=(a.keep_valid-a.keep_settle+a.rescan_valid-a.rescan_settle)/2
assert np.allclose(a.signal_effect+a.expiry_effect+a.open_effect,a.rescan_valid-a.keep_orig)
print(a[['signal_effect','expiry_effect','open_effect']].mean())
save(a.reset_index(),'months')
n=len(a)
rng=np.random.default_rng(19019)
ix=rng.integers(n,size=(10000,n))
restart=rng.random(ix.shape)<1/3
for k in range(1,n):ix[:,k]=np.where(restart[:,k],ix[:,k],(ix[:,k-1]+1)%n)
tests=[]
for name,v in [('H013',100*(a.S1_obs-a.S1_flatIV)),('H014',a.rescan_change)]:
    def est(i):
        y=v.values[i]
        if name=='H014':return np.mean(y,axis=-1)
        c=cyc[i]
        return (y*c).sum(axis=-1)/c.sum(axis=-1)-(y*~c).sum(axis=-1)/(~c).sum(axis=-1)
    ids=np.arange(n)
    boot=est(ix)
    keep=np.isfinite(boot)
    lo,low,high,hi=np.quantile(boot[keep],[.0125,.025,.975,.9875])
    influence=v.values/np.where(cyc,cyc.sum(),(~cyc).sum()) if name=='H013' else v.values/n
    order=np.argsort(-abs(influence),kind='stable')
    tests.append(dict(hyp=name,estimate=est(ids),lo95=low,hi95=high,lo975=lo,hi975=hi,
        finite=keep.sum(),zero_effect=np.isclose(boot,0,atol=1e-10).sum(),
        no_changes=(v.values[ix]==0).all(axis=1).sum(),top=a.index[order[0]],drop1=est(order[1:]),
        second=a.index[order[1]],drop2=est(order[2:]),top_ties=np.isclose(abs(influence),abs(influence[order[0]])).sum()))
print(pd.DataFrame(tests).T)
save(pd.DataFrame(tests),'effects')
save(pd.DataFrame([dict(file=str(f.relative_to(Path.cwd())) if f==Path(__file__) else
    ('data/interim/'+f.name if f==idx else str(f)),sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    for f in inputs]),'hashes')
