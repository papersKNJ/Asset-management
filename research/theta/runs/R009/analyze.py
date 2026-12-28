"""P001 R009. From P001 pass vol_forecast as argument."""
from pathlib import Path
from hashlib import file_digest
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr

out=Path(__file__).parent
files=[Path('runs/'+s+'.csv') for s in ['R002/paths','R007/targets','R007/ledger','R007/summary','R008/cycles','R006/paths']]
files.append(Path(sys.argv[1])/'data/interim/k200_options.parquet')
for f in files+[Path(__file__)]:
    with f.open('rb') as stream: print(f.name,file_digest(stream,'sha256').hexdigest())
p,t,l,ref,old,x=map(pd.read_csv,files[:6])
t=t.set_index('roll')
p['day']=p.groupby('roll').cumcount()
p['expiry']=p.groupby('roll').date.transform('max')
p['elapsed']=(pd.to_datetime(p.date)-pd.to_datetime(p.roll)).dt.days
p['days_left']=(pd.to_datetime(p.expiry)-pd.to_datetime(p.date)).dt.days
assert len(t)==p.roll.nunique()==133 and not p.duplicated(['roll','date']).any()
o=pd.read_parquet(files[6],columns=['kind','date','expiry','cp','strike','open','high','close','volume','iv','iv_ok']).query("kind=='monthly'").set_index(['date','expiry','cp','strike'])
assert o.index.is_unique
p=p.merge(x[['roll','date','S']],on=['roll','date'],how='left',validate='1:1')
for cp,k,c in [('C',p.Kc,1),('P',p.Kp,-1)]:
    z=o.reindex(pd.MultiIndex.from_arrays([pd.to_datetime(p.date),pd.to_datetime(p.expiry),[cp]*len(p),k])).reset_index(drop=True)
    for col in z.columns: p[cp+col]=z[col]
    h=p.days_left/365
    r=p.roll.map(t.r0)
    v=z.iv.where(z.iv_ok)/100
    w=v*np.sqrt(h.where(h>0))
    d=(np.log(p.S/k)+r*h)/w+w/2
    p[cp+'model']=c*(p.S*ndtr(c*d)-k*np.exp(-r*h)*ndtr(c*(d-w)))
    p[cp+'error']=z.close-p[cp+'model']
p['minvol']=p[['Cvolume','Pvolume']].fillna(0).min(axis=1)
p['openok']=p.Popen.gt(0)&p.Copen.gt(0)
p['closeok']=p.Pclose.gt(0)&p.Cclose.gt(0)
p['prem']=p.call+p.put
p['gain']=p.prem-p.mark
p['model_gain']=p.prem-p.Cmodel-p.Pmodel
p['err_bp']=(p.mark-p.Cmodel-p.Pmodel)*1e4/p.Kp
assert (p.loc[p.days_left>0,'skip'].eq(1)==p.loc[p.days_left>0,'minvol'].le(0)).all()
assert np.allclose(p.loc[p.day==0,'prem'],(p.Copen+p.Popen)[p.day==0])
for key in ['S1','S0']:
    p[key+'goal']=p.roll.map(t[key])*p.elapsed
    p[key+'pass']=(p.gain>=p[key+'goal'])&(p.day>0)&(p.days_left>0)&(p.skip==0)
p.to_csv(out/'paths.csv',index=False)
jul='2026-07-10'
p[p.roll==jul].to_csv(out/'july.csv',index=False)
rows=[]
for roll,g in p.groupby('roll'):
    g=g.reset_index(drop=True)
    e=len(g)-1
    b=g.iloc[0]
    for key in ['S1','S0']:
        raw=g[key+'pass'].values
        for mode in ['base','signal','exit','both','high','entry_both','model_floor']:
            for n in ([0] if mode=='base' else [1,5,10]):
                active=not(mode=='entry_both' and b.minvol<=n)
                hits=raw if mode in ('base','exit') else raw & (g.minvol.values>n) & g.closeok.values
                if mode=='model_floor':
                    conservative=g.mark.copy()
                    for cp in 'CP':
                        thin=g[cp+'volume'].le(n)
                        conservative+=np.where(thin,(g[cp+'model']-g[cp+'close']).clip(lower=0),0.)
                    hits=raw & g.closeok.values & ((b.prem-conservative)>=g[key+'goal']).values
                i=int(np.argmax(hits)) if active and hits.any() else 0
                j=i+1 if i else e
                filled=bool(i)
                stress=0.
                if i and mode in ('both','exit','entry_both'):
                    eligible=np.flatnonzero((g.day>=j)&(g.minvol>n)&g.openok)
                    filled=bool(len(eligible))
                    j=int(eligible[0]) if filled else e
                if filled and mode=='high':
                    for cp in 'CP':
                        leg=g.iloc[j]
                        if leg[cp+'volume']<=n and leg[cp+'open']>0 and leg[cp+'high']>=leg[cp+'open']:
                            stress+=leg[cp+'high']-leg[cp+'open']
                cost=g['fill'][j]+stress if filled else b.pay
                if filled and mode in ('both','exit','entry_both'):
                    assert abs(cost-g.Copen[j]-g.Popen[j])<1e-8
                bp=(b.prem-cost)*1e4/b.Kp if active else 0.
                goal=g[key+'goal'][i]*1e4/b.Kp if i else np.nan
                rows.append(dict(strategy=key,mode=mode,limit=n,roll=roll,entered=int(active),day=i,signal=g.date[i] if i else '',
                    end=g.date[j] if active else '',sessions=j if active else 0,filled=int(filled),
                    delayed=int(i>0 and j>i+1),settled=int(i>0 and not filled),
                    signal_vol=g.minvol[i] if i else np.nan,exit_vol=g.minvol[j] if filled else np.nan,
                    alt=g.alt[j] if filled else 0,stress=stress,price=cost if active else np.nan,
                    decision_price=(conservative[i] if mode=='model_floor' else g.mark[i]) if i else np.nan,goal=goal,profit=g.gain[i]*1e4/b.Kp if i else np.nan,
                    gap=bp-g.gain[i]*1e4/b.Kp if i else np.nan,bp=bp,ret=b.cd+bp/1e4,
                    miss=int(i>0 and bp<goal),deficit=max(goal-bp,0.) if i else 0.))
q=pd.DataFrame(rows)
q.to_csv(out/'ledger.csv',index=False)
def metrics(g):
    nav=np.cumprod(1+g.ret.values)
    y=g.bp.values
    dn=np.sqrt(np.mean(np.minimum(y,0)**2))
    return dict(cagr=100*(nav[-1]**(12/len(g))-1),total_pct=100*(nav[-1]-1),
        mdd=100*(nav/np.maximum(1,np.maximum.accumulate(nav))-1).min(),
        sortino=np.sqrt(12)*y.mean()/dn if dn else np.nan,mean_bp=y.mean(),tail5=g.bp.nsmallest(5).mean())
results=[]; changes=[]
for (key,mode,n),u in q.groupby(['strategy','mode','limit'],sort=False):
    g=u.set_index('roll')
    base=q[(q.strategy==key)&(q['mode']=='base')].set_index('roll')
    h=g[g.day>0]
    f=h[h.filled==1]
    if mode=='base':
        orig=l[(l.group=='X')&(l.strategy==key)].set_index('roll')
        assert g.signal.equals(orig.signal.fillna('')) and g.end.equals(orig.end)
        assert np.allclose(g.bp,orig.bp,atol=1e-7,rtol=0)
        assert h.miss.eq(old[old.strategy==key].set_index('roll').miss).all()
        for k in ['cagr','mdd','sortino']:
            assert abs(metrics(g)[k]-ref[(ref.group=='X')&(ref.strategy==key)][k].iloc[0])<1e-8
    if mode in ('signal','both','high','entry_both'):
        assert (h.signal_vol>n).all() and ((g.day==0)|(g.day>=base.day)).all()
    if mode in ('exit','both','entry_both'): assert (f.exit_vol>n).all() and f.alt.sum()==0
    w=g.drop(jul)
    results.append(dict(strategy=key,mode=mode,limit=n,entered=g.entered.sum(),hits=len(h),early=(h.day<=2).sum(),
        lost=((g.day==0)&(base.day>0)).sum(),later=((g.day>base.day)&(base.day>0)).sum(),
        fills=len(f),delayed=h.delayed.sum(),settled=h.settled.sum(),alt=h.alt.sum(),miss=h.miss.sum(),
        miss_pct=100*h.miss.mean(),filled_miss=f.miss.sum(),filled_miss_pct=100*f.miss.mean(),deficit=h.deficit.sum(),
        held=g.loc[g.entered==1,'sessions'].mean(),gap=h.gap.mean(),**metrics(g),
        ex_july_hits=(w.day>0).sum(),ex_july_miss=w.miss.sum(),ex_july_deficit=w.deficit.sum(),
        ex_july_delta=metrics(w)['cagr']-metrics(base.drop(jul))['cagr']))
    diff=g.assign(old_day=base.day,old_end=base.end,old_bp=base.bp,old_miss=base.miss,delta_bp=g.bp-base.bp)
    changes.append(diff[(diff.day!=base.day)|(diff.end!=base.end)|(diff.delta_bp.abs()>1e-7)])
ss=pd.DataFrame(results)
ss.to_csv(out/'summary.csv',index=False)
pd.concat(changes).to_csv(out/'changes.csv')
print(ss[['strategy','mode','limit','hits','early','lost','later','delayed','settled','alt','miss','miss_pct','deficit','held','cagr','mdd','sortino','ex_july_delta']].round(3).to_string(index=False))

diagnostic=[]
for key in ['S1','S0']:
    origin=q[(q.strategy==key)&(q['mode']=='base')].set_index('roll')
    chosen=origin[origin.day>0].reset_index().merge(p,on=['roll','day'],validate='1:1',suffixes=('','_price'))
    for n in [1,5,10]:
        for cut,u in chosen.groupby(chosen.signal_vol<=n):
            diagnostic.append(dict(strategy=key,limit=n,low=cut,n=len(u),miss=u.miss.sum(),gap=u.gap.mean(),abs_error_bp=u.err_bp.abs().mean(),median_abs_error=u.err_bp.abs().median(),model_n=u.err_bp.count(),deficit=u.deficit.sum()))
        # independent first-hit lookup and settlement identity
        valid=p[p[key+'pass'] & (p.minvol>n) & p.closeok].drop_duplicates('roll').set_index('roll')
        test=q[(q.strategy==key)&(q['mode']=='signal')&(q.limit==n)].set_index('roll')
        assert (test.signal==valid.date.reindex(test.index).fillna('')).all()
        assert (test.bp.loc[test.day==0]-((p[p.day==0].set_index('roll').eval('(prem-pay)*10000/Kp')).loc[test.day==0])).abs().max()<1e-7
        assert not ((test.day>0)&(origin.day==0)).any()
        assert not (test[~test.index.str.startswith('2026')].bp!=origin[~origin.index.str.startswith('2026')].bp).any()
        assert test.loc[jul,'day']==0
pd.DataFrame(diagnostic).to_csv(out/'quality.csv',index=False)
print('PASS baseline, independent first hits, settlement, no pre-2026 changes')
