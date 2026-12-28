"""Independent scalar repricing, signal and transaction reconciliation."""
import sys, math, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
def read(f):return pd.read_csv('runs/'+f+'.csv')
for r in read('R019/hashes').itertuples():
    path=Path(sys.argv[1])/r.file if r.file.startswith('data/') else Path(r.file)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
m=read('R019/months').set_index('roll')
p=read('R009/paths')
u=read('R019/days').set_index(['roll','day'])
t=read('R007/targets').set_index('roll')
px=pd.read_parquet(Path(sys.argv[1])/'data/interim/k200_ohlc.parquet').sort_index()
l=read('R019/ledger')
assert len(l)==2660 and not l.duplicated(['roll','rule','policy','mode']).any()
assert len(m)==133 and (m.C==0).sum()==76
assert (pd.to_datetime(m.known)<pd.to_datetime(m.index)).all()
assert (u['div'].isna()==(u.minvol==0)).all()
print('hashes, keys, known dates PASS')
def cdf(x):return (1+math.erf(x/math.sqrt(2)))/2
def option(s,k,h,r,v,c):
    D=k*math.exp(-r*h)
    d2=(math.log(s/D)-v*v*h/2)/(v*math.sqrt(h))
    return c*(s*cdf(c*(d2+v*math.sqrt(h)))-D*cdf(c*d2))
errors=[]
for row in p[(p.day.isin([1,2]))&(p.minvol>0)].itertuples():
    k=row.roll
    s0=px.at[pd.Timestamp(k),'open']
    r=t.at[k,'r0']
    h=row.days_left/365
    H=(row.days_left+row.elapsed)/365
    z=u.loc[(k,row.day)]
    totals=np.zeros(4)
    for K,opening,closing,c in [(row.Kc,row.call,row.Cclose,1),(row.Kp,row.put,row.Pclose,-1)]:
        v=brentq(lambda x:option(s0,K,H,r,x,c)-opening,1e-6,8)
        w=brentq(lambda x:option(row.S,K,h,r,x,c)-closing,1e-6,8)
        totals+=[option(row.S,K,h,r,v,c),option(s0,K,h,r,w,c),option(s0,K,h,r,v,c),50*(w-v)]
    errors.append(abs(totals-z[['flatIV','flatS','time','div']].values.astype(float)))
assert len(errors)==263 and np.max(errors)<1e-7
print('263 liquid closes scalar IV inversion and repricing max errors',np.max(errors,axis=0))
for key,N,E in [('S0',89,67),('S1',82,59)]:
    back=read('R007/ledger').query("group=='X' and strategy==@key").set_index('roll').loc[m.index]
    assert np.array_equal(m[key+'hit'],back.day)
    assert (back.day>0).sum()==N and back.day.between(1,2).sum()==E
    for path in ('obs','time','flatIV','flatS'):
        f=(u.prem-u[path]>=u[key+'goal']-1e-8)&(u.minvol>0)
        assert np.array_equal(f.groupby(level=0).max(),m[key+'_'+path])
    assert np.allclose(m[key+'_total']-m[key+'_hybrid'],m[key+'_added']-m[key+'_accelerated']-m[key+'_lost']+m[key+'_delayed'])
assert m.S0_return.sum()==3 and m.S0_before.sum()==74
print('R007 day for all 266, 4 paths and timing identities, R003 return 3 and before 74 PASS')
base=read('R002/ledger').query("mod=='B' and code=='XOX'").set_index('roll')
b=l.query("rule=='B' and policy=='keep' and mode=='orig'").set_index('roll').loc[base.index]
assert (base.rg==b.sig).all() and (base.end==b.end).all()
assert np.allclose((base.ret-base.cd)*1e4,b.gross,atol=1e-7,rtol=0)
assert abs(m.keep_orig.mean()-8.78)<.005 and abs(m.rescan_orig.mean()+11.92)<.005
ref=read('R017/ledger').query("rule=='Bsolo'").set_index('roll')
w=l.query("rule=='B' and policy=='keep' and mode=='v5'").set_index('roll').loc[ref.index]
assert len(w)==68 and np.allclose(w.net*w.enter,ref.net,atol=1e-7,rtol=0)
print('R002 133 B signals / end / gross, R003 both gaps, R017 68 Bsolo net PASS')
states=read('R002/states').set_index('date').B
for k,group in p.groupby('roll'):
    days=list(group.itertuples())
    prev=states[m.at[k,'known']]
    flags={'B':[],'SL':[]}
    for r in days[:-1]:
        if prev==0 and states[r.date]==1:flags['B'].append(r.day)
        prev=states[r.date]
        if r.S>=r.Kc or r.S<=r.Kp:flags['SL'].append(r.day)
    for x in l[l.roll==k].itertuples():
        sig=next((i for i in flags[x.rule] if x.policy=='keep' or days[i].minvol>0),-1)
        assert sig==x.sig
        if x.mode in ('orig','settle'):continue
        cut=-1 if x.mode=='valid' else int(x.mode[1:])
        trade=next((r for r in days[sig+1:-1] if sig>=0 and min(r.Copen,r.Popen)>0
                    and r.Popen>0 and days[r.day-1].minvol>cut),None)
        cost=(trade.Copen+trade.Popen) if trade else days[0].pay
        assert abs(cost-x.price)<1e-8 and x.end==(trade or days[-1]).date
assert (m.rescan_change!=0).sum()==2 and (m[m.enter==1].rescan_change==0).all()
assert np.allclose(m.signal_effect+m.expiry_effect+m.open_effect,m.rescan_valid-m.keep_orig)
print('2660 signals and 1596 non-substitute orders, decomposition PASS')
eff=read('R019/effects').set_index('hyp')
f=m.groupby('C').mean(numeric_only=True)
assert np.isclose(eff.at['H013','estimate'],100*((f.S1_obs-f.S1_flatIV).iloc[0]-(f.S1_obs-f.S1_flatIV).iloc[1]))
assert np.isclose(eff.at['H014','estimate'],m.rescan_change.mean())
assert (eff.finite==10000).all() and abs(eff.at['H014','drop2'])<1e-8
print('effects, finite replicates, removal PASS')
