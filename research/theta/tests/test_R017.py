"""Read-only second calculation of R017 core outputs from P001."""
from pathlib import Path
import numpy as np,pandas as pd
def read(k):return pd.read_csv(Path('runs')/(k+'.csv'))
def r(k):return read('R017/'+k)
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)
x=r('inputs').set_index('roll')
p=read('R009/paths')
s=read('R002/states').set_index('date')
rr=read('R007/risk')
l=read('R012/ledger').query("plan=='S1' and case=='all5'").set_index('roll').loc[x.index]
check(x.s1,l.gross-l.unit)
check(x.y,(x.s1<=-100).astype(int))
check(x[list('ABC')],s.loc[x.known,list('ABC')])
assert len(x)==133 and x.y.sum()==12 and x.loc[x.A==0,'y'].sum()==0
test=x[x.year>=2021]
J=test.index
assert (x.expiry.values[:-1]<x.index.values[1:]).all()
fits=r('fits')
pred=r('predictions')
for g in fits.itertuples():
    tr=x[x.expiry<g.first]
    assert len(tr)==g.n and tr.expiry.max()==g.through<g.first
    if g.sample!='S1':continue
    z=pred[(pred['sample']=='S1')&(pred.year==g.year)]
    names=['iv','rvhat','premium','absdelta','gamma','vega','theta']+([] if g.model=='base' else list(g.model))
    X=(x[names]-tr[names].mean())/tr[names].std(ddof=0)
    coef=np.array([getattr(g,k) for k in names])
    prob=1/(1+np.exp(-g.bias-X.values@coef))
    resid=prob[:len(tr)]-tr.y.values
    assert abs(resid.mean())<1e-6 and abs(X.values[:len(tr)].T@resid/len(tr)+.05*coef).max()<1e-6
    check(prob[x.index.get_indexer(z.roll)],z[g.model])
for g in r('scores').itertuples():
    z=pred[pred['sample']==g.sample]
    y=z.y
    a=z[g.model]
    n=y.sum()
    check((a.rank()[y==1].sum()-n*(n+1)/2)/(n*(len(y)-n)),g.auc)
    check(np.square(a-y).mean(),g.brier)
print('PASS 133 signals / 144 fit windows / 24 rank and Brier calculations')
q=read('R015/signals')
for g in read('R015/thresholds').itertuples():
    tr=q[(q.expiry<g.first)&(q.day==g.day)]
    check([g.gap,g.loss],[tr.gap.median(),tr.loss.median()])
book=r('ledger')
assert len(book)==68*6 and not book.duplicated(['rule','roll']).any()
for name,plan in [('D','gap'),('S1','S1'),('L','stopLoss')]:
    g=book[book.rule==name].set_index('roll').loc[J]
    z=read('R015/paths').query('rule==@plan').set_index('roll').loc[J]
    check(g[['net','held','unit']],z[['net','held','unit']])
def tick(a):return .01 if a<10 else .05
for roll,g in p[p.roll.isin(J)].groupby('roll'):
    g=g.reset_index(drop=True)
    a=g.iloc[0]
    before=s.at[x.at[roll,'known'],'B']
    change=99
    for day in g.iloc[:-1].itertuples():
        now=s.at[day.date,'B']
        if now>before:
            change=day.day
            break
        before=now
    for v in book[book.roll==roll].itertuples():
        assert v.flip==change
        if not v.enter:
            assert not (v.held or v.buy or v.unit or v.net)
            continue
        if v.rule=='B':assert v.day==min(change,v.theta)
        if v.rule=='Bsolo':assert v.day==change
        h=len(g)-1
        for t in range(v.day+1,h):
            if g.minvol[t-1]>5 and g.openok[t]:
                h=t
                break
        assert h==v.held and v.end==g.date[h]
        fee=tick(a.call)+tick(a.put)
        price=a.pay
        if h<len(g)-1:
            assert v.signal<v.end and v.buy
            price=g.Copen[h]+g.Popen[h]
            fee+=tick(g.Copen[h])+tick(g.Popen[h])
        else: assert not v.buy
        check(v.net,10000*(a.call+a.put-price-fee)/a.Kp)
        check([v.gamma,v.vega],rr.loc[(rr.roll==roll)&(rr.date<v.end),['gamma','vega']].sum())
print('PASS 72 daily thresholds / 408 calendar rows / cash flows, holds and exposure')
for g in r('budgets').itertuples():
    tr=x[x.expiry<g.first]
    assert tr.expiry.max()==g.through<g.first
    sel=tr.enter==1
    if g.rule=='A':sel&=tr.A==0
    if g.rule=='VK':sel&=tr.vk<=g.cut
    if g.rule=='VK75':sel&=tr.vk<=g.cut75
    check(np.linalg.norm(sel*tr.stress*g.scale)/np.sqrt(len(tr)),g.target)
w=r('schedule').set_index('roll')
assert set(w[w['count']>0].index)==set(test[test.enter==1].nsmallest(14,'vk').index)
assert ((w.A>0)&(w['count']>0)).sum()==10
perf=r('performance')
paths=r('paths')
for (pair,mode,key),g in paths.groupby(['pair','mode','rule']):
    assert list(g.roll)==list(J) and g.weight.between(0,1+1e-8).all()
    z=book[book.rule==(key if key in set(book.rule) else 'S1')].set_index('roll').loc[J]
    u=g.weight.values
    check(g.net,u*z.net)
    check(g.charge,u*test.stress)
    check(g.time,u*z.held)
    check(g.gamma,u*z.gamma)
    check(g.vega,u*z.vega)
    for t in perf[(perf.pair==pair)&(perf['mode']==mode)&(perf.rule==key)].itertuples():
        y=u*(z.net-(t.ticks-1)*z.unit)
        value=np.r_[1,np.exp(np.log1p(y/1e4+test.cd).cumsum())]
        check([t.rms,t.cagr,t.mdd,t.tail],[np.linalg.norm(g.charge)/np.sqrt(68),100*(value[-1]**(12/68)-1),100*(value/np.maximum.accumulate(value)-1).min(),y.nsmallest(4).mean()])
for (pair,mode),g in perf.query("ticks==1 and mode!='train'").groupby(['pair','mode']):
    assert len(g)==2
    cols=['rms']+(['mass','time','gamma','vega','days'] if mode=='joint' else [])
    check(g[cols].values[0],g[cols].values[1])
assert len(perf.query("ticks==1 and mode=='joint'"))>=18
assert len(perf.query("pair=='floor25' and n==63"))==4
print('PASS 24 annual budgets / 14 count-matched /',len(perf),'performance rows and joint equalities')


import sys
close=pd.read_parquet(Path(sys.argv[1])/'data/interim/k200_ohlc.parquet',columns=['close']).sort_index().close
v=pd.Series(np.log(close.values[1:]/close.values[:-1]),index=close.index[1:]).rolling(21).std().dropna()
for dt,flag in zip(x.known,x.A):
    avail=v.loc[:dt]
    assert int(avail.iloc[-1]>np.median(avail.values[:-1]))==flag
rv=r('rv21').set_index('roll')
low=set(rv.loc[test.enter==1].nsmallest(14,'rv21').index)
assert low==set(w[w.A>0].index)
z=paths.query("pair=='A_RV21' and mode=='joint'")
check(z[z.rule=='A'].net,z[z.rule=='RV21'].net)
print('PASS 133 past-only A thresholds / RV21 overlap and monthly returns')
