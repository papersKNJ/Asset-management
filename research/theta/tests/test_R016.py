"""R016 arithmetic and time checks, from P001."""
import pandas as pd,numpy as np,sys
from pathlib import Path
from scipy.stats import rankdata
root=Path('runs/R016')
def read(n):return pd.read_csv(root/(n+'.csv'))
d=read('entry')
s=pd.read_parquet(Path(sys.argv[1])/'data/interim/k200_ohlc.parquet').sort_index()
assert d.roll.nunique()==len(d)==133 and d.y.sum()==12
# Rebuild each forecast using only a truncated price history.
for row in d.itertuples():
    past=s.close.loc[:row.known]
    assert row.known<row.roll and past.index[-23]==pd.Timestamp(row.origin)
    v=np.log(past/past.shift()).pow(2)*252
    a=np.log(pd.concat([v.rolling(n).mean().clip(lower=1e-8) for n in [1,5,22]],axis=1)).dropna().values
    x=np.c_[np.ones(len(a)),a]
    h=x[:-22][-1260:];y=a[22:,-1][-1260:]
    assert len(y)==row.train
    beta=np.linalg.solve(h.T@h,h.T@y)
    calc=100*np.sqrt(np.exp(x[-1]@beta+y-h@beta).mean())
    assert abs(calc-row.rvhat)<1.e-6
print('PASS 133 prior-only forecast reconstructions')
p=pd.read_csv('runs/R009/paths.csv')
for row in d.itertuples():
    g=p[p.roll==row.roll].reset_index(drop=True)
    b=g.iloc[0]
    end=len(g)-1
    for j in range(1,end):
        if g.minvol[j]>5 and g.closeok[j] and g.gain[j]>=g.S1goal[j]:
            for k in range(j+1,end):
                if g.minvol[k-1]>5 and min(g.Copen[k],g.Popen[k])>0:
                    end=k;break
            break
    prices=[b.call,b.put]+([g.Copen[end],g.Popen[end]] if end<len(g)-1 else [])
    endpx=sum(prices[2:]) if len(prices)>2 else b.pay
    fees=sum(.01 if v<10 else .05 for v in prices)
    assert abs((b.prem-endpx-fees)*1e4/b.Kp-row.s1)<1e-7
y=d.y.astype(bool)
for k in read('ranking').query("period=='full' and result=='s1' and threshold==100").itertuples():
    n=y.sum()
    auc=(rankdata(d[k.score])[y].sum()-n*(n+1)/2)/n/(len(d)-n)
    assert abs(k.auc-auc)<1e-9
print('PASS 133 S1 ledger rows and 13 rank sums')
u=pd.read_csv('runs/R015/predictions.csv')
h=read('pred_panel')
assert np.array_equal(u[['roll','day']],h[['roll','day']])
for key in ['gap','loss']:assert np.allclose(u['m_'+key],h['p_'+key],atol=1e-7)
assert (read('fits').train_through<read('fits')['first']).all()
print('PASS 204 prior R015 forecasts, gap and loss models; training time bounds')
bud=read('budgets')
alloc=read('allocations')
for b in bud.itertuples():
    tr=d[d.expiry<b.first]
    assert tr.expiry.max()==b.through and len(tr)==b.train
    assert abs(np.mean((tr.stress*tr.enter)**2)**.5/2-b.fitted)<1e-6
    if b.rule not in ['filter','size','D']:continue
    for frame in [tr,d[d.year==b.year]]:
        w=frame.enter*b.scale
        if b.rule=='filter':w=w*(frame.vk<=tr[tr.enter==1].vk.quantile(.75))
        if b.rule=='size':w=w*20/frame.vk
        w=w.clip(upper=1)
        if frame is tr:assert abs(np.mean((w*frame.stress)**2)**.5-b.fitted)<1e-6
        else:assert np.allclose(alloc[(alloc.rule==b.rule)&(alloc.year==b.year)].weight,w)
pp=read('paths')
for row in read('performance').query("ticks==1 and mode!='pre26'").itertuples():
    g=pp[(pp.rule==row.rule)&(pp['mode']==row.mode)].merge(d[['roll','cd']],on='roll')
    assert len(g)==68 and g.weight.between(0,1).all()
    assert abs(g.net.nsmallest(4).mean()-row.tail)<1e-7
    assert abs(100*np.expm1(np.log1p(g.cd+g.net/10000).mean()*12)-row.cagr)<1e-7
    assert abs(np.sqrt(np.mean(g.stress**2))-row.risk)<1e-7
rec=read('recovery')
assert np.allclose(rec.potential,rec.amount+rec.allocation_loss+rec.exit_loss)
assert np.allclose(rec.late_net,rec.amount+rec.extra_loss)
assert np.allclose(read('performance').query("mode=='equal'").risk,251.5017755)
print('PASS 54 budgets, main weights, 18 risk, performance and recovery rows')
