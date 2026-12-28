"""Independent arithmetic and chronology checks on R014 outputs, from P001."""
from pathlib import Path
import pandas as pd,numpy as np,sys
d=Path('runs/R014')
def load(name):return pd.read_csv(d/(name+'.csv'))
p=pd.read_csv('runs/R009/paths.csv')
ent=pd.read_csv('runs/R012/entry.csv').set_index('roll')
cut=pd.read_csv('runs/R013/cuts.csv').set_index('day').gap
q=load('signals')
paths=load('paths')
check=['S1','drop','skip7','only7','joint','gap','all7','jointSkip7']
rows=0
for roll,g in p.groupby('roll'):
    g=g.reset_index(drop=True)
    e=len(g)-1
    for row in paths[(paths.roll==roll)&paths.rule.isin(check)].itertuples():
        rows+=1
        if ent.at[roll,'before']<=5:
            assert row.held==0 and abs(row.net)<1e-8
            continue
        held=e
        prior=False
        for j in range(1,e):
            b=g.iloc[j]
            if b.minvol<=5 or not b.closeok:continue
            warn=j>=3 and b.minvol<=np.median(g.minvol.iloc[j-3:j])/4
            big=(b.S1goal-b.gain)*10000/b.Kp>=cut.get(j,np.inf)
            select={'S1':False,'drop':warn,'skip7':warn and j!=7,'only7':warn and j==7 and not prior,
                'all7':j==7,'gap':big,'joint':warn and big,'jointSkip7':warn and big and j!=7}
            if b.gain>=b.S1goal or select[row.rule]:
                for k in range(j+1,e):
                    if g.minvol[k-1]>5 and g.Copen[k]>0 and g.Popen[k]>0:
                        held=k
                        break
                break
            prior=prior or warn
        assert held==row.held
        debits=[g.Copen[held],g.Popen[held]] if held<e else []
        amounts=[g.call[0],g.put[0]]+debits
        fee=sum(.01 if x<10 else .05 for x in amounts)
        pay=sum(debits) if debits else g.pay[0]
        assert abs(row.net-10000*(sum(amounts[:2])-pay-fee)/g.Kp[0])<1e-7
print('PASS chronology / net bp',rows)
m=load('links')
assert (q.loc[m.i,'day'].values==q.loc[m.j,'day'].values).all()
assert (q.loc[m.i,'fill'].values==q.loc[m.j,'fill'].values).all()
assert not q.loc[m.j,'drop'].any() and q.loc[m.j,'eligible'].all()
z=m[m.tag=='match']
assert z.i.nunique()==39 and np.allclose(z.groupby('i').weight.sum(),1)
assert abs(np.sum((q.loc[z.i,'effect'].values-q.loc[z.j,'effect'].values)*z.weight)/39-24.40)<.01
print('PASS exact day, comparable eligibility, controls',len(m))
# Full paths for independent check of all 316,251 day-seven combinations.
from itertools import combinations
a=q[q.day==7]
base=paths[paths.rule=='S1'].set_index('roll').net
four=paths[paths.rule=='only7'].net.nsmallest(7).mean()
sel=np.array(list(combinations(range(len(a)),4)))
count=0
for j in range(0,len(sel),5000):
    h=sel[j:j+5000]
    pnl=np.tile(base.values,(len(h),1))
    pnl[np.arange(len(h))[:,None],base.index.get_indexer(a.roll)[h]]+=a.effect.values[h]
    count+=(np.sort(pnl)[:,:7].mean(axis=1)>=four-1e-7).sum()
assert abs(count/len(sel)-load('exact7').at[0,'atleast'])<1e-10
print('PASS full portfolios',len(sel),count)
root=Path(sys.argv[1])/'data/interim'
opt=pd.read_parquet(root/'k200_options.parquet',columns=['date','expiry','cp','kind','volume','strike']).query("kind=='monthly'")
ix=opt.groupby(['date','expiry']).volume.sum()
s=pd.read_parquet(root/'k200_ohlc.parquet').close
for r in q[q['first']&q.ahead].itertuples():
    date=pd.Timestamp(r.date)
    v=ix.xs(pd.Timestamp(r.expiry),level='expiry').loc[:date].tail(4)
    assert abs(100*(v.iloc[-1]/np.median(v.iloc[:-1])-1)-r.total_now)<1e-8
    prices=s.loc[date:].iloc[:6]
    assert abs(100*np.linalg.norm(np.log(prices/prices.shift()).dropna())*np.sqrt(252/5)-r.RV5)<1e-7
print('PASS 39 risk and expiry volume totals')
rem=load('removed')
old=pd.read_csv('runs/R013/impact.csv')
for e in rem[rem.rule=='drop'].itertuples():
    prev=old[(old.period==e.period)&(old.rule=='drop')&(old['drop']==e.removed)].iloc[0]
    assert np.allclose([e.mdd,e.tail,e.cagr],[prev.mdd,prev['tail'],prev.cagr])
print('PASS R013 removals and chronology')
