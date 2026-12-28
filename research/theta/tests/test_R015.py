"""From P001 root. Independent checks on R015 output, not external validation."""
import pandas as pd,numpy as np
from scipy.stats import rankdata
from pathlib import Path
root=Path('runs/R015')
def read(key):return pd.read_csv(root/(key+'.csv'))
q=read('signals')
e=pd.read_csv('runs/R013/events.csv')
e=e[e.day==3].set_index('roll').sort_index()
u=q[q.day==3].set_index('roll').sort_index()
assert len(e)==65 and e.index.equals(u.index)
assert np.allclose(e.gap,u.gap) and np.array_equal(e.bad,u.y100)
assert np.allclose(q.target+q.loss,q.gap,atol=1e-7)
z=read('landmarks')
for row in z.itertuples():
    g=q[q.day==row.day].dropna(subset=[row.score])
    if row.period=='post':g=g[g.year>=2021]
    y=g[row.outcome].values.astype(bool)
    n=y.sum()
    if 0<n<len(y):
        expected=(rankdata(g[row.score])[y].sum()-n*(n+1)/2)/(n*(len(g)-n))
        assert abs(row.auc-expected)<1e-9
        ap=np.mean([g.loc[g[row.score]>=v,row.outcome].mean() for v in g.loc[y,row.score].unique()]) if g[row.score].is_unique and row.day==3 else row.ap
        assert abs(row.ap-ap)<1e-8
print('PASS R013 65 outcomes and',len(z),'ranking rows (AUC if defined, day 3 distinct AP)')
p=pd.read_csv('runs/R009/paths.csv')
ledger=pd.read_csv('runs/R012/ledger.csv')
base=ledger[(ledger['case']=='main')&(ledger.plan=='S1')].set_index('roll')
cuts=read('thresholds')
fits=read('fits')
assert (fits.through<fits['first']).all() and (cuts.through<cuts['first']).all()
for row in cuts.itertuples():
    g=q[(q.expiry<row.first)&(q.day==row.day)]
    for field in ['loss','lossP','gap','gapIV','gapRisk','gapP']:
        assert abs(g[field].median()-getattr(row,field))<1e-8
ph=read('predictions')
for name in ['gap','loss','all','history']:
    err=(ph['m_'+name]-ph.y100)**2
    assert abs(err.groupby(ph.roll).mean().mean()-read('models').set_index('model').loc[name,'brier'])<1e-9
print('PASS rolling cuts',len(cuts),'and time limits, prediction errors')
paths=read('paths')
assert len(paths)==68*25 and not paths.duplicated(['roll','rule']).any()
for roll,g in p[p.roll>='2021'].groupby('roll'):
    g=g.reset_index(drop=True)
    for rec in paths[(paths.roll==roll)&paths.rule.isin(['gap','loss','gapP','twice','growing'])].itertuples():
        if not base.at[roll,'entered']:
            assert rec.held==rec.net==0
            continue
        cut=cuts[cuts.year==rec.year].set_index('day')
        e=len(g)-1
        b=g.iloc[0]
        held=e
        prev=-np.inf
        big=False
        for j in range(1,e):
            day=g.iloc[j]
            if day.minvol<=5 or not day.closeok:
                prev=-np.inf;big=False
                continue
            target=day.S1goal
            loss=(day.Cclose+day.Pclose-b.prem)*1e4/b.Kp
            gap=loss+target*1e4/b.Kp
            ok=gap<=1.e-9
            if j<=12:
                high=gap>=cut.at[j,'gap']-1e-10
                ok=ok or {'gap':high,'loss':loss>=cut.at[j,'loss']-1e-10,'gapP':gap*b.Kp/1e4/b.prem>=cut.at[j,'gapP']-1e-10,
                    'twice':big and high,'growing':high and np.isfinite(prev) and gap>prev}[rec.rule]
                prev=gap;big=high
            if ok:
                for k in range(j+1,e):
                    if g.minvol[k-1]>5 and g.Copen[k]>0 and g.Popen[k]>0:
                        held=k;break
                break
        assert rec.held==held,(rec.rule,roll,held,rec.held)
        fees=[b.call,b.put]+([g.Copen[held],g.Popen[held]] if held<e else [])
        pay=b.pay if held==e else sum(fees[2:])
        assert abs((b.prem-pay-sum(.01 if a<10 else .05 for a in fees))*1e4/b.Kp-rec.net)<1e-7
print('PASS 340 rule/month paths, ordering and net payoffs')
for row in read('performance').itertuples():
    g=paths[paths.rule==row.rule].sort_values('roll')
    v=g.net-(row.ticks-1)*g.unit
    assert abs(v.nsmallest(4).mean()-row.tail)<1e-8
    assert abs(100*np.expm1(np.log1p(g.cd+v/1e4).mean()*12)-row.cagr)<1e-8
for row in read('duration').itertuples():
    assert -1e-8<=row.saved<=row.potential+1e-8
print('PASS 50 strategy summaries and all recovery bounds')
strict=read('strict_paths')
st=strict[strict.alert>0].merge(q,left_on=['roll','alert'],right_on=['roll','day'],validate='m:1')
assert len(st)==(strict.alert>0).sum() and (st.loss>0).all()
assert np.allclose(st.net,st.netExit)
for row in read('strict').itertuples():
    g=strict[strict.rule==row.rule]
    assert len(g)==68 and abs(g.net.nsmallest(4).mean()-row.tail)<1e-7
print('PASS strict variants, 9 rules and',len(st),'loss-only orders')
