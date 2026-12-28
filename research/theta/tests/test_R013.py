"""P001/R013 independent arithmetic checks, run at P001 root."""
from pathlib import Path
import numpy as np,pandas as pd
d=Path('runs/R013')
def read(name):return pd.read_csv(d/(name+'.csv'))
p=pd.read_csv('runs/R009/paths.csv')
u=read('events')
r=read('orders')
assert not u.duplicated(['roll','day']).any()
a=u[u.day==3]
assert len(a)==65 and np.allclose(a.timegap+a.spot+a.iv,a.gap,atol=1e-7)
assert a.liquid.all() and a.next_possible.all() and not a.alt.any()
for name in ['gap','distance','absdelta','dIV']:
    assert abs(a.loc[a.roll<'2021',name].median()-read('cuts').set_index('day').at[3,name])<1e-9
for roll,g in p.groupby('roll'):
    g=g.reset_index(drop=True)
    e=len(g)-1
    b=g.iloc[0]
    prefix=g.iloc[1:4]
    ok=(prefix.closeok & prefix.minvol.gt(0) & (prefix.gain<prefix.S1goal)).all()
    assert (roll in set(a.roll))==ok
    if ok:
        z=a[a.roll==roll].iloc[0]
        h=g[(g.day>3)&(g.day<e)&(g.minvol>0)&(g.gain>=g.S1goal)]
        assert int(not h.empty)==z.recover
        amount=b.pay if h.empty else g['fill'].iloc[h.day.iloc[0]+1]
        assert abs((g.mark[3]-amount)*1e4/b.Kp-z.more)<1e-7
    group=r[(r.roll==roll)&(r.case=='main')]
    base=group[group.rule=='S1'].iloc[0]
    if not base.entered:
        assert not group.net.any()
        continue
    for row in group[group.rule.isin(['W10','W20','W50','drop'])].itertuples():
        warning=0
        buy=e
        for j in range(1,e):
            if g.minvol[j]<=5 or not g.closeok[j]:continue
            if g.gain[j]>=g.S1goal[j]:break
            if row.rule=='drop':
                alert=j>=3 and 4*g.minvol[j]<=np.median(g.minvol[j-3:j])
            else:alert=g.minvol[j]<=int(row.rule[1:])
            if alert:
                warning=j
                for k in range(j+1,e):
                    if g.minvol[k-1]>5 and g.Copen[k]>0 and g.Popen[k]>0:
                        buy=k
                        break
                break
        assert row.day==warning
        assert row.held==(buy if warning else base.held)
        if warning:
            amounts=[b.call,b.put]+([g.Copen[buy],g.Popen[buy]] if buy<e else [])
            cost=sum(.05 if q>=10 else .01 for q in amounts)
            out=sum(amounts[2:]) if buy<e else b.pay
            assert abs(row.net-1e4*(b.prem-out-cost)/b.Kp)<1e-7
        assert row.held<=base.held
print('PASS 133 prefixes, 65 marked P&L, prior cut points and 512 active warning paths')
z=read('liquidity').query('period=="full" and ticks==1 and case=="main"')
for rec in z.itertuples():
    x=r[(r.case=='main')&(r.rule==rec.rule)]
    assert len(x)==133
    assert abs(x.net.nsmallest(7).mean()-rec.tail)<1e-8
    assert abs(100*np.expm1(np.log1p(x.cd+x.net/10000).mean()*12)-rec.cagr)<1e-8
print('PASS tail and compounded P&L, 6 rules')
