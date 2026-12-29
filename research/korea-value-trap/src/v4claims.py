"""Delayed cash receipt diagnostic. Never credit a sale before the first trade."""
from v4base import *
from v3analysis import hac
from portfolio import P
def claims():
    h=tab('held',WORK/'long').query("spec=='strict'").copy()
    h=h.merge(tab('security')[['month','id','start']],on=['month','id'],how='left',validate='1:1')
    sale=tab('right_sales',converters={'quoted':str})
    e=tab('event_check')
    ledger=[]
    for t in h[h.missing].itertuples():
        r=sale[(sale.id==t.id)&sale.d.gt(t.T)&sale.d.le(t.d)]
        assert len(r)==1 and not r.iloc[0].same_month
        a=r.iloc[0]
        actions=e[(e.id==t.id)&e.month.eq(t.month)].sort_values('d')
        assert a.quoted>t.d and a.ACC_TRDVOL>0 and a.TDD_CLSPRC>0
        assert actions.unresolved.sum()==1 and actions[actions.unresolved].iloc[0].d==a.d
        units=1.
        for event in actions.itertuples():
            if event.unresolved:
                base=units
                if t.id=='000040':
                    # Capital reduction record precedes the allotment even though trading resumes later.
                    cut=tab('rights').query("id=='000040' and code==205").iloc[0]
                    assert cut.record<a.record and cut.ratio==.25 and abs(a.quantity/int(cut.quantity)-a.ratio)<.001
                    base*=cut.ratio
                grant=base*a.ratio
            else:
                units*=event.factor+event.credit/event.price
        last=tab('security').query('id==@t.id and month==@t.month').iloc[0].end
        # The regular shares are marked at month end. The rights are cash only at the subsequent sale.
        core=units*last/t.start-1
        premium=grant*a.TDD_CLSPRC/t.start
        ledger.append([t.month,t.id,t.name,t.T,t.d,a.d,a.record,t.start,units,last,grant,a.quoted,a.TDD_CLSPRC,a.ACC_TRDVOL,core,premium,core+premium])
    q=pd.DataFrame(ledger,columns='month id name T end ex record entry units close grant quoted quote volume core premium settled'.split())
    put(q,'claims')
    h=h.merge(q[['id','month','settled','premium','quoted']],how='left',on=['id','month'],validate='1:1')
    h['settled']=h.tr.fillna(h.settled)
    assert h.settled.notna().all()
    r=h[P].mul(h.settled,axis=0).groupby(h.month).sum()
    underlying=h[P].mul(h.premium.fillna(0),axis=0).groupby(h.month).sum()
    r['spread']=r.P3-r.P2
    r['premium32']=underlying.P3-underlying.P2
    r['final_day']=h.quoted.fillna(h.d).groupby(h.month).max()
    r=r.reset_index()
    put(r,'settled_cohorts')
    print('delayed cash by origin cohort',hac(r.spread))
    # Separate calendar cash ledger for an independent fixed amount per month. Unlisted claims have no NAV here.
    cash=h[P].mul(h.settled-h.premium.fillna(0),axis=0).groupby(h.month).sum()
    for row in h[h.quoted.notna()].itertuples():
        mon=row.quoted[:4]+'-'+row.quoted[4:6]
        cash.loc[mon]+=np.array([getattr(row,k) for k in P])*row.premium
    assert np.allclose(cash.sum(),r[P].sum())
    put(cash.reset_index(),'cash_by_month')
if __name__=='__main__':claims()
