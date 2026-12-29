from v2data import *
def audit():
    p=read(OUT/'panel.csv')
    a=read(OUT/'accounts_fixed.csv')
    s=read(OUT/'shares.csv')
    # Later disclosure is exclusively a label, never an input to portfolio construction.
    s=s.dropna(subset=['common','total']).drop_duplicates(['corp_code','end'],keep=False)
    s['end_next']=s.pop('end')
    s=s.rename(columns={'rcept_no':'future_report'})
    bridge=p[p.variant.eq('C')&p.spec.eq('pool')&p.bridge].drop_duplicates(['corp_code','end']).copy()
    bridge['end_next']=(pd.to_datetime(bridge.end)+pd.offsets.QuarterEnd()).dt.strftime('%Y-%m-%d')
    bridge=bridge.merge(a[['id','corp_code','rcept_no','common_n_shares']],on=['id','corp_code','rcept_no'],validate='1:1')
    bridge=bridge.merge(s,on=['corp_code','end_next'],how='left',validate='1:1')
    bridge['confirmed_class']=bridge.common.eq(bridge.total)&bridge.total.gt(0)
    bridge['same_n']=bridge.confirmed_class&bridge.common.eq(bridge.common_n_shares)
    bridge['class_difference']=bridge.total.notna()&~bridge.confirmed_class
    put(bridge[['month','cutoff','id','name','end','rcept_no','common_n_shares','end_next','future_report','common','total','confirmed_class','same_n','class_difference']],'later_check')
    t=bridge.groupby('end').agg(n=('id','size'),observed=('total','count'),single_class=('confirmed_class','sum'),same_count=('same_n','sum'),different_class=('class_difference','sum')).reset_index()
    print(t.tail(5))
    put(t,'later_summary')
    old=read(PRO/'panel_price.csv').query("spec=='pool'").copy()
    pool=p.query("variant=='C' and spec=='pool'").copy()
    key=['month','id']
    y=pool.merge(old[key+['eligible_w','w']],on=key,how='left',suffixes=('','_old'),validate='1:1')
    y['new']=y.eligible_w_old.isna()
    y['new_cap']=y.eligible_w*y.new
    y['new_P3']=y.P3*y.new
    y['bridge_P3']=y.P3*y.bridge
    conc=y.groupby('month').agg(new_cap=('new_cap','sum'),new_P3=('new_P3','sum'),bridge_P3=('bridge_P3','sum'),max_new=('eligible_w','max'),max_P3=('P3','max')).join(old.groupby('month').eligible_w.max().rename('max_old'))
    put(conc.reset_index(),'bias')
    d=p[p.variant.eq('D')].copy()
    assert d.versions_ok.all() and not d.stale.any() and (d.vintage.astype(int)<d.cutoff.astype(int)).all()
    assert not d.duplicated(key).any()
    for col in ['date','date_prev','date_annual']:
        assert (d[col].astype(int)<d.cutoff.astype(int)).all()
    z=d[d.w>0].groupby(['month','sector','basket']).agg(count=('id','size'),weight=('w','sum'),bridge=('bridge','sum'),revision=('any_revision','sum')).reset_index()
    assert z.groupby(['month','sector']).weight.std().max()<1e-10
    put(z,'basket_check')
    d=d[(d.month<'2026-12')&(d.w>0)].copy()
    d['mature']=(pd.to_datetime(d.month+'-01')+pd.offsets.MonthEnd(12))<=pd.Timestamp('20261130')
    assert not d.mature.any()
    outcomes=d.groupby(['month','basket']).agg(formed=('id','size'),mature=('mature','sum')).reset_index()
    outcomes['immature']=outcomes.formed-outcomes.mature
    for col in ['A0B0','A0B1','A1B0','A1B1','F','trap','lower','upper']:outcomes[col]=np.nan
    put(outcomes,'outcomes_D')
if __name__=='__main__':audit()
