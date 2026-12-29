"""Outcome labels and price-only forecasting live downstream of formation."""
from v2data import *
from robust import forecast
def follow():
    p=read(OUT/'panel.csv')
    a=read(OUT/'accounts_fixed.csv')
    # Only the as-filed version on the official list, on all three legs.
    base=a[a.all_registry&a.any_revision.eq(0)].copy()
    keys=['id','corp_code','fs_div','end']
    base['end']=(pd.to_datetime(base.end)-pd.offsets.QuarterEnd(4)).dt.strftime('%Y-%m-%d')
    base=base[keys+['available_after','profit','rcept_no']].rename(columns=dict(profit='profit4',available_after='label_date',rcept_no='label_receipt'))
    s=p[(p.spec=='pool')&(p.variant=='C')&p.value_group.isin(['D','S'])&p.month.between('2024-06','2026-11')].copy()
    s=s.merge(base,on=keys,how='left',validate='m:1')
    s['mature']=(pd.to_datetime(s.month+'-01')+pd.offsets.MonthEnd(12))<=pd.Timestamp('20261130')
    s['known']=s.mature&s.label_date.le('20261130')&s.label_date.gt(s.cutoff)&s.profit4.notna()
    s['A']=s.profit4.lt(s.profit).where(s.known).astype(float)
    put(s[['month','id','corp_code','end','value_group','basket','H','profit','mature','profit4','label_receipt','label_date','A']],'profit_labels')
    z=s[s.mature].groupby(['month','value_group']).agg(n=('id','size'),known=('known','sum'),events=('A','sum'),rate=('A','mean')).reset_index()
    z['lower']=z.events/z.n
    z['upper']=1-(z.known-z.events)/z.n
    put(z,'profit_bounds')
    print(z.groupby('value_group').agg(n=('n','sum'),known=('known','sum'),events=('events','sum'),rate=('rate','mean'),lower=('lower','mean'),upper=('upper','mean')))
    maturity=p[(p.month<'2026-12')&p.variant.isin(['D','F'])&p.value_group.isin(['D','S'])].groupby(['variant','month','value_group']).size().reset_index(name='formed')
    assert maturity.month.min()=='2026-08'
    put(maturity.assign(mature=0,immature=maturity.formed),'maturity')
    r=read(OUT/'returns.csv').query("spec=='pool' and variant=='C' and basis=='price'")
    r=r.merge(read(PRO/'signal.csv'),on=['month','H'],validate='1:1')
    m=read(PRO/'macro.csv')
    m['delta']=m.credit.diff(3)
    m['slope']=m.short-m.long
    m['cd3']=m.short.diff(3)
    r=r.merge(m[['month','delta','slope','cd3']],left_on='observed',right_on='month',suffixes=['','_m']).sort_values('month').reset_index(drop=True)
    assert len(r)==114 and (r.observed<r.month).all()
    rows=[]
    for i in range(61,len(r)):
        a=r.iloc[:i-1]
        b=a.qd.values
        row=dict(month=r.month[i],train_end=a.month.iloc[-1],n=len(b),actual=r.qd[i],mean=b.mean())
        for model,cols in [('credit',['credit']),('pc',['score']),('ridge',['credit','delta','slope','cd3'])]:
            z=a[cols].to_numpy()
            lam=0
            if model=='ridge':
                lam=min([.1,1,10,100,1000],key=lambda l:np.mean([(forecast(z[:j-1],b[:j-1],z[j],l)-b[j])**2 for j in range(len(b)-18,len(b))]))
                row['penalty']=lam
            row[model]=forecast(z,b,r[cols].iloc[i].to_numpy(),lam)
        rows.append(row)
    q=pd.DataFrame(rows)
    put(q,'price_forecasts')
    mse=q[['mean','credit','pc','ridge']].sub(q.actual,axis=0).pow(2).mean()
    print('price forecast',q.month.min(),len(q),1-mse/mse['mean'])
    put(pd.DataFrame({'rmse':np.sqrt(mse),'R2_vs_mean':1-mse/mse['mean']}).rename_axis('model').reset_index(),'forecast_scores')
if __name__=='__main__':follow()
