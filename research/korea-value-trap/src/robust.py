from results import *
def forecast(a,b,x,lam=0):
    u=a.mean(0)
    s=a.std(0)
    z=(a-u)/s
    w=np.linalg.solve(z.T@z+lam*np.eye(len(u)),z.T@(b-b.mean()))
    return b.mean()+((x-u)/s)@w
def run():
    r=pd.read_csv(OUT/'price_returns.csv').query("spec=='pool'")
    s=pd.read_csv(OUT/'signal.csv')
    m=pd.read_csv(OUT/'macro.csv')
    m['delta']=m.credit.diff(3)
    m['slope']=m.short-m.long
    m['cd3']=m.short.diff(3)
    r=r.merge(s,on=['month','H']).merge(m[['month','delta','slope','cd3']],left_on='observed',right_on='month',suffixes=['','_macro'])
    r=r.sort_values('month').reset_index(drop=True)
    assert len(r)==114
    r['depth']=(r.DR+r.DW-r.SR-r.SW)/2
    r['interaction']=r.QD-r.QS
    regs=[]
    for target in ['depth','QD','interaction']:
        for key in ['H','score','credit_H']:
            fit=sm.OLS(r[target],sm.add_constant(r[[key]])).fit(cov_type='HAC',cov_kwds={'maxlags':12,'use_correction':True})
            for v in ['const',key]:
                regs.append([target,key,v,fit.params[v],fit.tvalues[v],*fit.conf_int().loc[v].values,fit.rsquared_adj,int(fit.nobs)])
    save(pd.DataFrame(regs,columns='target model term coef t lo hi adjR2 n'.split()),'predictive_regs')
    # Final prior-month price is unknown at T-1. Use QD through t-2 only.
    rows=[]
    for i in range(61,len(r)):
        a=r.iloc[:i-1]
        b=a.QD.values
        row=dict(month=r.month[i],train_end=a.month.iloc[-1],n=len(b),actual=r.QD[i],mean=b.mean())
        for model,cols in [('credit',['credit']),('pc',['score']),('ridge',['credit','delta','slope','cd3'])]:
            z=a[cols].to_numpy()
            lam=0
            if model=='ridge':
                penalties=[.1,1,10,100,1000]
                lam=min(penalties,key=lambda l:np.mean([(forecast(z[:j-1],b[:j-1],z[j],l)-b[j])**2 for j in range(len(b)-18,len(b))]))
                row['penalty']=lam
            row[model]=forecast(z,b,r[cols].iloc[i].to_numpy(),lam)
        rows.append(row)
    q=pd.DataFrame(rows)
    save(q,'qd_forecasts')
    mse=q[['mean','credit','pc','ridge']].sub(q.actual,axis=0).pow(2).mean()
    print('OOS',q.month.min(),len(q),np.sqrt(mse),1-mse/mse['mean'])
    save(pd.DataFrame({'rmse':np.sqrt(mse),'R2_vs_mean':1-mse/mse['mean']}).rename_axis('model').reset_index(),'qd_oos')
    # Circular shift: descriptive placebo, gross, holding state duration fixed.
    y=[]
    for k in range(len(r)):
        h=np.roll(r.H,k)
        y.append((k,12*np.mean(-.125*(1-h)*r.QD)))
    save(pd.DataFrame(y,columns=['shift','gross12']),'placebo')
    print('shift',np.mean(np.array(y)[1:,1]>=y[0][1]))
    c=pd.read_csv(OUT/'coverage.csv').query("spec=='pool'")[['month','eligible','zero_entry']]
    r=r.drop(columns='eligible').merge(c,on='month')
    r['p32']=r.P3_10-r.P2_10
    r['net_delta']=r.p32-(r.P3-r.P2)
    r['switch']=r.H.diff().abs().fillna(0)
    print('cost switch',r.groupby('switch').net_delta.sum()*12/len(r))
    r['credit_variant']=-.125*(1-r.credit_H)*r.QD
    rows=[]
    for name,sel in [('at_least_200',r.eligible>=200),('prior_2026',r.month<'2026-01'),('entry_volume',r.zero_entry==0),('same_months',r.month>='2026-08'),('credit_only',r.month!='')]:
        u=r[sel]
        rows.append([name,len(u),u.credit_variant.mean()*12 if name=='credit_only' else (u.P3-u.P2).mean()*12,u.p32.mean()*12 if name!='credit_only' else None])
    print(rows)
    save(pd.DataFrame(rows,columns=['sample','n','gross12','net10_12']),'checks')
    save(r[['month','H','credit_H','switch','QD','QS','P3','P2','p32','net_delta','credit_variant']],'p32_bridge')
    print('cumulative short',pd.read_csv(OUT/'performance.csv').query("bp==10 and spec=='sector'")[['policy','cum']])
    print(pd.read_csv(OUT/'predictive_regs.csv').query("term=='H'"))
if __name__=='__main__':run()
