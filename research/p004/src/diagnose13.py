from forecast13 import *
# Descriptive follow-up after seeing the linear results, using the existing bins only.
rows=[];out=[]
for tag in ['observed','supplemental']:
    d=pd.read_csv(D/f'{tag}.csv')
    fc=pd.read_csv(D/f'{tag}_forecasts.csv')
    d['bin']=np.searchsorted([.4,.6,.8],d.decline,side='right')
    for month,g in d.groupby(d.signal.str[:7]):
        past=d[d.exit<g.signal.iloc[0]]
        if len(past)<252:continue
        for scope in ['daily','down']:
            a,b=(past,g) if scope=='daily' else (past[past.down],g[g.down])
            for target in (targets[:3] if scope=='daily' else down_targets):
                means=a.groupby('bin')[target].mean()
                pred=b.bin.map(means).fillna(a[target].mean())
                for day,group,forecast in zip(b.signal,b.bin,pred):
                    rows.append([tag,day,scope,target,group,forecast])
    z=pd.DataFrame([r for r in rows if r[0]==tag],columns='tag signal scope target bin forecast'.split())
    test=z.merge(fc,on=['signal','scope','target'],validate='1:1')
    assert len(test)==len(fc)
    for (scope,target),u in test.groupby(['scope','target']):
        e=np.array([((u[col]-u.actual)**2).mean() for col in ['forecast','mean','base']])
        out.append([tag,scope,target,len(u),*e,100*(1-e[0]/e[1]),100*(1-e[0]/e[2])])
pd.DataFrame(out,columns='tag scope target n mse mean_mse base_mse gain_vs_mean gain_vs_base'.split()).to_csv(R/'diagnostic.csv',index=False)
pd.DataFrame(rows,columns='tag signal scope target bin forecast'.split()).to_csv(D/'bin_forecasts.csv',index=False)
