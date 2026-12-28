"""Descriptive attribution after viewing R017. No additional p-values."""
from sort17 import *
def run():
    l=pd.read_csv(D/'legs.csv')
    z=l[(l.scenario=='base')&(l.trait=='mom')].copy()
    z['raw']=z.pnl
    z['hedged']=z.pnl-z.beta*z.market_excess
    rows=[]
    for (signal,entry,obs),v in z.groupby(['signal','entry','observed']):
        for target in targets:
            a=v.pivot(index='leg',columns='side',values=target)
            q5=a.loc[5,'high']-a.loc[5,'low']
            q1=a.loc[1,'high']-a.loc[1,'low']
            low=a.loc[5,'low']-a.loc[1,'low']
            high=a.loc[5,'high']-a.loc[1,'high']
            rows.append(dict(signal=signal,entry=entry,observed=obs,target=target,q5=q5,q1=q1,low=low,high=high,gap=high-low))
    f=pd.DataFrame(rows)
    np.testing.assert_allclose(f.gap,f.q5-f.q1,rtol=0,atol=1e-8)
    f.to_csv(R/'momentum_months.csv',index=False)
    rows=[]
    for target,g in f.groupby('target'):
        v=g[g.observed]
        for name,h in [('observed',v),('through2024',v[v.entry<'2025']),('2025',v[v.entry>='2025']),
                       ('supplemental',g),('before_observed',g[~g.observed])]:
            rows.append(dict(target=target,part=name,n=len(h),win=(h.gap>0).mean(),median=h.gap.median(),
                    **h[['q5','q1','low','high','gap']].mean().to_dict()))
    pd.DataFrame(rows).to_csv(R/'momentum.csv',index=False)
if __name__=='__main__':run()
