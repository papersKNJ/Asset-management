from results import estimate
from portfolio import P
from v2data import *
def run():
    r=read(OUT/'returns.csv')
    price=r.query("basis=='price' and spec=='pool'").copy()
    z=[]
    for v,g in price.groupby('variant'):
        assert len(g)==114 and g.P3.notna().all()
        for name,x in [('all',g),('pre2026',g[g.month<'2026']),('2026',g[g.month>'2026']),('post2022',g[g.month>'2022-12'])]:
            for bp in [0,10,30]:
                u='' if not bp else '_'+str(bp)
                y=x['P3'+u]-x['P2'+u]
                for lag in ([3,6,12,24] if len(x)>=48 else [None]):
                    stats=estimate(y,lag) if lag else dict(n=len(y),annual=np.nan)
                    z.append(dict(variant=v,sample=name,bp=bp,mean=y.mean(),**stats))
    put(pd.DataFrame(z),'price_hac')
    g=price.pivot(index='month',columns='variant',values=['P3_10','P2_10'])
    g=g.P3_10-g.P2_10
    g['B_minus_A']=g.B-g.A
    g['C_minus_B']=g.C-g.B
    g['C_minus_A']=g.C-g.A
    put(g.reset_index(),'price_changes')
    # Matched gross only. Closing costs after gaps have no valid prior state.
    cash=r.query("basis=='event_checked' and spec=='pool'")
    check=cash.pivot(index='month',columns='variant',values='P3').dropna().index
    rows=[]
    for sample in ['common','own']:
        for v,q in cash.groupby('variant'):
            x=q[q.month.isin(check)] if sample=='common' else q.dropna(subset=['P3'])
            y=price[(price.variant==v)&price.month.isin(x.month)]
            rows.append([sample,v,len(x),x.H.sum(),(x.P3-x.P2).mean(),(y.P3-y.P2).mean(),(x.P3-x.P0).mean()])
    put(pd.DataFrame(rows,columns='sample variant n H1 event32 price32 event30'.split()),'event_matched')
    sector=r.query("spec=='sector' and basis=='event_checked'").copy()
    sector['M']=sector.P0
    assert sector.H.eq(0).all()
    put(sector,'sector_returns')
    t=[];decomp=[]
    for v,g in sector.groupby('variant'):
        assert len(g)==4 and g.P2.notna().all()
        for bp in [0,10,30]:
            u='' if not bp else '_'+str(bp)
            for pol in P:
                ret=g[pol+u]
                t.append([v,'target',bp,pol,ret.mean(),(1+ret).prod()-1,g[pol+'_turn'].sum(),np.nan,np.nan])
    for v in ['D','F']:
        a=read(OUT/f'execution_{v}.csv')
        g=sector[sector.variant==v].set_index('month')
        for (bp,pol),x in a.groupby(['bp','policy']):
            t.append([v,'fills',bp,pol,x.ret.mean(),(1+x.ret).prod()-1,(x.traded/x.start).sum(),x.fees.sum(),x.cash.iloc[-1]/x.nav.iloc[-1]])
        for bp in [0,10,30]:
            obs=a[a.bp==bp].pivot(index='month',columns='policy',values='ret')
            u='' if not bp else '_'+str(bp)
            for m in g.index:
                gross=g.loc[m,'P3']-g.loc[m,'P2']
                net=g.loc[m,'P3'+u]-g.loc[m,'P2'+u]
                realized=obs.loc[m,'P3']-obs.loc[m,'P2']
                decomp.append([v,bp,m,gross,net-gross,realized-net,realized])
    put(pd.DataFrame(decomp,columns='variant bp month signal_off target_cost execution_gap simulated'.split()),'decomposition')
    t=pd.DataFrame(t,columns='variant book bp policy monthly_mean cumulative turnover fees final_cash_weight'.split())
    put(t,'sector_summary')
    u=t.pivot(index=['variant','book','bp'],columns='policy',values='cumulative')
    u['delta']=u.P3-u.P2
    print(u[['P2','P3','delta']].round(6))
    # Whole eligible market proxy. Unknown returns stay unknown.
    a=read(OUT/'panel.csv').query("variant in ['D','F'] and month<'2026-12'")
    b=read(OUT/'security_month.csv')
    c=a.merge(b,on=['month','id'],how='left',validate='m:1')
    benches=[]
    for (v,m),x in c.groupby(['variant','month']):
        miss=x.reconciled.isna()
        benches.append([v,m,len(x),miss.sum(),x[miss].eligible_w.sum(),x.eligible_w@x.reconciled])
    put(pd.DataFrame(benches,columns='variant month n unknown missing_weight cap_return'.split()),'benchmark')
    # Descriptive bridge, with 2026 recomputed in isolation and the remaining months frozen.
    print(g[['P2','P3','qd']])
    print(rows)
if __name__=='__main__':run()
