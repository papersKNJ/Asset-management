"""Stress diagnostic only. Each month starts at the last frictionless drift weights."""
from study import *
from fetch import krx
def run():
    df=pd.read_csv(OUT/'panel_price.csv',dtype={'id':str,'T':str,'cutoff':str},low_memory=False)
    m=db.sql("select d,id,name,price,value,volume,diff from 'data/processed/krx.parquet' where d>='20170101'").df()
    extra=pd.DataFrame([r for d in [s for s in days() if s>'20261130'][:5] for r in krx('sto/stk_bydd_trd',d)])
    extra=extra['BAS_DD ISU_CD ISU_NM TDD_CLSPRC ACC_TRDVAL ACC_TRDVOL CMPPREVDD_PRC'.split()]
    extra.columns=m.columns
    extra[extra.columns[3:]]=extra.iloc[:,3:].astype(float)
    m=pd.concat([m,extra],ignore_index=True)
    px,vol,val,diff=[m.pivot(index='d',columns='id',values=k) for k in ['price','volume','value','diff']]
    adv=val.rolling(60).mean().shift()
    ids=px.columns
    led=[];runs=[];orders=[];capital=1e11
    for spec,sub in df.groupby('spec'):
        prev=None
        for month,g in sub.groupby('month'):
            t=g['T'].iloc[0]
            j=px.index.get_loc(t)
            names=g[g.w>0].set_index('id')
            target=names[P].reindex(ids,fill_value=0.)
            if prev is None:prev=target*0.
            use=(target.sum(axis=1)+prev.sum(axis=1))>0
            ix=ids[use]
            price=px.iloc[j:j+6].loc[:,ix].to_numpy(float)
            active=vol.iloc[j:j+6].loc[:,ix].to_numpy(float)>0
            limit=adv.iloc[j:j+6].loc[:,ix].fillna(0).to_numpy(float)
            reset=(price[1:]-diff.iloc[j+1:j+6].loc[:,ix].to_numpy()!=price[:-1]).any(axis=0)
            if not np.isfinite(price).all() or reset.any():
                runs.append(dict(spec=spec,month=month,policy='ALL',status='unresolved',names=' '.join(ix[reset|(~np.isfinite(price)).any(axis=0)])))
            else:
                for pol in P:
                    start=prev.loc[ix,pol].to_numpy()
                    end=target.loc[ix,pol].to_numpy()
                    units=np.floor(start*capital/price[0])
                    cash=capital-units@price[0]
                    desired=np.floor(end*capital/price[0])
                    pending=desired-units
                    initial=pending.copy()
                    order_value=abs(initial)@price[0]
                    fees=0
                    capacity=(.05*limit*active).sum(axis=0)
                    for day in range(6):
                        pos0=units.copy()
                        units,cash,pending,fee=fill_day(units,cash,pending,price[day],limit[day],active[day],.001)
                        fees+=fee
                        delta=units-pos0
                        assert np.all(abs(delta)*price[day]<=.05*limit[day]+.01)
                        if pol in ['P2','P3']:
                            for k in np.flatnonzero((delta!=0)|(pending!=0)):
                                led.append([spec,month,pol,px.index[j+day],ix[k],price[day,k],limit[day,k],active[day,k],delta[k],units[k],pending[k],abs(delta[k])*price[day,k]*.001])
                    runs.append(dict(spec=spec,month=month,policy=pol,status='ok',ordered=order_value,unfilled=abs(pending)@price[0],
                        fill=1-abs(pending)@price[0]/order_value if order_value else np.nan,
                        fees=fees,cash=cash,max_w=(units*price[-1]).max()/(units@price[-1]+cash),
                        misses=(pending!=0).sum(),liquidity_breach=(abs(initial)*price[0]>capacity).sum()))
                    if month=='2026-12':
                        for k,code in enumerate(ix):
                            if initial[k]!=0:
                                orders.append([spec,pol,code,start[k],end[k],price[0,k],initial[k],initial[k]*price[0,k],capacity[k],initial[k]-pending[k],pending[k]])
            if month!='2026-12':
                assert names.ret.notna().all()
                y=target.mul(1+names.ret.reindex(ids,fill_value=0.),axis=0)
                prev=y/y.sum()
    save(pd.DataFrame(led,columns='spec month policy d id price adv tradeable_proxy fill_qty closing_qty pending_qty fee'.split()),'daily_fill_stress')
    save(pd.DataFrame(orders,columns='spec policy id pretrade target T_price request_qty request_krw six_day_capacity fill_qty cancelled_qty'.split()),'latest_orders_stress')
    u=pd.DataFrame(runs)
    save(u,'execution_stress')
    print(u.groupby(['spec','policy']).agg(n=('month','size'),fill=('fill','mean'),total=('ordered','sum'),miss=('unfilled','sum'),breach=('liquidity_breach','mean')).to_string())
    print(u[(u.month=='2026-12')&(u.policy.isin(['P2','P3','ALL']))].to_string())
if __name__=='__main__':run()
