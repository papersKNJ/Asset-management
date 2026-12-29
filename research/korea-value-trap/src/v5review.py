from v5base import *
from v3analysis import hac
from v5execution import execute
def review():
    v=tab('execution')
    r=tab('returns',LONG).query("spec=='strict'").set_index('month')
    summary=[];perf=[];attr=[]
    for (s,b),g in v.groupby(['spec','bp']):
        x=g.pivot(index='month',columns='policy',values='ret').reindex(r.index)
        for k,j in [('P3','P2'),('P2','P0'),('P3','P0')]:
            y=x[k]-x[j]
            for sub,z in [('all',y),('since2023',y.where(y.index>='2023-01')),('H0',y.where(r.H==0)),('H1',y.where(r.H==1))]:
                te=z.std()*np.sqrt(12)
                summary.append([s,b,k,j,sub,*hac(z),te,z.mean()*12/te if te else np.nan,z.idxmin(),z.min(),z.idxmax(),z.max()])
        u=g.assign(cost=g.fees/g.start).pivot(index='month',columns='policy',values='cost')
        t=pd.DataFrame(dict(gross_target=r.P3-r.P2,net_execution=x.P3-x.P2,cost_effect=u.P2-u.P3))
        t['implementation']=t.net_execution-t.gross_target-t.cost_effect
        t['residual']=t.net_execution-t.gross_target-t.implementation-t.cost_effect
        attr.append(t.assign(spec=s,bp=b).reset_index())
        for (a,k),w in g.groupby(['anchor','policy']):
            w=w.sort_values('month')
            ret=w.ret
            nav=np.r_[1.,(1+ret).cumprod()]
            dd=nav/np.maximum.accumulate(nav)-1
            trough=int(np.argmin(dd))
            peak=int(np.argmax(nav[:trough+1]))
            back=np.where(nav[trough:]>=nav[peak])[0]
            perf.append([s,b,k,a,w.month.iloc[-1],len(w),nav[-1]**(12/len(w))-1,ret.std()*np.sqrt(12),dd.min(),trough-peak+back[0] if len(back) else np.nan,len(w)-peak if not len(back) else 0,(1+ret).rolling(12).apply(np.prod).min()-1,12*(w.volume/w.start).mean(),12*(w.fees/w.start).mean(),w.volume.sum()/(w.volume+w.cancelled).sum(),w.concentration.max(),(w.cash/w.nav).mean()])
    put(pd.concat(attr),'attribution')
    put(pd.DataFrame(perf,columns='spec bp policy anchor end n cagr volatility mdd peak_to_recovery unrecovered_months worst12 turnover12 fees12 fill max_weight avg_cash'.split()),'segments')
    put(pd.DataFrame(summary,columns='spec bp policy ref sample n scaled12 lo hi te ir worst loss best gain'.split()),'comparison')
    o=v.assign(cash_w=v.cash/v.nav,fee=v.fees/v.start,turn=v.volume/v.start)
    g=o.groupby(['spec','bp','policy'])
    s=g.agg(n=('ret','count'),blocks=('reset','sum'),cash=('cash_w','mean'),max_weight=('concentration','max'),mean_turn=('turn','mean'),mean_fee=('fee','mean'),fees=('fees','sum'),volume=('volume','sum'),cancel=('cancelled','sum'),tax=('tax','sum'),sold=('sold','sum'))
    s['fill']=s.volume/(s.volume+s.cancel)
    put(s.reset_index(),'capacity')
def latest():
    p=tab('panel',PRE).query("spec=='strict' and month in ['2026-11','2026-12']")
    last=tab('cutoff')
    m=market()
    today=m[m.d=='20261130'].set_index('id')
    ref=m[m.d=='20261127'].set_index('id')
    adv=m[m.d<'20261130'].pivot(index='d',columns='id',values='value').tail(60).mean(skipna=False)
    orders=[]
    for pol,u in last.groupby('policy'):
        a=p[p.month=='2026-12'].set_index('id')
        old=p[p.month=='2026-11'].set_index('id')
        assert a.cutoff.eq('20261127').all() and a['T'].eq('20261130').all()
        ids=sorted(set(u.id)|set(a[a[pol]>0].index)|set(old[old[pol]>0].index))
        v=pd.DataFrame(index=ids)
        v['name']=ref.name
        v['basket']=a.basket
        v['prior_target']=old[pol].reindex(ids,fill_value=0)
        v['target']=a[pol].reindex(ids,fill_value=0)
        v['delta']=v.target-v.prior_target
        v['qty']=u.set_index('id').qty.reindex(ids,fill_value=0)
        v['reference']=ref.price
        v['adv']=adv.reindex(ids).fillna(0)
        v['nav']=u.nav.iloc[0]
        assert u.pending.eq(0).all() and abs(v.qty@v.reference+u.cash.iloc[0]+u.receivable.iloc[0]-u.nav.iloc[0])<.01
        v['actual_before']=v.qty*v.reference/v.nav
        v['target_qty']=np.floor(v.target*v.nav/v.reference)
        v['gap']=v.target_qty-v.qty
        v['limit_qty']=np.floor(.05*v.adv/v.reference)
        v['planned']=np.sign(v.gap)*np.minimum(v.gap.abs(),v.limit_qty)
        v['close']=today.price
        v['live']=today.volume.reindex(ids).gt(0)
        w=tab('execution').query("spec=='strict' and bp==10 and month=='2026-11' and policy==@pol").iloc[0]
        start=tab('positions10').query("spec=='strict' and month=='2026-11' and policy==@pol").set_index('id')
        assert np.allclose(start.qty.reindex(ids,fill_value=0),v.qty)
        q,cash,left,fee,_=execute(v.qty.to_numpy(),w.cash,v.planned.to_numpy(),v.close.to_numpy(),v.adv.to_numpy(),v.live.to_numpy(),.001*10000,0)
        v['done']=q-v.qty
        v['signed_krw']=v.done*v.close
        v['fee']=v.signed_krw.abs()*.001
        v['remaining']=v.gap-v.done
        v['actual_after']=q*v.close/(w.nav-fee)
        assert abs(v.actual_after.sum()+(cash+w.receivable)/(w.nav-fee)-1)<1e-9
        orders.append(v.rename_axis('id').reset_index().assign(policy=pol,month='2026-12',cutoff='20261127',T='20261130',H=int(a.H.iloc[0])))
    z=pd.concat(orders)
    put(z,'model_orders')
    put(z[z.policy=='P3'].sort_values('signed_krw'),'P3_orders')
    put(tab('orders10').query("month=='2026-11' and spec=='strict'"),'last_completed')
def outlier():
    # Contribution from price changes, net of actual trading costs. No intervening distributions.
    pos=tab('positions10').query("spec=='spin_share' and month in ['2026-03','2026-04']")
    trades=tab('orders10').query("spec=='spin_share' and month=='2026-04'")
    data=tab('execution').query("spec=='spin_share' and bp==10")
    a=data.pivot(index='month',columns='policy',values='ret')
    y=a.P3-a.P2
    rows=[]
    for co in ['017900','007610']:
        for k in ['P2','P3']:
            x=pos[(pos.id==co)&(pos.policy==k)].sort_values('month')
            t=trades[(trades.id==co)&(trades.policy==k)]
            first,end=x.iloc[0],x.iloc[-1]
            assert np.isclose(first.qty+t.done.sum(),end.qty)
            pnl=end.qty*end.price-first.qty*first.price-t.done@t.price-t.fee.sum()
            nav=data[(data.policy==k)&(data.month=='2026-04')].start.iloc[0]
            rows.append([co,k,first.qty,first.price,t.done.sum(),end.qty,end.price,pnl,nav,pnl/nav])
    u=pd.DataFrame(rows,columns='id policy initial_qty previous trade qty close pnl nav contribution'.split())
    put(u,'april')
    a=u.pivot(index='id',columns='policy',values='contribution')
    adj=a.P3-a.P2
    p=y.copy();p.loc['2026-04']-=adj['017900']
    put(pd.DataFrame([[n,*hac(t)] for n,t in [('full',y),('omit_202604',y.where(y.index!='2026-04')),('subtract_017900_april',p),('through_202511',y.where(y.index<='2025-11'))]],columns='test n scaled12 lo hi'.split()),'influence')
if __name__=='__main__':review();latest();outlier()
