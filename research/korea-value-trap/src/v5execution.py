"""Segmented execution. A broken valuation ends the whole paired book, never an individual name."""
from v5base import *
from portfolio import fill_day
def taxbp(day):
    return next(rate for end,rate in [('20190603',30),('20210101',25),('20230101',23),('20240101',20),('20250101',18),('20260101',15),('99999999',20)] if day<end)
def value(owed,prices):
    # Entries with a strike are unsold securities. Cash terms cannot finance purchases before payment.
    return sum(u[1] if len(u)==2 else u[2]*max(0,prices[u[3]]-u[4]) for u in owed)
def execute(q,cash,left,prices,adv,live,bp,tax):
    sells=np.minimum.reduce([np.maximum(-left,0),q,np.floor(.05*adv/prices)*live])
    levy=sells@prices*tax/10000
    if not tax:
        return (*fill_day(q,cash,left,prices,adv,live,bp/10000),levy)
    assert bp==0
    available=cash+sells@prices-levy
    buys=np.minimum(np.maximum(left,0),np.floor(.05*adv/prices)*live)
    buys=np.floor(buys*min(1,available/max(buys@prices,1.e-10)))
    done=buys-sells
    end=available-buys@prices
    assert end>=-.001
    return q+done,max(end,0),left-done,levy,levy
def simulate():
    marks={(t.id,t.ex):t for t in tab('rights',converters={'quoted':str}).itertuples()}
    pending=[];cutoffs=[]
    r=read(LONG/'returns.csv').query("basis=='tr'")
    p=read(LONG/'held.csv')
    m=market()
    spin={};spinoffs=[];extra=[]
    for f in sorted((VRAW/'spin').glob('*.xml'))+sorted((INPUT/'spin').glob('*.xml')):
        co=f.name[:6]
        items=[{c.tag:c.get('value') for c in r} for r in et.parse(str(f)).findall('.//result')]
        if not all(x.get('LIST_DT') and x.get('STK_KACD')=='보통주' for x in items):continue
        when=items[0]['LIST_DT']
        dist={x['SHOTN_ISIN']:float(x['STK_FIX_RATIO'])/100 for x in items}
        if co=='014830':
            # The child has one fifth the par value. KSD gives actual shares per old share.
            assert dist.keys()=={'014830','446070'} and abs(dist[co]+dist['446070']/5-1)<1e-6
        else:assert abs(sum(dist.values())-1)<1e-6 and co in dist
        assert all(x['LIST_DT']==when for x in items)
        spin[(co,when)]=dist
        extra.extend(dist)
    ids=np.sort(list(set(p.id)|set(extra)))
    ixs=dict(zip(ids,range(len(ids))))
    def grid(k):return m.pivot(index='d',columns='id',values=k)[ids]
    adv=grid('value').rolling(60).mean().shift().fillna(0).to_numpy()
    live=grid('volume').gt(0).to_numpy()
    px=grid('price').to_numpy()
    ds=m.d.unique().tolist()
    ix=dict(zip(ds,range(len(ds))))
    ev=read(LONG/'event_check.csv',converters={'delivery':str})
    from v5marks import doc
    assert '출자전환으로전환된특수관계인' in doc(20200928000279)
    assert '보통주4주를' in doc(20200923000443) and '보통주10주를' in doc(20200924000661)
    for d,factor,price,no in [('20200929',.25,600,20200928000441),('20201105',.1,1485,20201104000284),('20210115',1.,1105,20210114000469),('20210503',1.,1105,20210430000928)]:
        mask=(ev.id=='012170')&(ev.d==d)
        assert mask.sum()==1 and f'보통주식{price:,}' in doc(no)
        ev.loc[mask,['unresolved','factor','issue']]=[False,factor,'rehabilitation']
    rights=read(LONG/'right_sales.csv')
    div=read(OLD/'ksd_events.csv')
    paid=div[div.applicable&~div.duplicate].set_index(['id','ex']).paid.to_dict()
    for co,d,no,record,amount in [('031440','20231227',20240206000712,'2024-04-03',750),('031440','20241227',20250210001252,'2025-04-01',900),('058650','20251229',20260210000960,'2026-03-27',4300)]:
        s=doc(no)
        assert '배당기준일'+record in s and '결산배당' in s
        a=div[(div.id==co)&(div.record==record.replace('-',''))&div.applicable&~div.duplicate].iloc[0]
        assert a.cash==amount and (ev[(ev.id==co)&(ev.d==a.ex)].credit==amount).sum()==1
        mask=(ev.id==co)&(ev.d==d)
        assert ev[mask].unresolved.sum()==1 and (ev[mask].prev==ev[mask].base).all()
        ev.loc[mask,['unresolved','issue']]=[False,'later_record']
    assert '액면가감액무상감자' in doc(20250925000360)
    assert m[m.id.eq('004710')&m.d.isin(['20250925','20250926'])].shares.tolist()==[32109878]*2
    assert '배당기준일2026-03-27' in doc(20260211001533)
    assert '자기주식임의소각' in doc(20260120000680) and '0.1348985주' in doc(20260120000758)
    for co,d in [('004710','20250926'),('019440','20251229')]:
        ev.loc[(ev.id==co)&(ev.d==d),['unresolved','issue']]=[False,'no_entitlement']
    assert '자기주식0.03333333주' in doc(20260312001199)
    mixed=div[(div.id=='128820')&(div.record=='20260331')].iloc[0]
    assert mixed.cash==120 and mixed.paid=='20260424' and abs(mixed.stock_pct-3.333333)<.00001
    ev.loc[(ev.id=='128820')&(ev.d=='20260330'),['credit','factor','delivery','unresolved','issue']]=[120,1.03333333,'20260424',False,'mixed']
    for co,no,rec in [('128820',20260312001199,'2026-03-31'),('377740',20260311002180,'2026-03-31'),('170900',20260223000834,'2026-03-11'),('034310',20260316001933,'2026-03-31'),('161390',20260220000561,'2026-03-31')]:
        assert '배당기준일'+rec in doc(no) and '결산배당' in doc(no)
        a=div[(div.id==co)&(div.record==rec.replace('-',''))&div.applicable&~div.duplicate].iloc[0]
        assert (ev[(ev.id==co)&(ev.d==a.ex)].credit==a.cash).sum()==1
        ev.loc[(ev.id==co)&(ev.d=='20251229'),['unresolved','issue']]=[False,'later_record']
    for co,d,no in [('095720','20260515',20260512000432),('007280','20260507',20260430000294),('007610','20260429',20260428000622)]:
        x=m[m.id.eq(co)&m.d.le(d)].tail(2)
        ratio=1. if co=='007610' else .5
        assert ('매매거래재개' if ratio==1 else '액면병합') in doc(no)
        assert abs(x.shares.iloc[1]-ratio*x.shares.iloc[0])<2
        ev.loc[(ev.id==co)&(ev.d==d),['unresolved','factor','issue']]=[False,ratio,'relisting']
    put(ev[ev.issue.isin(['mixed','relisting','later_record','no_entitlement','rehabilitation'])],'events')
    events=defaultdict(list)
    for e in ev[ev.id.isin(ids)&(ev.unresolved|ev.credit.gt(0)|ev.factor.ne(1)|ev.issue.eq('certificate'))].itertuples():
        events[e.d].append(e)
    details=[];fail=[];trades=[];ends=[]
    for spec,model,aum,taxed in [('strict',False,1000,False),('intrinsic',True,1000,False),('small',False,100,False),('large',False,3000,False),('tax',False,1000,True),('intrinsic_tax',True,1000,True),('spin_book',True,1000,False),('spin_share',True,1000,False),('spin_tax',True,1000,True)]:
        parts={mon:v for mon,v in p[p.spec.eq("strict")].groupby('month')}
        for bp in ([0] if taxed else [10] if aum!=1000 or spec=='spin_book' else [0,10,30]):
            states=None
            for t in r[r.spec.eq("strict")].itertuples():
                a=parts[t.month].set_index('id')
                start=ix[a['T'].iloc[0]]
                stop=ix[a.d.iloc[0]]
                reset=states is None
                if reset:
                    states={k:(np.zeros(len(ids)),aum*1e8,[],[],aum*1e8) for k in ['P0','P2','P3']}
                    anchor=t.month
                temp=[];fills=[];books=[]
                for pol,(q,cash,owed,due,initial) in states.copy().items():
                    def unissued():
                        arr=np.zeros(len(ids))
                        for day,i,n in due:arr[i]+=n
                        return arr
                    wt=a[pol].reindex(ids,fill_value=0).to_numpy()
                    nav_cut=(q+unissued())@np.nan_to_num(px[start-1])+cash+value(owed,px[start-1])
                    target=np.floor(wt*nav_cut/np.nan_to_num(px[start-1],nan=1))
                    left=np.maximum(-q,target-q-unissued())
                    error=''
                    cost=traded=blocked=taxsum=sold=0
                    for j in range(start,stop+1):
                        d=ds[j]
                        prices=np.nan_to_num(px[j],nan=1.)
                        if j>start:
                            for u in due:
                                if d>=u[0]:q[u[1]]+=u[2]
                            due=[u for u in due if u[0]>d]
                            if d=='20260126' and q[ixs['019440']]>0:
                                # Share exchange effective now. Price at the parent's daily mark, locked until listing.
                                i=ixs['019440']
                                ratio=tab('delisting').query("id=='019440'").ratio.iloc[0]
                                assert abs(ratio-.1348985)<1e-7
                                due.append(('20260212',ixs['058650'],ratio*q[i]))
                                spinoffs.append([spec,t.month,pol,bp,d,'019440',q[i],'058650',ratio,prices[ixs['058650']]])
                                q[i]=0
                            if d=='20260630' and q[ixs['057050']]>0:
                                i=ixs['057050']
                                ratio=tab('delisting').query("id=='057050'").ratio.iloc[0]
                                due.append(('20260720',ixs['005440'],ratio*q[i]))
                                spinoffs.append([spec,t.month,pol,bp,d,'057050',q[i],'005440',ratio,prices[ixs['005440']]])
                                q[i]=0
                            for e in events[d]:
                                i=ixs[e.id]
                                if q[i]<=0:continue
                                if (e.id,d) in spin:
                                    units=q[i]
                                    if j-start<6 and left[i]>0:
                                        error='pending buy '+e.id
                                        break
                                    q[i]=0
                                    for new,ratio in spin[(e.id,d)].items():
                                        h=ixs[new]
                                        q[h]+=units*ratio
                                        if j-start<6:left[h]=-q[h]
                                        spinoffs.append([spec,t.month,pol,bp,d,e.id,units,new,ratio,prices[h]])
                                    continue
                                if spec.startswith('spin_') and (e.id,d)==('025000','20251224'):
                                    s=doc(20251127000890)
                                    assert '자본총계66,203,888,508' in s and '배정비율]-1.000000' in s
                                    assert e.prev==52900
                                    unit=66203888508/4612901 if spec=='spin_book' else .1*e.prev
                                    # Permanently locked, noncash satellite, never transferred into free cash.
                                    owed.append(('99991231',unit*q[i]))
                                    spinoffs.append([spec,t.month,pol,bp,d,e.id,q[i],'0136V0',1.,unit])
                                    q[i]*=.9
                                    continue
                                if e.unresolved and model and (e.id,d) in marks:
                                    z=marks[e.id,d]
                                    units=z.grant*q[i]
                                    owed.append((z.quoted,z.sale*units,units,i,z.prelim))
                                    continue
                                if e.unresolved:
                                    error='unconfirmed '+e.id
                                    break
                                if e.credit>0:
                                    pay=e.delivery if e.issue=='cash_reduction' else paid.get((e.id,d))
                                    if not isinstance(pay,str):error='payment '+e.id;break
                                    owed.append((pay,e.credit*q[i]))
                                if e.issue=='certificate':
                                    cert=rights[(rights.id==e.id)&(rights.d==d)&rights.eligible].iloc[0]
                                    # Only crosses interim days, never a valuation date.
                                    assert str(cert.quoted)<=ds[stop]
                                    owed.append((str(cert.quoted),cert.proceeds*q[i],0.,i,0.))
                                if e.factor!=1:
                                    if e.factor>1 and isinstance(e.delivery,str) and len(e.delivery)==8 and e.delivery>d:
                                        due.append((e.delivery,i,q[i]*(e.factor-1)))
                                    else:
                                        q[i]*=e.factor
                                        if j-start<6:left[i]*=e.factor
                            if error:break
                            cash+=sum(x[1] for x in owed if x[0]<=d)
                            owed=[x for x in owed if x[0]>d]
                        claims=unissued()
                        if np.any(((q+claims)>0)&~np.isfinite(px[j])):
                            error='missing '+ids[np.flatnonzero(((q+claims)>0)&~np.isfinite(px[j]))[0]]
                            break
                        receivable=value(owed,prices)
                        if j==stop:
                            for z in owed:
                                if len(z)>2:pending.append([spec,t.month,bp,pol,d,ids[z[3]],z[2],z[4],prices[z[3]],value([z],prices),z[0]])
                        if j==start:assert abs((q+claims)@prices+cash+receivable-initial)<.02
                        if j-start<6:
                            before=q.copy()
                            blocked+=int(((left!=0)&~live[j]).sum())
                            opening=cash
                            order=left.copy()
                            rate=taxbp(ds[j+2]) if taxed else 0
                            q,cash,left,fee,levy=execute(q,cash,left,prices,adv[j],live[j],bp,rate)
                            taxsum+=levy
                            assert abs((q-before)@prices+cash+fee-opening)<.01
                            sold+=np.maximum(before-q,0)@prices
                            cost+=fee
                            done=q-before
                            traded+=abs(done)@prices
                            assert (abs(done)*prices<=.05*adv[j]+.01).all()
                            if bp==10 and aum==1000:
                                child=np.sign(order)*np.minimum(abs(order),np.floor(.05*adv[j]/prices))*live[j]
                                assert (abs(done)<=abs(child)+1.e-5).all()
                                for i in np.flatnonzero((done!=0)|(left!=0)):
                                    fills.append([spec,t.month,anchor,pol,d,ids[i],before[i],done[i],q[i],prices[i],adv[j,i],live[j,i],left[i],j-start,ds[start-1],px[start-1,i],order[i],wt[i],abs(done[i])*prices[i]*bp/10000,child[i],order[i]-child[i],child[i]-done[i]])
                            if j-start==5:cancel=abs(left)@prices
                        nav=(q+claims)@prices+cash+receivable
                        assert cash>=0 and nav>0
                        if j==stop-1 and spec=='strict' and t.month=='2026-11' and bp==10:
                            for i in np.flatnonzero(q+claims>0):
                                cutoffs.append([pol,d,ids[i],q[i],claims[i],cash,receivable,nav])
                    if error:
                        fail.append([spec,bp,t.month,pol,d,error])
                        break
                    states[pol]=(q,cash,owed,due,nav)
                    temp.append([spec,t.month,anchor,reset,t.H,pol,bp,initial,nav,nav/initial-1,cash,receivable,claims@prices,cost,traded,blocked,cancel,(q>0).sum(),((q+claims)*prices).max()/nav,taxsum,sold,nav_cut,sum(u[1] for u in owed if u[0]=='99991231')])
                    if bp==10 and aum==1000:
                        for i in np.flatnonzero((q+claims>0)|(wt>0)):
                            books.append([spec,t.month,anchor,pol,ids[i],wt[i],q[i],claims[i],prices[i],(q[i]+claims[i])*prices[i]/nav])
                if error:states=None;continue
                details.extend(temp);trades.extend(fills);ends.extend(books)
    v=pd.DataFrame(details,columns='spec month anchor reset H policy bp start nav ret cash receivable claims fees volume blocked cancelled names concentration tax sold cutoff_nav locked_spin'.split())
    put(v,'execution')
    put(pd.DataFrame(cutoffs,columns='policy cutoff id qty pending cash receivable nav'.split()),'cutoff')
    put(pd.DataFrame(pending,columns='spec month bp policy d id qty strike close amount quoted'.split()),'pending')
    put(pd.DataFrame(spinoffs,columns='spec month policy bp d old units new ratio price'.split()),'spin_marks')
    put(pd.DataFrame(fail,columns='spec bp month policy d cause'.split()),'execution_stops')
    put(pd.DataFrame(trades,columns='spec month anchor policy d id prior done after price adv live remaining day cutoff reference order target_w fee child withheld budget_cut'.split()),'orders10')
    put(pd.DataFrame(ends,columns='spec month anchor policy id target_w qty pending price end_w'.split()),'positions10')
    for spec,g in v[v.bp==10].groupby('spec'):
        y=g.pivot(index=['month','reset','H'],columns='policy',values='ret').reset_index()
        print(spec,len(y),y.reset.sum(),y.H.sum(),12*(y.P3-y.P2).mean(),len(fail))
if __name__=='__main__':simulate()
