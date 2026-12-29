"""Segmented execution. A broken valuation ends the whole paired book, never an individual name."""
from v3source import *
from portfolio import fill_day
def simulate():
    r=read(OUT/'returns.csv').query("basis=='tr'")
    p=read(OUT/'held.csv')
    m=market()
    spin={};spinoffs=[];extra=[]
    for f in sorted((INPUT/'spin').glob('*.xml')):
        co=f.name[:6]
        items=[{c.tag:c.get('value') for c in r} for r in et.parse(str(f)).findall('.//result')]
        if not all(x.get('LIST_DT') and x.get('STK_KACD')=='보통주' for x in items):continue
        when=items[0]['LIST_DT']
        dist={x['SHOTN_ISIN']:float(x['STK_FIX_RATIO'])/100 for x in items}
        assert abs(sum(dist.values())-1)<1e-6 and co in dist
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
    ev=read(OUT/'event_check.csv',converters={'delivery':str})
    rights=read(OUT/'right_sales.csv')
    div=read(OLD/'ksd_events.csv')
    paid=div[div.applicable&~div.duplicate].set_index(['id','ex']).paid.to_dict()
    events=defaultdict(list)
    for e in ev[ev.id.isin(ids)&(ev.unresolved|ev.credit.gt(0)|ev.factor.ne(1)|ev.issue.eq('certificate'))].itertuples():
        events[e.d].append(e)
    details=[];fail=[];trades=[];ends=[]
    for spec in ['strict','expanded']:
        parts={mon:v for mon,v in p[p.spec.eq(spec)].groupby('month')}
        for bp in [0,10,30]:
            states=None
            for t in r[r.spec.eq(spec)].itertuples():
                if t.missing:
                    states=None
                    continue
                a=parts[t.month].set_index('id')
                start=ix[a['T'].iloc[0]]
                stop=ix[a.d.iloc[0]]
                reset=states is None
                if reset:
                    states={k:(np.zeros(len(ids)),1e11,[],[],1e11) for k in ['P0','P2','P3']}
                    anchor=t.month
                temp=[];fills=[];books=[]
                for pol,(q,cash,owed,due,initial) in states.copy().items():
                    def unissued():
                        arr=np.zeros(len(ids))
                        for day,i,n in due:arr[i]+=n
                        return arr
                    wt=a[pol].reindex(ids,fill_value=0).to_numpy()
                    nav_cut=(q+unissued())@np.nan_to_num(px[start-1])+cash+sum(u[1] for u in owed)
                    target=np.floor(wt*nav_cut/np.nan_to_num(px[start-1],nan=1))
                    left=np.maximum(-q,target-q-unissued())
                    error=''
                    cost=traded=blocked=0
                    for j in range(start,stop+1):
                        d=ds[j]
                        prices=np.nan_to_num(px[j],nan=1.)
                        if j>start:
                            for u in due:
                                if d>=u[0]:q[u[1]]+=u[2]
                            due=[u for u in due if u[0]>d]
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
                                if e.unresolved:
                                    error='unconfirmed '+e.id
                                    break
                                if e.credit>0:
                                    pay=e.delivery if e.issue=='cash_reduction' else paid.get((e.id,d))
                                    if not isinstance(pay,str):error='payment '+e.id;break
                                    owed.append((pay,e.credit*q[i]))
                                if e.issue=='certificate':
                                    cert=rights[(rights.id==e.id)&(rights.d==d)&rights.eligible].iloc[0]
                                    owed.append((str(cert.quoted),cert.proceeds*q[i]))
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
                        receivable=sum(x[1] for x in owed)
                        if j==start:assert abs((q+claims)@prices+cash+receivable-initial)<.02
                        if j-start<6:
                            before=q.copy()
                            blocked+=int(((left!=0)&~live[j]).sum())
                            q,cash,left,fee=fill_day(q,cash,left,prices,adv[j],live[j],bp/10000)
                            cost+=fee
                            done=q-before
                            traded+=abs(done)@prices
                            assert (abs(done)*prices<=.05*adv[j]+.01).all()
                            if bp==10:
                                for i in np.flatnonzero((done!=0)|(left!=0)):
                                    fills.append([spec,t.month,anchor,pol,d,ids[i],before[i],done[i],q[i],prices[i],adv[j,i],live[j,i],left[i]])
                            if j-start==5:cancel=abs(left)@prices
                        nav=(q+claims)@prices+cash+receivable
                        assert cash>=0 and nav>0
                    if error:
                        fail.append([spec,bp,t.month,pol,d,error])
                        break
                    states[pol]=(q,cash,owed,due,nav)
                    temp.append([spec,t.month,anchor,reset,t.H,pol,bp,initial,nav,nav/initial-1,cash,receivable,claims@prices,cost,traded,blocked,cancel,(q>0).sum(),(q*prices).max()/nav])
                    if bp==10:
                        for i in np.flatnonzero((q+claims>0)|(wt>0)):
                            books.append([spec,t.month,anchor,pol,ids[i],wt[i],q[i],claims[i],prices[i],(q[i]+claims[i])*prices[i]/nav])
                if error:states=None;continue
                details.extend(temp);trades.extend(fills);ends.extend(books)
    v=pd.DataFrame(details,columns='spec month anchor reset H policy bp start nav ret cash receivable claims fees volume blocked cancelled names concentration'.split())
    put(v,'execution')
    put(pd.DataFrame(spinoffs,columns='spec month policy bp d old units new ratio price'.split()),'spin_marks')
    put(pd.DataFrame(fail,columns='spec bp month policy d cause'.split()),'execution_stops')
    put(pd.DataFrame(trades,columns='spec month anchor policy d id prior done after price adv live remaining'.split()),'orders10')
    put(pd.DataFrame(ends,columns='spec month anchor policy id target_w qty pending price end_w'.split()),'positions10')
    for spec,g in v[v.bp==10].groupby('spec'):
        y=g.pivot(index=['month','reset','H'],columns='policy',values='ret').reset_index()
        print(spec,len(y),y.reset.sum(),y.H.sum(),12*(y.P3-y.P2).mean(),len(fail))
if __name__=='__main__':simulate()
