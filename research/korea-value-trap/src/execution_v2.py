"""Continuous book for D. All quantities, receivables, fees and cash in KRW."""
from v2data import *
from portfolio import P,fill_day
def run(version):
    p=read(OUT/'panel.csv').query("variant==@version and w>0").copy()
    p['next']=p.next.fillna(0).astype(int).astype(str)
    ids=np.sort(p.id.unique())
    prices=db.sql("select * from 'data/processed/krx.parquet' where d>='20260401' order by d,id").df()
    def mat(col):return prices.pivot(index='d',columns='id',values=col)[ids]
    price=mat('price')
    volume=mat('volume')
    adv=mat('value').rolling(60).mean().shift()
    ev=read(OUT/'event_ledger.csv')
    ev=ev[(ev.d>='20260731')&ev.id.isin(ids)]
    grid=price.index
    rev=read(OUT/'reverse.csv')
    changes=[]
    bonus=read(OUT/'bonus.csv',converters={'listing':str})
    allotments=[]
    orders=[];daily=[];monthly=[];payments=[];fills=[];book=[]
    for bp in [0,10,30]:
        for policy in P:
            q=np.zeros(len(ids))
            cash=1e11
            pending=[]
            due={}
            rights=np.zeros(len(ids))
            prior=1e11
            for month,z in p.groupby('month'):
                t,cut,end=z.iloc[0][['T','cutoff','next']]
                assert grid[grid.get_loc(t)-1]==cut
                mark=price.loc[cut].to_numpy()
                weights=z.set_index('id')[policy].reindex(ids,fill_value=0).to_numpy()
                assert np.isfinite(mark[(q>0)|(weights>0)]).all()
                target_nav=(q+rights)@np.nan_to_num(mark)+cash+sum(j[-1] for j in pending)
                target=np.floor(weights*target_nav/np.nan_to_num(mark,nan=1))
                left=np.maximum(target-q-rights,-q)
                initial=left.copy()
                init_pos=q.copy()
                value=0.;cost=0.;dps=0.;paid=0.;locked=0
                if end=='0':
                    if policy in ['P2','P3'] and bp==10:
                        for i in np.flatnonzero((q>0)|(weights>0)):
                            orders.append([month,t,cut,policy,bp,ids[i],mark[i],weights[i],q[i],target[i],left[i],adv.loc[t,ids[i]],target_nav])
                    break
                dates=grid[(grid>=t)&(grid<=end)]
                for j,d in enumerate(dates):
                    px=price.loc[d].to_numpy()
                    good=np.isfinite(px)&(px>0)
                    assert good[(q+rights)>0].all()
                    px=np.where(good,px,1)
                    if j>0:
                        e=ev[ev.d.eq(d)&ev.id.isin(ids[(q+rights)>0])]
                        assert not e.unresolved.any(),(month,d,e.id.tolist())
                        for i in list(due):
                            if due[i]==d:
                                q[i]+=rights[i]
                                rights[i]=0
                                del due[i]
                        for row in e[e.split].itertuples():
                            b=bonus[(bonus.id==row.id)&(bonus.d==d)]
                            if not b.empty:
                                i=np.searchsorted(ids,row.id)
                                ratio=b.iloc[0].ratio
                                assert ratio==1 and not rights[i] and j>=6
                                rights[i]=q[i]*ratio
                                due[i]=b.iloc[0].listing
                                allotments.append([month,policy,bp,d,row.id,q[i],rights[i],due[i]])
                                continue
                            item=rev[(rev.id==row.id)&(rev.d==d)].iloc[0]
                            i=np.searchsorted(ids,row.id)
                            units=int(q[i])
                            divisor=round(1/item.ratio)
                            assert divisor*item.ratio==1 and (left[i]<=0 or j>=6)
                            q[i],odd=divmod(units,divisor)
                            if j<6:left[i]=-q[i]
                            est=odd/divisor*item.reference
                            changes.append([month,policy,bp,d,row.id,units,q[i],odd/divisor,est,item.paid])
                            pending.append((item.paid,row.id,est))
                        for row in e[e.cash.gt(0)].itertuples():
                            amt=q[np.searchsorted(ids,row.id)]*row.cash
                            pending.append((row.paid,row.id,amt))
                            dps+=amt
                            payments.append([policy,bp,d,row.id,row.cash,row.paid,amt])
                        received=sum(u[-1] for u in pending if u[0]<=d)
                        paid+=received
                        cash+=received
                        pending=[u for u in pending if u[0]>d]
                    receivable=sum(u[-1] for u in pending)
                    if j==0:assert abs((q+rights)@px+cash+receivable-prior)<.01
                    if j<6:
                        a=adv.loc[d].fillna(0).to_numpy()
                        trade=good&volume.loc[d].gt(0).to_numpy()&(a>0)
                        locked+=sum((left!=0)&~trade)
                        before=q.copy()
                        q,cash,left,fee=fill_day(q,cash,left,px,a,trade,bp/10000)
                        done=q-before
                        assert (abs(done)*px<=a*.05+.001).all()
                        cost+=fee
                        value+=abs(done)@px
                        for i in np.flatnonzero((done!=0)|(left!=0)):
                            fills.append([month,policy,bp,d,ids[i],before[i],done[i],q[i],px[i],a[i],trade[i],left[i],abs(done[i])*px[i]*bp/10000])
                        if j==5:
                            cancel=abs(left)@px
                            residual=sum(left!=0)
                    nav=(q+rights)@px+cash+receivable
                    assert nav>0 and cash>=0 and (q>=0).all()
                    daily.append([month,d,policy,bp,nav,cash,receivable,(q+rights)@px,((q+rights)*px).max()/nav,((q+rights)>0).sum()])
                for i in np.flatnonzero((q>0)|(weights>0)|(init_pos>0)):
                    book.append([month,policy,bp,ids[i],weights[i],init_pos[i],target[i],initial[i],left[i],q[i],rights[i],px[i],(q[i]+rights[i])*px[i]/nav])
                monthly.append([month,policy,bp,prior,nav,nav/prior-1,cash,receivable,dps,paid,cost,value,locked,cancel,residual,((q+rights)>0).sum()])
                prior=nav
    for name,data,cols in [
        ('bonus_D',allotments,'month policy bp d id old rights listing'),
        ('reverse_D',changes,'month policy bp d id old new fractional estimated_cash paid'),
        ('daily_D',daily,'month d policy bp nav cash receivable stocks max_w n'),
        ('payments_D',payments,'policy bp ex id dps paid gross'),
        ('fills_D',fills,'month policy bp d id before filled after close adv tradeable remaining fees'),
        ('orders_D',orders,'month T cutoff policy bp id price_cut target_w before target change adv nav_cut'),
        ('positions_D',book,'month policy bp id target_w before target requested cancelled end_qty rights price end_w'),
        ('execution_D',monthly,'month policy bp start nav ret cash receivable accrued received fees traded blocked_days cancel_amt cancel_names names')]:
        df=pd.DataFrame(data,columns=cols.split())
        if 'id' in df and len(df):
            day=df['d'] if 'd' in df else df['ex'] if 'ex' in df else df['cutoff'] if 'cutoff' in df else df.month.map(p.drop_duplicates('month').set_index('month').next)
            df['name']=prices.set_index(['id','d']).name.reindex(pd.MultiIndex.from_arrays([df.id,day])).to_numpy()
        put(df,name[:-1]+version)
    print(df.query("bp==10 and policy in ['P2','P3']")[['month','policy','ret','cash','receivable','cancel_names','names']].to_string(index=False))
if __name__=='__main__':
    for version in ['F','D']:run(version)
