from events4 import *
import numpy as np
S=ROOT/'data/processed'
A=S/'R007'
B=ROOT/'runs/R007'
dev='--development' in sys.argv
cut='2019-12-01'
def run():
    days=[r['date'] for r in read(S/'R001/ks200_price.csv')]
    nxt=dict(zip(days,days[1:]))
    m={r['date']:r for r in read(S/'R006/market_supplement.csv')}
    if not dev:m.update({r['date']:r for r in read(B/'last_market.csv')})
    variants=['supplemental'] if dev else ['observed','supplemental']
    duckdb.sql(f"create view v as from '{S.as_posix()}/R005/daily.parquet'")
    calendar=sorted(set(r['date'] for r in read(S/'R003/month_end.csv')))
    end=calendar[119] if dev else calendar[-1]
    # Only query needed holding windows and successor dates, never access later outcomes in development.
    prices=defaultdict(dict)
    for t,d,c,r,h,s,u in query(f"""select ticker,d::varchar,can_trade,gross_return,holding_return,state,successor from v
        where d between '{calendar[0]}' and '{nxt[end]}' and (needed or ticker in (select successor from v where state='stock_exit'))"""):
        prices[t][d]=(c,r,h,s,u)
    for var in variants:
        dest=B if dev else A
        tag='dev' if dev else var
        groups=defaultdict(list)
        assignments=[];legs=[];months=[];daily=[]
        for r in read(S/'R006'/(var+'_members.csv')):
            d=r['date'];t=r['ticker']
            if dev and d>=cut:continue
            if r['status']!='ok' or not prices[t][d][0]:continue
            groups[d].append((float(r['downside_beta']),t,float(r['beta']),float(r['upside_beta'])))
        for j,d in enumerate(calendar):
            universe=sorted(groups[d])
            N=len(universe)
            if N<100:
                assert N==0
                continue
            e=nxt[d]
            out=nxt[calendar[j+1]] if j+1<len(calendar) else None
            ds=days[days.index(e)+1:days.index(out)+1] if out else []
            bins=defaultdict(list)
            for k,item in enumerate(universe):bins[1+5*k//N].append(item)
            returns=[];values=[];issues=[];locked=[];cash=[]
            for q in range(1,6):
                g=bins[q];n=len(g)
                bucket=[]
                bad=ill=skip=0
                for down,t,b,up in g:
                    buy=prices[t][e][0] if out else None
                    assignments.append([d,e,out,t,q,1/n,down,b,up,buy])
                    if not out:continue
                    x=1.;path=[];a=t;flag=False;stopped=False
                    if not buy:skip+=1
                    for day in ds:
                        if buy:
                            c,r,h,state,u=prices[a][day]
                            if state=='after_exit':raise ValueError((t,day))
                            if h is None:flag=True
                            if r is None: x=np.nan
                            else:x*=1+r
                            if state=='stock_exit':a=u
                            if day==out:stopped=not prices[a][day][0]
                        path.append(x)
                    bad+=flag;ill+=stopped
                    legs.append([d,t,q,buy,a,x-1,flag,stopped])
                    bucket.append(path)
                if out:
                    v=np.mean(bucket,axis=0)
                    values.append(v)
                    returns.append(v[-1]-1)
                    issues.append(bad);locked.append(ill);cash.append(skip)
            if not out:continue
            assert np.isfinite(returns).all(),d
            market=np.array([float(m[day][var]) for day in ds])
            bm=np.prod(1+market)-1
            spread=returns[-1]-returns[0]
            months.append([d,e,out,N,*returns,spread,bm,returns[0]-bm,returns[-1]-bm,sum(cash),sum(locked),sum(issues),cash[0]+cash[-1],locked[0]+locked[-1],issues[0]+issues[-1]])
            prev=np.ones(5)
            for day,val,mr in zip(ds,np.array(values).T,market):
                daily.append([d,day,mr,*(val/prev-1),(val[-1]-prev[-1])-(val[0]-prev[0])])
                prev=val
        for suffix,head,rows in [('positions','signal entry exit ticker group_id weight downside beta upside bought',assignments),('legs','signal ticker group_id bought final_code ret flagged locked',legs),('months','signal entry exit n q1 q2 q3 q4 q5 spread market q1_active q5_active cash locked flagged tail_cash tail_locked tail_flagged',months),('daily','signal date market q1 q2 q3 q4 q5 spread_pnl',daily)]:
            save(dest/(tag+'_'+suffix+'.csv'),head,rows)
        print(tag,len(assignments),len(months),len(daily))
if __name__=='__main__':run()

