"""R005. Gross ex-post wealth returns in KRW. No strategy selection."""
from market5 import *
from bisect import bisect_left,bisect_right
import gzip,math
days=[x['date'] for x in read(ROOT/'data/processed/R001/ks200_price.csv') if x['date']>='2009-01-01']
ix={d:j for j,d in enumerate(days)}
def exday(d):
    i=bisect_right(days,d)
    return days[i-2] if i>=2 and d<=days[-1] else ''
def build():
    if not (B/'new.parquet').exists():market()
    duckdb.sql(f"create or replace view p as from '{OUT.as_posix()}/daily.parquet'")
    new={(t,str(d)):(c,n) for t,nm,d,c,n,v in query(f"from '{B.as_posix()}/new.parquet'")}
    cash={(x['ticker'],x['session_ex_est']):x for x in read(OUT/'dividend_events.csv') if x['session_ex_est'] in ix}
    assert len(cash)==sum(r['session_ex_est'] in ix for r in read(OUT/'dividend_events.csv'))
    stock={}
    for x in sorted(read(OUT/'stock_dividends.csv'),key=lambda x:x['announced']):
        if x['shares_per_share']:stock[x['ticker'],exday(x['record_date'])]=x
    splits={}
    spin={}
    # Child first-day listed common shares per outstanding parent common share;
    # these are allocation proxies, not evidence of a brokerage credit.
    children=dict(x.split(':') for x in """00007011:145990 00007025:0120G0 00015019:336370,336260 00021021:375500 00024012:161390 00123023:460860,460850 00163013:185750 00202010:120110 00238020:344820 00284009:107590 00284011:134380 00349013:180640 00355021:383800 00417011:139480 00480018:298000,298040,298050,298020 00480024:487570 00544023:453340 00595023:457190 00684012:161000 00707024:499790 00806020:353200 00941020:363280 00954017:267250,267260,267270 00983023:452260 01006023:456040 01181023:465770 01245024:489790 01483022:446070 01680011:134790 05191009:108670 05300014:192520,192530 20794025:0126Z0""".split())
    audit=[]
    for r in read(RUN/'listing_review.csv'):
        t,d=r['ticker'],r['d']
        if d not in ix or r['status'] in ('other_security','no_change_reported'):continue
        title=r['title']
        if '회사분할' in title:
            ids=children.get(t+d[2:4],'')
            value=0
            keep=int(r['reported_post'])/int(r['reported_pre'])
            if ids:
                for child in ids.split(','):
                    price,num=new[child,d]
                    value+=price*num/int(r['reported_pre'])
            spin[t,d]=(keep,value,ids)
        elif '액면분할' in title or '액면병합' in title:
            splits[t,d]=int(r['reported_post'])/int(r['reported_pre'])
        else:splits[t,d]=None
    # Allocations in KIND correction notices, per pre-event common share.
    legs=[('000700','2014-06-20','117930',1.0145742,'20140403000407'),
          ('003940','2013-03-25','000070',.3035135,'20121207000394'),
          ('010520','2014-01-24','004020',.3894677,'20131031000162'),
          ('042670','2021-07-21','034020',.4719929,'20210416000597'),
          ('002270','2017-10-30','004990',1.7870328,'20170725000459'),
          ('005300','2017-10-30','004990',8.2301943,'20170725000406'),
          ('023530','2017-10-30','004990',1.1444932,'20170725000391')]
    idx={x['id']:x for x in read(OUT/'notices.csv')}
    for t,d,child,n,x in legs:
        assert str(n) in re.sub(r'\s+','',document(idx[x])[0])
        c=new[child,d][0] if child=='117930' else query(f"select c from p where ticker='{child}' and d='{d}' and v>0")[0][0]
        spin[t,d]=(spin[t,d][0],n*c,child)
    save(B/'allocations.csv','ticker d child ratio id',legs)
    assert abs(14214000*2.5*.7038762+48670759-73683000)<3
    spin['004990','2017-10-30']=(2.5*.7038762,new['280360','2017-10-30'][0]*4209102/14214000,'280360')
    spin['000700','2009-12-29']=(.1616362,new['117930','2009-12-29'][0]*.8383638,'117930')
    # Price and shares jointly show a 2:1 consolidation, classified as provisional.
    splits['068270','2013-03-22']=.5
    for (t,d),(keep,value,ids) in sorted(spin.items()):
        audit.append([t,d,keep,ids,value if ids else '', 'basket_proxy' if ids else 'unresolved'])
    save(B/'spin.csv','ticker d keep children child_value_per_old status',audit)
    ends={r['ticker']:r for r in read(OUT/'delist.csv')}
    deals={r['ticker']:r for r in read(OUT/'terminal_candidates.csv')}
    halts={}
    for r in read(RUN/'halt_dates.csv'):
        for d in days[ix[r['first_zero']]:ix[r['last_zero']]+1]:halts[r['ticker'],d]=r['evidence']
    for t,r in deals.items():
        u,d=r['successor_candidate'],r['first_positive_on_or_after_delist']
        if not u:continue
        if u in TARGET:
            price=query(f"select c from p where ticker='{u}' and d='{d}' and v>0")[0][0]
        else:price=new[u,d][0]
        r['value']=price*float(r['shares_per_old'])
    terminal=[]
    linked=set()
    with gzip.open(B/'series.csv.gz','wt',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow('ticker d needed member can_trade state raw_close adj_close dps stock_ratio price_return gross_return holding_return beta_return review receipt successor'.split())
        for t in TARGET:
            base={str(d):(need,mem,c,a,v,nv) for d,need,mem,c,a,v,nv in query(f"select d,needed,member,c,adj,v,nv from p where ticker='{t}' and d>='2009-01-01'")}
            closing=ends.get(t)
            deal=deals.get(t,{})
            end=(deal.get('first_positive_on_or_after_delist') or closing['delisted']) if closing else max(base)
            j=bisect_left(days,end)
            if j>=len(days):j=len(days)-1
            prev=None
            missing=False
            pending=False
            deferred=0.
            for i in range(ix[min(base)],j+1):
                d=days[i]; key=t,d
                need,mem,c,a,v,nv=base.get(d,(False,False,None,None,None,None))
                ca=cash.get(key,{})
                st=stock.get(key,{})
                amount=float(ca['dps_krw']) if ca and not ca['flags'] else 0
                sr=float(st.get('shares_per_share',0))
                if ca:linked.add(key)
                reason=[]
                if ca and ca['flags']:reason.append('cash_review')
                if ca and ca['flags']:amount=0
                receipt=ca.get('id','')
                tradable=bool(c and a and v and v>0)
                pr=ret=hold=beta=None
                succ=''
                if closing and i==j:
                    assert prev and days[prev[0]]==closing['last_trade'],(t,prev)
                    succ=deal.get('successor_candidate','')
                    val=deal.get('value') or float(deal.get('cash_krw_per_old') or 0)
                    state='stock_exit' if succ else 'cash_exit' if val else 'unpriced_exit'
                    if val:ret=val/prev[1]-1
                    reason.append('settlement_proxy' if val else 'unknown_recovery')
                    receipt=deal.get('id','')
                    terminal.append([t,days[prev[0]],prev[1],d,state,succ,val or '',ret,receipt])
                    tradable=False
                elif not tradable:
                    if prev and (v==0 or nv==0):
                        state='carry'
                        if halts.get(key,'no_date_match')=='no_date_match':reason.append('zero_unconfirmed')
                        if ca or st:
                            pending=True
                            deferred+=amount
                        if pending:reason.append('distribution_on_halt')
                        if not missing:ret=0.
                        if not pending and not missing and not reason:hold=ret
                    else:
                        state='missing'
                        missing=True
                elif not prev:
                    state='initial'
                    prev=(i,c,a)
                    missing=False
                else:
                    k,p0,a0=prev
                    state='resume' if i-k>1 else 'trade'
                    pr=a/a0-1
                    growth=pr+1
                    factor=growth*p0/c
                    if missing:reason.append('data_gap')
                    if pending:reason.append('distribution_on_halt')
                    if key in spin:
                        keep,value,ids=spin[key]
                        if ids:
                            growth=(keep*c+value)/p0
                            reason.append('spin_proxy')
                        else:reason.append('spin_unresolved')
                    elif key in splits:
                        n=splits[key]
                        if n:
                            growth=n*c/p0
                            if abs(factor/n-1)>.003:reason.append('split_conflict')
                        else:reason.append('capital_change')
                    elif sr:
                        growth=c*(1+sr)/p0
                        if abs(factor/(1+sr)-1)>.003:reason.append('stock_conflict')
                    elif abs(factor-1)>.003:reason.append('other_adjustment')
                    if abs(growth-1)>.305:reason.append('large_move')
                    if amount and abs(factor-1)>.003 and not sr:reason.append('cash_factor')
                    ret=growth-1+(amount+deferred)/p0 if not missing and 'spin_unresolved' not in reason else None
                    deferred=0.
                    if not reason:hold=ret
                    if state=='trade':beta=hold
                    prev=(i,c,a)
                    missing=pending=False
                w.writerow([t,d,need,mem,tradable,state,c,a,amount if ca and not ca['flags'] else None,sr or None,pr,ret,hold,beta,'|'.join(reason) or None,receipt,succ])
            if closing:
                for d in sorted(date for date in base if date>days[j]):
                    need,mem,*_=base[d]
                    if need:w.writerow([t,d,need,mem,False,'after_exit',*([None]*11)])
    save(B/'terminal.csv','ticker last_trade old_close d state successor value_per_old gross_return receipt',terminal)
    save(B/'outside.csv','ticker d receipt',[[t,d,cash[t,d]['id']] for t,d in sorted(set(cash)-linked)])
    duckdb.sql(f"""copy (select * from read_csv('{(B/'series.csv.gz').as_posix()}',types={{'ticker':'VARCHAR','receipt':'VARCHAR','successor':'VARCHAR','stock_ratio':'DOUBLE','dps':'DOUBLE','gross_return':'DOUBLE','price_return':'DOUBLE','holding_return':'DOUBLE','beta_return':'DOUBLE'}},sample_size=-1)) to '{(A/'daily.parquet').as_posix()}' (format parquet,compression zstd)""")
if __name__=='__main__':build()
