from get6 import *
import numpy as np
from bisect import bisect_left
S=ROOT/'data/processed'
members=defaultdict(set)
for r in read(S/'R003/month_end.csv'):members[r['date']].add(r['ticker'])
dates=sorted(members)
def proxy():
    market=read(A/'market.csv')
    warm={}
    for f in D.glob('warm*.html'):
        warm[dt.date.fromisoformat(f.stem[4:]).isoformat()]={t:int(q.replace(',','')) for t,q in re.findall(r'<tr[^>]*>\s*<td>\s*(\d{6})</td>\s*<td>.*?</td>\s*<td>\s*([\d,]+)</td>',f.read_text(encoding='utf8'),re.S) if int(q.replace(',',''))>0}
    events=defaultdict(list)
    for x in read(S/'R003/events.csv'):events[x['effective']].append(x)
    universe=members[dates[0]].copy()
    daily=defaultdict(dict)
    for t,d,c,n in query(f"""select ticker,d::varchar,c,shares from '{OUT.as_posix()}/daily.parquet' where c>0 and shares>0 and market='KOSPI' and d between '2008-12-01' and '2025-12-31'"""):
        daily[d][t]=(c,n)
    div={(t,d):v for t,d,v in query(f"""select ticker,d::varchar,dps from '{S.as_posix()}/R005/daily.parquet' where dps>0""")}
    prev={}
    for d in sorted(daily):
        if d<'2009':prev.update(daily[d])
        else:break
    result=[]
    for r in market:
        d=r['date']
        for e in events[d]:
            universe.difference_update(e['removed'].split())
            universe.update(e['added'].split())
        if d in members:assert universe==members[d],d
        use_warm=d<dates[0]
        ref=sorted(warm)[bisect_left(sorted(warm),d)-1] if use_warm else ''
        weights=warm[ref] if use_warm else dict.fromkeys(universe)
        denom=num=count=pay=0
        for t,q in weights.items():
            if t not in prev:continue
            p,n=prev[t]
            size=q if use_warm else n
            denom+=p*size; count+=1
            if (t,d) in div:
                num+=size*div[t,d];pay+=1
        assert denom>0
        pr=float(r['price_return']) if r['price_return'] else None
        tr=float(r['market_return']) if r['market_return'] else None
        estimate=pr+num/denom if pr!=None else None
        combined=tr if tr!=None else estimate
        result.append([d,tr,estimate,combined,pr,num/denom,'observed' if tr!=None else ('warm' if use_warm else 'estimated'),ref,len(weights),count,pay,(estimate-tr)*1e4 if tr!=None else None])
        prev.update(daily.get(d,{}))
    save(A/'market_supplement.csv','date observed proxy supplemental price div_yield source warm_date constituents priced payers error_bp',result)
def estimate():
    m=read(A/'market_supplement.csv')
    timeline=[x['date'] for x in m]
    di={d:i for i,d in enumerate(timeline)}
    ti={t:j for j,t in enumerate(TARGET)}
    ret=np.full((len(timeline),len(TARGET)),np.nan)
    for t,d,x in query(f"select ticker,d::varchar,beta_return from '{S.as_posix()}/R005/daily.parquet' where d<'2026-01-01' and beta_return is not null"):
        ret[di[d],ti[t]]=x
    obs=np.array([float(r['observed']) if r['observed'] else np.nan for r in m])
    for variant in ['observed','supplemental','proxy']:
        rows=[]
        series=np.array([float(r[variant]) if r[variant] else np.nan for r in m])
        for d in dates:
            end=di[d]+1;start=end-252
            assert start>=1
            market=series[start:end]
            y=ret[start:end]
            num=int(np.isfinite(obs[start:end]).sum())
            if not np.isfinite(market).all():
                assert variant=='observed'
                for t in TARGET:rows.append([d,t,int(t in members[d]),timeline[start],num,None,None,None,None,None,None,None,None,'market_gap'])
                continue
            mean=market.mean()
            def fit(mask):
                x=market[mask,None];z=y[mask]
                ok=np.isfinite(z);n=ok.sum(0)
                dx=x-(x*ok).sum(0)/np.maximum(n,1)
                dy=z-np.nansum(z,0)/np.maximum(n,1)
                den=(dx**2*ok).sum(0)
                return n,np.divide(np.nansum(dx*dy,0),den,out=np.full(len(n),np.nan),where=den>1e-18)
            n,b=fit(np.ones(252,bool));lo,l=fit(market<mean);hi,h=fit(market>=mean)
            for j,t in enumerate(TARGET):
                status='pairs' if n[j]<200 else 'down_pairs' if lo[j]<80 else 'up_pairs' if hi[j]<80 else 'variance' if not np.isfinite(l[j]+b[j]+h[j]) else 'ok'
                rows.append([d,t,int(t in members[d]),timeline[start],num,mean,n[j],lo[j],hi[j],*([b[j],l[j],h[j],l[j]-b[j]] if status=='ok' else [None]*4),status])
        fields='date ticker member first_return observed_days market_mean n n_down n_up beta downside_beta upside_beta downside_minus_beta status'
        save((B if variant=='proxy' else A)/(variant+'.csv'),fields,rows)
        selected=[x for x in rows if x[2]]
        if variant!='proxy':save(A/(variant+'_members.csv'),fields,selected)
        print(variant,Counter(x[-1] for x in selected),len({r[0] for r in selected if r[-1]=='ok'}),len({r[1] for r in rows if r[-1]=='ok'}))
if __name__=='__main__':proxy();estimate()
