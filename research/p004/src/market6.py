from get6 import *
import math
def market():
    dates={r['date']:float(r['close']) for r in read(ROOT/'data/processed/R001/ks200_price.csv') if '2009'<=r['date']<'2026'}
    quotes=defaultdict(Counter)
    for d,c in query(f"""select basDt,bssIdxClpr from read_parquet('{D.as_posix()}/*.parquet',union_by_name=true)
                         where bssIdxIdxNm='코스피 200 TR' and bssIdxClpr>0"""):
        quotes[dt.date.fromisoformat(d).isoformat()][c]+=1
    kod={}
    for f in D.glob('kodex*.json'):
        for x in json.loads(f.read_bytes()):
            d=dt.date.fromisoformat(x['evalD']).isoformat()
            if d not in dates:continue
            v=float(x['bmIdx'])
            assert v>0 and (d not in kod or v==kod[d])
            kod[d]=v
    direct={r['date']:float(r['tr_close']) for r in read(B/'direct.csv')}
    result=[];prior=None;pp=None
    for d,p in dates.items():
        q=quotes[d]
        k=kod.get(d)
        m=q.most_common(1)[0][0] if q else None
        tr=direct.get(d) or m or k
        r=tr/prior-1 if prior and tr else None
        pr=p/pp-1 if pp else None
        result.append([d,tr,r,p,pr,k,m,sum(q.values()),len(q),int(bool(k and m and k!=m)),r-pr if r!=None else None,direct.get(d)])
        prior=tr;pp=p
    save(A/'market.csv','date tr_close market_return price_close price_return samsung archive_mode archive_n variants disagreement tr_minus_price direct',result)
    print('samsung, archive, overlap, disagreements',len(kod),sum(bool(x) for x in quotes.values()),sum(bool(r[5] and r[6]) for r in result),sum(r[9] for r in result))
    print('first last',min(kod),max(kod))
    print('largest divergence',[(r[0],r[5:7],round(r[10],5)) for r in sorted((x for x in result if x[10]!=None),key=lambda x:-abs(x[10]))[:8]])
if __name__=='__main__':market()
