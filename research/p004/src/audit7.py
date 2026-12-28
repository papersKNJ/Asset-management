from test7 import *
import hashlib,platform
rows=[]
for tag in ['observed','supplemental']:
    p,l,m,d=verify(tag)
    z=l.merge(m[['signal','entry','exit']],on='signal')
    raw=(S/'R005/daily.parquet').as_posix()
    v=duckdb.sql(f"""select z.signal,z.ticker,product(1+r.gross_return)-1 as gain, count(*) as days_held
    from z join '{raw}' r on z.ticker=r.ticker and r.d>cast(z.entry as date) and r.d<=cast(z.exit as date)
    where z.bought and z.ticker=z.final_code group by 1,2""").df()
    u=z[z.bought & (z.ticker==z.final_code)].merge(v,on=['signal','ticker'],how='left')
    assert (u.days_held==u.signal.map(d.groupby('signal').size())).all()
    assert np.allclose(u.ret,u.gain,rtol=0,atol=1e-12)
    for row in z[z.ticker!=z.final_code].itertuples():
        val,count=duckdb.sql(f"""with change as (select d as x from '{raw}' where ticker='{row.ticker}' and state='stock_exit' and successor='{row.final_code}')
        select product(1+gross_return)-1,count(*) from '{raw}',change
        where d>'{row.entry}' and d<='{row.exit}' and ticker=if(d<=x,'{row.ticker}','{row.final_code}')""").fetchall()[0]
        assert count==sum(d.signal==row.signal) and abs(val-row.ret)<1e-12
    print(tag,len(u),len(z),sum(z.ticker!=z.final_code),m.n.min(),m.n.max(),m.n.mean(),m.market.mean())
    for name,w in [('all',m),('no_locked',m[m.tail_locked==0]),('no_flags_or_locks',m[(m.tail_flagged+m.tail_locked)==0])]:
        rows.append([tag,name,len(w),w.spread.mean(),w.loc[w.spread>0,'spread'].mean(),w.loc[w.spread<0,'spread'].mean()])
save(B/'diagnostics.csv','series filter n mean positive_mean negative_mean',rows)
files=[S/'R001/ks200_price.csv',S/'R003/month_end.csv',S/'R005/daily.parquet',S/'R006/market_supplement.csv',*sorted((S/'R006').glob('*_members.csv')),*sorted(A.glob('*.csv')),*sorted(B.glob('*.csv')),B/'PLAN.md',B/'source.txt',B/'20260102.json',*sorted((ROOT/'src').glob('*.py'))]
with (B/'manifest.txt').open('w',encoding='utf8') as f:
    print(platform.python_version(),pd.__version__,np.__version__,duckdb.__version__,file=f)
    for obj in files:
        with obj.open('rb') as data: print(hashlib.file_digest(data,'sha256').hexdigest(),obj.relative_to(ROOT),file=f)


