from beta6 import *
def verify():
    log=[]
    def report(tag,*v):
        log.append(tag+' '+str(v))
        print(log[-1])
    sql=duckdb.sql
    sql('set threads=5')
    def export(name,q):
        sql(f"copy ({q}) to '{(B/name).as_posix()}' (format csv,header true)")
    for r in map(json.loads,(B/'sources.jsonl').read_text().splitlines()):
        assert sha((D/r['file']).read_bytes())==r['sha']
    sql(f"""create view m as from '{A.as_posix()}/market.csv';
    create view s as select *,row_number() over(order by date) i from '{A.as_posix()}/market_supplement.csv';
    create view p as select ticker,d,beta_return y from '{S.as_posix()}/R005/daily.parquet' where beta_return is not null;
    create view w as select distinct signal, start_day from '{RUN.as_posix()}/windows.csv';
    create view keys as select date,ticker from read_csv('{S.as_posix()}/R003/month_end.csv',sample_size=-1,types={{'ticker':'VARCHAR'}})""")
    assert query("select count(*) from m where direct<>archive_mode or tr_close<=0")==[(0,)]
    report('market dates levels returns start end archive direct overlap mismatch',query("""select count(*),count(tr_close),count(market_return),min(date) filter(tr_close>0),max(date),count(archive_mode),count(direct),count(samsung+archive_mode),sum(disagreement) from m"""))
    export('index_review.csv',"select * from m where disagreement=1 or variants>1 or abs(tr_minus_price)>0.003 order by date")
    export('proxy_errors.csv',"""select year(date) yr,count(observed) n,avg(abs(error_bp)) mae_bp,sqrt(avg(error_bp^2)) rmse_bp,max(abs(error_bp)) max_abs_bp,corr(observed,proxy) correlation from s group by 1 order by 1""")
    report('proxy vs observed n MAE RMSE max_bp corr',query("select count(observed),avg(abs(error_bp)),sqrt(avg(error_bp^2)),max(abs(error_bp)),corr(observed,proxy) from s"))
    assert query('select count(*) from s where observed is not null and observed<>supplemental')[0][0]==0
    for variant in ('observed','supplemental','proxy'):
        path=(B if variant=='proxy' else A)/(variant+'.csv')
        sql(f"""create or replace view b as from read_csv('{path.as_posix()}',sample_size=-1,types={{'ticker':'VARCHAR'}})""")
        assert query('select count(*),count(distinct (date,ticker)),sum(member) from b')[0]==(73728,73728,38432)
        assert not query("select * from keys anti join (select * from b where member=1) using(date,ticker) limit 1")
        assert not query("select * from b where (status='ok') is distinct from (beta is not null and downside_beta is not null and upside_beta is not null) or n<>n_down+n_up limit 1")
        # Different implementation. R004 calendar windows, grouped SQL regressions with intercept.
        sql(f"""create or replace table pairs as
          with windows as (select w.signal,s.date d,s.{variant} x,avg(s.{variant}) over(partition by signal) mu,
          count(s.{variant}) over(partition by signal) full_n from w join s on s.date>w.start_day and s.date<=w.signal)
          select signal as date,ticker,count(*) n2,count(*) filter(x<mu) lo,count(*) filter(x>=mu) hi,
          regr_slope(y,x) b2,regr_slope(y,x) filter(x<mu) l2,regr_slope(y,x) filter(x>=mu) h2
          from windows join p using(d) where full_n=252 group by 1,2""")
        assert not query("""select * from b left join pairs using(date,ticker) where
        (status='ok')<>coalesce(n2>=200 and lo>=80 and hi>=80 and isfinite(b2+l2+h2),false)
        or (status!='market_gap' and (n!=coalesce(n2,0) or n_down!=coalesce(lo,0) or n_up!=coalesce(hi,0))) limit 1""")
        err=query("""select max(abs(beta-b2)),max(abs(downside_beta-l2)),max(abs(upside_beta-h2)),max(abs(downside_minus_beta-(l2-b2))) from b join pairs using(date,ticker) where status='ok'""")[0]
        assert max(err)<1e-9
        report(variant+' max OLS differences',err)
        if variant=='proxy':continue
        export(variant+'_coverage.csv',"""select date,max(observed_days) observed_days,count(beta) all_ok,sum(member) members,count(beta) filter(member=1) member_ok,
        count(beta) filter(member=1)>=100 count_pass from b group by date order by date""")
        report(variant+' first, last, months, all, tickers, member, member tickers',query("""select min(date),max(date),count(distinct date),count(*),count(distinct ticker),sum(member),count(distinct ticker) filter(member=1) from b where status='ok'"""))
        report(variant+' min max eligible members',query("select min(k),max(k) from (select date,count(*) k from b where member=1 and status='ok' group by date)"))
        export(variant+'_ticker.csv',"select ticker,count(beta) all_ok,sum(member) members,count(beta) filter(member=1) member_ok,max(n) most_pairs from b group by ticker order by ticker")
    diff=[]
    for field in ['beta','downside_beta','upside_beta']:
        diff.append(query(f"""select '{field}',count(*),avg(abs(a.{field}-b.{field})),median(abs(a.{field}-b.{field})),quantile_cont(abs(a.{field}-b.{field}),0.95),corr(a.{field},b.{field})
        from read_csv('{A.as_posix()}/observed.csv',sample_size=-1,types={{'ticker':'VARCHAR'}}) a join b using(date,ticker)
        where a.status='ok' and b.status='ok' and a.member=1""")[0])
    save(B/'sensitivity.csv','metric n mae median_abs p95_abs correlation',diff)
    report('sensitivity',diff)
    (B/'checks.txt').write_text('\n'.join(log)+'\nPASS\n',encoding='utf8')
    files=[*ROOT.glob('src/*6.py'),*A.glob('*.csv'),B/'sources.jsonl',*B.glob('*.csv'),S/'R001/ks200_price.csv',S/'R003/month_end.csv',S/'R003/events.csv',OUT/'daily.parquet',S/'R005/daily.parquet',RUN/'windows.csv',B/'checks.txt']
    save(B/'manifest.csv','path size sha256',[[str(f.relative_to(ROOT)),f.stat().st_size,sha(f.read_bytes())] for f in files if f.name!='manifest.csv'])
if __name__=='__main__':verify()
