"""R005 independent panel reconciliations, no investment performance tests."""
from market5 import *
import math
duckdb.sql("set threads=5")
duckdb.sql(f"""create view v as select * from '{A.as_posix()}/daily.parquet';
create view p as select * from '{OUT.as_posix()}/daily.parquet';
create view cal as select date d,row_number() over(order by date) seq from '{(ROOT/'data/processed/R001/ks200_price.csv').as_posix()}';
create table z as select *,lag(raw_close) over w c0,lag(adj_close) over w a0,lag(seq) over w prior_i from v join cal using(d) window w as(partition by ticker order by d)""")
stats=[]
def check(label,q,want):
    got=query(q)[0]
    stats.append(f'{label} {got}')
    assert got==want,(label,got,want)
def export(path,q):
    duckdb.sql(f"copy ({q}) to '{path.as_posix()}' (format csv,header true)")
check('universe','select count(distinct ticker),count(*)-count(distinct (ticker,d)),sum(member),sum(needed) from v',(384,0,38432,892341))
for col,source in [('member','select ticker,date::date d from read_csv('+repr((ROOT/'data/processed/R003/month_end.csv').as_posix())+",types={'ticker':'VARCHAR'})"),('needed','select ticker,d from p where needed')]:
    check(col,'select count(*) from ('+source+') anti join (select * from v where '+col+') using(ticker,d)',(0,))
def zero(label,bad):check(label,'select count(*) from z where '+bad,(0,))
zero('bounds','gross_return<=-1 or not isfinite(gross_return) or seq-prior_i>1')
zero('beta','beta_return is not null and (state!=\'trade\' or review is not null or beta_return is distinct from gross_return)')
zero('no assumed recovery',"state in ('initial','missing','unpriced_exit','after_exit') and gross_return is not null")
zero('frozen','state=\'carry\' and (can_trade or gross_return is distinct from 0)')
zero('ordinary identity',"state='trade' and review is null and stock_ratio is null and abs(gross_return-(adj_close/a0-1+coalesce(dps,0)/c0))>1e-10")
zero('stock dividend',"state='trade' and stock_ratio>0 and abs(gross_return-((raw_close*(1+stock_ratio)+coalesce(dps,0))/c0-1))>1e-10")
for t,d,r in [('005930','2018-09-27',(47500+354)/47400-1),('005930','2018-05-04',51900*50/2650000-1),('068270','2013-03-22',55500*.5/26850-1)]:
    check(t+d,f"select abs(gross_return-({r}))<1e-10 from v where ticker='{t}' and d='{d}'",(True,))
check('samsung freeze',"select count(*) from v where ticker='005930' and d between '2018-04-30' and '2018-05-03' and state='carry'",(3,))
check('exits',"select sum(state='stock_exit'),sum(state='cash_exit'),sum(state='unpriced_exit') from v",(26,3,8))
check('sample cash linkage',"select count(*) from v where dps>0 and d between '2010-01-01' and '2025-12-31'",(4528,))
for x in read(B/'terminal.csv'):
    t,d=x['ticker'],x['d']
    assert query(f"select max(d)::varchar from v where ticker='{t}' and can_trade")[0][0]==x['last_trade']
    if x['value_per_old']:
        assert math.isclose((1+float(x['gross_return']))*float(x['old_close']),float(x['value_per_old']),rel_tol=1e-11)
for label,cond in [('all','true'),('sample',"d between '2010-01-01' and '2025-12-31'"),('required','needed')]:
    stats.append(label+' rows, gross, holding, beta, tradable, review '+str(query(f"select count(*),count(gross_return),count(holding_return),count(beta_return),sum(can_trade),count(review) from v where {cond}")[0]))
export(B/'coverage.csv',"select ticker,min(d) first_d,max(d) last_d,count(*) rows_n,count(gross_return) gross_n,count(holding_return) holding_n,count(beta_return) beta_n,sum(needed) needed_n,count(beta_return) filter(needed) beta_needed,sum(member) signals,count(review) review_n from v group by ticker order by ticker")
export(B/'states.csv',"select state,count(*) n,count(gross_return) gross_n,count(holding_return) holding_n,count(beta_return) beta_n,sum(needed) needed_n from v group by state order by state")
export(B/'review.csv',"select * from v where review is not null order by ticker,d")
export(B/'cash.csv',"select * from v where dps is not null or contains(review,'cash_review') order by ticker,d")
export(B/'monthly_pairs.csv',f"""select w.ticker,w.signal,count(v.beta_return) pairs,count(v.beta_return)>=200 meets_count from read_csv('{(RUN/'windows.csv').as_posix()}',types={{'ticker':'VARCHAR'}}) w left join v on w.ticker=v.ticker and v.d>w.start_day and v.d<=w.signal group by 1,2 order by 2,1""")
# The delayed child was not quoted on the parent resumption day.
check('delayed child not backfilled',"select gross_return is null from v where ticker='000060' and d='2011-04-11'",(True,))
start,finish=query("select min(raw_close) filter(d='2011-03-22'),min(raw_close) filter(d='2011-05-13') from v where ticker='000060'")[0]
child=query("select c from v join p using(ticker,d) where v.ticker='138040' and v.d='2011-05-13'")[0][0]
assert (start,finish,child)==(10350,11600,5530)
save(B/'delayed.csv','ticker start_day first_joint_valuation parent_ratio child child_ratio cash gross_interval_est',[['000060','2011-03-22','2011-05-13',.7049248,'138040',.2950752,450,(finish*.7049248+child*.2950752+450)/start-1]])
export(B/'affected_windows.csv',f"""select w.ticker,w.signal,w.exit_day,v.d,v.state,v.review,v.gross_return from read_csv('{(RUN/'windows.csv').as_posix()}',types={{'ticker':'VARCHAR'}}) w join v on v.ticker=w.ticker and v.d>w.signal and v.d<=w.exit_day where v.holding_return is null or not v.can_trade order by w.signal,w.ticker,v.d""")
check('terminal recovery identities',"select count(*) from v where state in ('stock_exit','cash_exit') and (gross_return is null or holding_return is not null)",(0,))
check('cash sample matches',f"""select count(*) from read_csv('{(OUT/'ordinary_cash_candidates.csv').as_posix()}',types={{'ticker':'VARCHAR','id':'VARCHAR'}}) c anti join v on c.ticker=v.ticker and c.session_ex_est=v.d and c.dps_krw=v.dps and c.id=v.receipt""",(1,))
# Distinguish pre-market gaps from old-code terminal dates.
stats.append('monthly windows / with 200 stock pairs '+str(query(f"select count(*),sum(meets_count) from '{(B/'monthly_pairs.csv').as_posix()}'")[0]))
stats.append('PASS')
(B/'checks.txt').write_text('\n'.join(stats),encoding='utf8')
print('\n'.join(stats))
files=[*ROOT.glob('src/*5.py'),*OUT.glob('*.csv'),OUT/'daily.parquet',RUN/'listing_review.csv',RUN/'windows.csv',RUN/'halt_dates.csv',ROOT/'data/processed/R001/ks200_price.csv',ROOT/'data/processed/R003/month_end.csv',*M.glob('*.gz'),*M.glob('*.parquet'),*B.glob('*.csv'),B/'checks.txt',B/'new.parquet',A/'daily.parquet']
save(B/'manifest.csv','path bytes sha256',([str(x.relative_to(ROOT)),x.stat().st_size,sha(x.read_bytes())] for x in files if x.name!='manifest.csv'))

