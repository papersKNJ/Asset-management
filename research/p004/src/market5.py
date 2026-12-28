from events4 import *
A=ROOT/'data/processed/R005'
B=ROOT/'runs/R005'
M=RAW/'marcap'
def market():
    duckdb.sql("set threads=5")
    duckdb.sql(f"""create or replace table allpx as
    select code, name nm,date::date d,Close::bigint c,Stocks::bigint n,Volume::bigint v from read_csv('{M.as_posix()}/*.gz',all_varchar=true,union_by_name=true) where Market like 'KOS%' and Date>='2008-01-01'
    union all select Code,Name,Date::date,Close::bigint,Stocks::bigint,Volume::bigint from read_parquet('{M.as_posix()}/*.parquet') where Market like 'KOS%' and Date<='2026-01-30'""")
    duckdb.sql(f"""copy (select * from allpx where v>0 qualify row_number() over(partition by code order by d)=1 or code in ('034810','267270','117930')) to '{(B/'new.parquet').as_posix()}' (format parquet)""")
if __name__=='__main__':market()
