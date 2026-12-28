"""Check ex-rights bases from prices and exchange change amounts independently of adjusted prices."""
from settle20 import D,RAW,R,duckdb,pd,np
a=pd.read_csv(D/'reviews.csv',dtype={'ticker':str}).query("evidence in ['rights_mark','bonus_reference','indexed_rights','unverified_factor']").copy()
a['filing_base']=a.detail.str.extract(r'ex_reference=(\d+)')[0].astype(float)
x=duckdb.sql(f"""with px as (
    select Code,Date::date as dt,Close::double as px,Changes::double ch from
    read_csv('{RAW.as_posix()}/R004/marcap/*.gz',all_varchar=true,union_by_name=true)
    union all select Code,Date::date,Close,Changes from '{RAW.as_posix()}/R004/marcap/*.parquet')
    select a.ticker,a.day,a.q,a.observed,a.refs,a.evidence,filing_base,px,ch,px-ch as price_base,
           px/(1+old) as implied,10000*(px/(px-ch)-1-old) as diff_bp
    from px join a on Code=a.ticker and dt=a.day::date order by day,ticker""").df()
assert len(x)==len(a) and not x.duplicated(['ticker','day']).any()
assert np.isfinite(x.price_base).all() and x.price_base.min()>0
x['verified']=x.filing_base.eq(x.price_base)
x.to_csv(R/'ex_rights.csv',index=False)
print(x.groupby('evidence').agg(n=('ticker','size'),match=('verified','sum'),abs_max_bp=('diff_bp',lambda v:abs(v).max())))
assert x[x.filing_base.notna()].verified.all()
