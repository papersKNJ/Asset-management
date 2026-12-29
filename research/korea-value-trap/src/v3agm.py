from v3source import *
def select():
    x=read(OUT/'exceptions.csv')
    a=x[x.RGT_RACD.eq('103')&x.kind.isna()].drop_duplicates(['month','id']).copy()
    a['fy']=a.month.str[:4].astype(int)
    q=db.read_parquet('runs/recovery/raw/hf/dart/allFilings/byCode/*.parquet').filter("regexp_matches(report_nm,'정기주주총회결과|현금ㆍ현물배당결정')").project("stock_code as id,rcept_no,rcept_dt,trim(report_nm) as title").df()
    q['fy']=q.rcept_dt.str[:4].astype(int)-1
    return a[['id','fy','name']].merge(q[q.rcept_dt.str[4:6]<'05'],on=['id','fy'])
if __name__=='__main__':
    for d in select().sort_values('title').rcept_dt.unique():
        try:
            f=daily(d)
            print(d,f.stat().st_size,flush=True)
            time.sleep(.55)
        except Exception as e:print(str(e)[:70])
