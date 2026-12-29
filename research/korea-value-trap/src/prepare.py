from mirror import duckdb as db,RAW
from collect import days
from signals import OUT,save
import pandas as pd,numpy as np,json,sys
def finance():
    # Use long individual archives only before the consolidated panel. No overwrite by filing date.
    a="data/raw/dartlab/dart/"
    cols='corp_code,corp_name,rcept_no,fs_div,bsns_year,reprt_code,sj_div,account_id,currency,thstrm_amount,thstrm_add_amount'
    db.sql(f"""create or replace temp view raw_fin as
        select stock_code as id,{cols} from read_parquet('{a}finance/*.parquet',union_by_name=true) where bsns_year<'2021'
        union all select stockCode as id,{cols} from '{a}scan/finance.parquet' where bsns_year>='2021'""")
    db.sql(f"""create or replace temp table shares as
        with src as (select stockCode id,corp_code,rcept_no,stlm_dt, se,
        try_cast(replace(istc_totqy,',','') as bigint) n
        from '{a}scan/report/stockTotal.parquet' where regexp_full_match(rcept_no,'[0-9]{{14}}'))
        select id,corp_code,rcept_no,stlm_dt,
        max(n) filter(where se in ('보통주','보통주식')) common_n,max(n) filter(where se='합계') total_n
        from src group by all""")
    x=db.sql("""with nums as (select id,corp_code,corp_name,rcept_no,fs_div,bsns_year,reprt_code,sj_div,
         replace(account_id,'ifrs-full_','ifrs_') acct,
         try_cast(thstrm_amount as bigint) v,try_cast(thstrm_add_amount as bigint) ytd
         from raw_fin where currency='KRW' and sj_div in ('BS','IS','CIS') and fs_div in ('CFS','OFS')),
        wide as (select id,corp_code,corp_name,rcept_no,fs_div,bsns_year,reprt_code,
        max(v) filter(where sj_div='BS' and acct='ifrs_Assets') assets,
        max(v) filter(where sj_div='BS' and acct=if(fs_div='CFS','ifrs_EquityAttributableToOwnersOfParent','ifrs_Equity')) book,
        max(if(reprt_code='11011',v,if(reprt_code='11013',coalesce(ytd,v),ytd))) filter(where acct='dart_OperatingIncomeLoss') op,
        count(distinct if(reprt_code='11011',v,ytd)) filter(where acct='dart_OperatingIncomeLoss') n_op
        from nums group by all)
        select w.*,s.stlm_dt,s.common_n,s.total_n from wide w left join shares s using(id,corp_code,rcept_no)
        order by id,bsns_year,reprt_code,fs_div""").df()
    x['q']=x.reprt_code.map({'11013':1,'11012':2,'11014':3,'11011':4})
    x['end']=pd.to_datetime(x.stlm_dt,errors='coerce')
    x['date']=x.rcept_no.str[:8]
    x['year']=x.bsns_year.astype(int)
    x['ok_date']=(x.end.dt.year==x.year)&(x.end.dt.month==x.q*3)&x.end.dt.is_month_end&(x.date>x.end.dt.strftime('%Y%m%d'))
    save(x,'filings')
    print('reports',x.shape,x.ok_date.sum(),x.isna().mean().round(4).to_dict())
    x=x[x.ok_date & (x.n_op<=1)].copy()
    key=['id','corp_code','year','q','fs_div']
    x=x.drop_duplicates(key,keep=False)
    prev=x[key+['assets','op','date','rcept_no']].copy()
    prev.year+=1
    y=x.merge(prev,on=key,suffixes=('','_prior'),validate='1:1')
    fy=prev[prev.q==4].drop(columns=['q','assets']).rename(columns={'date':'date_fy','op':'fy','rcept_no':'rcept_fy'})
    y=y.merge(fy,on=key[:3]+['fs_div'],validate='m:1')
    y['ttm']=np.where(y.q==4,y.op,y.op+y.fy-y.op_prior)
    y['avg_assets']=(y.assets+y.assets_prior)/2
    y['profit']=y.ttm/y.avg_assets
    y['available_after']=y[['date','date_prior','date_fy']].max(axis=1).astype(str)
    y['ordinary']=((y.common_n>0)&(y.common_n==y.total_n)).fillna(False)
    # Avoid treating OFS as comparable when CFS for the same period exists.
    cfs=x[x.fs_div=='CFS'][key[:-1]].assign(has_cfs=True)
    y=y.merge(cfs,on=key[:-1],how='left')
    y=y[(y.fs_div=='CFS')|y.has_cfs.isna()].copy()
    y=y.dropna(subset=['ttm','book','assets','assets_prior','profit'])
    y=y[(y.assets>0)&(y.assets_prior>0)]
    assert not y.duplicated(key[:-1]).any()
    save(y,'accounts')
    print('ttm',len(y),y.id.nunique(),y.end.min(),y.end.max(),y.ordinary.sum())
def market():
    ds=[d for d in days() if '20151001'<=d<'20261201']
    fs=[RAW/f'sto/stk_bydd_trd/{d}.json' for d in ds]
    missing=[p.stem for p in fs if not p.exists()]
    if missing:raise ValueError((len(missing),missing[:10]))
    # Stream JSON in batches for bounded memory.
    cols='BAS_DD ISU_CD ISU_NM TDD_CLSPRC CMPPREVDD_PRC FLUC_RT ACC_TRDVOL ACC_TRDVAL MKTCAP LIST_SHRS'.split()
    import operator
    take=operator.itemgetter(*cols)
    out=[]
    for i in range(0,len(fs),150):
        z=[]
        for f in fs[i:i+150]:
            rows=json.loads(f.read_bytes())['OutBlock_1']
            assert rows and all(r['BAS_DD']==f.stem for r in rows)
            z.extend(map(take,rows))
        x=pd.DataFrame(z,columns='d id name price diff pct volume value cap shares'.split())
        for k in x.columns[3:]:x[k]=pd.to_numeric(x[k],errors='coerce')
        out.append(x)
    x=pd.concat(out,ignore_index=True)
    print(len(x),x.id.nunique(),x.isna().sum())
    assert not x.duplicated(['d','id']).any()
    print('cap mismatch',((x.price*x.shares-x.cap).abs()>1).sum())
    db.register('market_data',x)
    db.sql("copy market_data to 'data/processed/krx.parquet' (format parquet,compression zstd)")
    save(x.groupby('d').agg(n=('id','size'),cap=('cap','sum'),volume=('volume','sum'),missing=('price',lambda v:v.isna().sum())).reset_index(),'sessions')
if __name__=='__main__':
    if 'market' in sys.argv:market()
    if 'finance' in sys.argv:finance()
