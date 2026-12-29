from v3source import *
def certificates(m,detail):
    cert=read(OUT/'certificates.csv')
    p=pd.concat([pd.DataFrame(json.loads(f.read_bytes())['block1']).assign(d=f.stem) for f in sorted((INPUT/'cert').glob('*.json'))])
    p['id']=p.ISU_SRT_CD.str[:6]
    p=p[p.d.eq(p.ISU_SRT_CD.map(cert.set_index('ISU_CD').LIST_DD).str.replace('/',''))]
    p=p.rename(columns={'d':'quoted'})
    p=p.merge(m[['id','d','price','volume']].rename(columns={'d':'quoted'}),on=['id','quoted'])
    p=p.merge(detail[detail.code=='101'],on='id')
    p=p[p.quoted.gt(p.d)&p.quoted.lt(p.listing)].copy()
    for col in ['TDD_CLSPRC','ACC_TRDVOL']:p[col]=pd.to_numeric(p[col].str.replace(',',''),errors='coerce')
    p['same_month']=p.quoted.str[:6]==p.d.str[:6]
    p['proceeds']=p.TDD_CLSPRC*p.ratio
    p['eligible']=p.same_month&p.volume.gt(0)&p.ACC_TRDVOL.gt(0)&p.proceeds.gt(0)
    put(p,'right_sales')
    return p[p.eligible].drop_duplicates(['id','d'],keep=False).set_index(['id','d'])
def postponed(cal,q):
    data=db.read_parquet(str(INPUT/'hf/dart/scan/report/dividend.parquet')).filter("stlm_dt like '%-12-31' and stock_knd='보통주' and se like '주당%현금배당%'").project("stockCode as id,year as fy,thstrm,rcept_no").df()
    data['annual']=pd.to_numeric(data.thstrm.str.replace(',',''),errors='coerce')
    data=data.drop_duplicates(['id','fy'],keep=False)
    # Missing December event only closed when the annual figure matches all verified payouts including the later record date.
    x=cal[cal.detail.str.contains('미정')&cal.record.str.endswith('1231')].copy()
    x['fy']=x.record.str[:4]
    x=x.merge(data,on=['id','fy'],how='left')
    a=q[q.applicable&q.cash_ok&~q.blocked].copy()
    a['fy']=(a.record.str[:4].astype(int)-a.record.str[4:].le('0430').astype(int)).astype(str)
    paid=a.groupby(['id','fy']).agg(amount=('cash','sum'),final=('record','max')).reset_index()
    y=x.merge(paid,on=['id','fy'])
    y=y[y.annual.eq(y.amount)&y.final.gt(y.record)&y.annual.gt(0)]
    put(y,'later_record')
    closed=set(zip(y.id,y.d))
    # Verify record date and common dividend directly in subsequent public announcements.
    checks=[]
    years=set(zip(x.id,x.fy))
    for file in sorted((INPUT/'hf/dart/allFilings').glob('*.parquet')):
        docs=db.read_parquet(str(file)).filter("regexp_matches(report_nm,'현금ㆍ현물배당결정|정기주주총회결과') and content_raw is not null").project('stock_code,rcept_no,content_raw').fetchall()
        for id,no,body in docs:
            fy=str(int(no[:4])-1)
            if (id,fy) not in years:continue
            t=re.sub(r'\s+','',re.sub('<[^>]*>',' ',body))
            ds=re.search(r'배당기준일(\d{4}-\d\d-\d\d)',t)
            dp=re.search(r'1주당배당금\(원\)보통주식([\d,]+)',t)
            old=x[x.id.eq(id)&x.fy.eq(fy)]
            if ds and dp:
                rec=ds[1].replace('-','')
                val=int(dp[1].replace(',',''))
                confirm=q[(q.id==id)&q.record.eq(rec)&q.cash.eq(val)&q.cash_ok&~q.blocked]
                if not (fy+'1231'<rec<=str(int(fy)+1)+'0430' and len(confirm)==1):continue
                reason='later_record'
            elif '보통주식기말배당금-중간ㆍ분기배당금-' in t and '배당금총액(원)-' in t and not len(q[(q.id==id)&q.record.between(fy+'1201',str(int(fy)+1)+'0430')&q.cash.gt(0)]):
                rec='';val=None;reason='AGM_nil'
            else:continue
            for row in old.itertuples():
                checks.append([id,row.d,no,reason,rec,val])
                closed.add((id,row.d))
    put(pd.DataFrame(checks,columns='id d rcept_no reason record cash'.split()),'agm')
    return closed
