from v2fetch import *
from lxml.html import fromstring
from lxml import etree as et
from collections import defaultdict
import re,pandas as pd,numpy as np,duckdb as db
PRO=ROOT/'data/processed'
def put(x,name):
    x.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def read(path,**kw):
    return pd.read_csv(path,dtype={k:str for k in 'id corp_code date d available_after rcept_no rcept_no_prior rcept_fy date_fy date_prior cutoff T ex record paid'.split()},low_memory=False,**kw)
def pages(folder):
    groups=defaultdict(list)
    for f in (RAW/folder).glob('*.html'):groups[f.stem.rsplit('_',1)[0]].append(f)
    for group,files in sorted(groups.items()):
        files.sort(key=lambda p:int(p.stem.split('_')[-1]))
        match=re.search(r'\[(\d+)/(\d+)\] \[총 ([,\d]+)건\]',files[0].read_text('utf8'))
        if not match or len(files)!=int(match[2]):continue
        total=int(match[3].replace(',',''))
        nr=0
        for i,f in enumerate(files,1):
            h=f.read_text('utf8')
            assert f'[{i}/{len(files)}]' in h
            rows=fromstring(h).xpath('//tbody/tr')
            nr+=len(rows)
            for row in rows:yield group,row
        assert nr==total,(group,nr,total)
def registry():
    data=[]
    for group,r in pages('registry'):
        c=r.xpath('./td')
        href=c[1].xpath('.//a/@href')
        code=re.search(r"'(\d{8})'",href[0]) if href else None
        receipt=c[2].xpath('.//a/@id')
        if not receipt:continue
        no=receipt[0].split('_')[-1]
        title=''.join(c[2].text_content().split())
        period=re.search(r'[(](\d{4})[.](\d\d)[)]',title)
        date=c[-2].text_content().strip().replace('.','')
        data.append([group,code[1] if code else '',no,date,title,period[1]+period[2] if period else '',int('정정' in title),int('연' in c[-1].text_content()),''.join(c[1].text_content().split())])
    a=pd.DataFrame(data,columns='source corp_code rcept_no date title ym revised cfs name'.split())
    assert not a.rcept_no.duplicated().any()
    put(a,'registry')
    print('registry',len(a),a.groupby('source').size().to_dict(),(a.date!=a.rcept_no.str[:8]).sum())
    return a
def stock():
    data=[]
    for group,r in pages('stock'):
        c=r.xpath('./td')
        rc=c[1].xpath('.//a/@id')[0][2:]
        co=re.search(r"'(\d{8})'",c[0].xpath('.//span/@onclick')[0])[1]
        typ=''.join(c[2].text_content().split())
        value=c[10].text_content().strip().replace(',','')
        data.append([group,co,rc,c[1].text_content().strip(),typ,int(value) if value.isdigit() else None])
    z=pd.DataFrame(data,columns='source corp_code rcept_no end share_type count'.split())
    put(z,'shares_raw')
    key=['corp_code','rcept_no','end']
    a=z[key].drop_duplicates()
    for tag,types in [('common',['보통주','보통주식']),('total',['합계'])]:
        x=z[z.share_type.isin(types)].dropna().drop_duplicates()
        a=a.merge(x[key+['count']].drop_duplicates(key,keep=False).rename(columns={'count':tag}),on=key,how='left',validate='1:1')
    print('DART stock',z.groupby('source').rcept_no.nunique().to_dict())
    put(a,'shares')
    return a
def market():
    return db.sql("select * from 'data/processed/krx.parquet' order by d,id").df()
def ksd(m):
    from collect import days
    ds=np.array(days())
    assert list(ds[(ds>=m.d.min())&(ds<=m.d.max())])==sorted(m.d.unique())
    data=[]
    files=sorted((RAW/'ksd').glob('*_10000.xml'))
    assert len(files)==11
    for f in files:
        root=et.parse(str(f)).getroot()
        entries=root.findall('.//result')
        assert len(entries)==int(root.get('result'))<10000
        for r in entries:data.append({c.tag:c.get('value') for c in r})
    a=pd.DataFrame(data)
    q=a.rename(columns={'SHOTN_ISIN':'id','KOR_SECN_NM':'event_name','RGT_STD_DT':'record','TH1_PAY_TERM_BEGIN_DT':'paid','CASH_ALOC_AMT':'cash','RGT_RSN_DTAIL_SORT_NM':'kind','STK_ALOC_RATIO':'stock_pct','SECN_DTAIL_KANM':'type','ISSUCO_CUSTNO':'issuer'})
    q=q[q.id.isin(m.id.unique())&q.type.eq('보통주')].copy()
    q['cash']=pd.to_numeric(q.cash,errors='coerce')
    q['stock_pct']=pd.to_numeric(q.stock_pct,errors='coerce')
    q['ex']=[ds[np.searchsorted(ds,d,side='right')-2] if ds[2]<=d<=ds[-1] else None for d in q.record]
    q=q.merge(m[['id','d','name','price','diff','shares']].rename(columns={'d':'ex'}),on=['id','ex'],how='left',validate='m:1')
    q['duplicate']=q.duplicated(['id','ex'],keep=False)
    q['cash_ok']=((q.kind=='현금배당')&(q.cash>0)&(q.paid.str.len()==8)&(q.paid>=q.record)&~q.duplicate)
    q['applicable']=q.price.notna()
    q['blocked']=~(q.cash_ok|q.kind.eq('무배당'))|(q.cash.gt(q.price*.5))
    schedule=[]
    for f in sorted((RAW/'schedule').glob('*.xml')):
        root=et.parse(str(f)).getroot()
        entries=root.findall('.//result')
        assert len(entries)==int(root.get('result'))
        for r in entries:schedule.append({c.tag:c.get('value') for c in r})
    s=pd.DataFrame(schedule).drop_duplicates([k for k in schedule[0] if k!='SCH_DTTM'])
    s['id']=s.SHOTN_CD_ISSUIN_NO+'0'
    s['ex']=s.DT_BEGIN_DT
    s['record']=s.RGT_STD_DT
    s=s[s.LIST_TPCD.eq('11')&s.id.isin(m.id.unique())&s.ex.between(m.d.min(),m.d.max())].copy()
    put(s,'schedule')
    cal=s[s.RGT_RACD.eq('103')].drop_duplicates(['id','record'],keep=False).set_index(['id','record']).ex
    q['official_ex']=cal.reindex(pd.MultiIndex.from_frame(q[['id','record']])).to_numpy()
    q['ex_match']=q.ex.eq(q.official_ex)
    q.loc[q.official_ex.notna()&~q.ex_match,'blocked']=True
    print('ex check',q[q.cash_ok&q.applicable].ex_match.value_counts().to_dict())
    put(q,'ksd_events')
    print('KSD',len(a),len(q),q.applicable.sum(),q[q.applicable].groupby('kind').agg(n=('id','size'),blocked=('blocked','sum'),cash=('cash_ok','sum')))
    return q
if __name__=='__main__':
    registry()
    stock()
    ksd(market())
