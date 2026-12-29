from prepare import *
from signals import pca
from lxml.html import fromstring
import hashlib
def sources():
    records=[]
    for file in RAW.glob('*.jsonl'):
        for line in file.read_text('utf8').splitlines():
            r=json.loads(line)
            p=RAW/r['file']
            if 'sto/' in r['file']:use='KRX 일별 시세'
            elif 'ecos/' in r['file']:use='ECOS 금리, 거래일, 교차검증'
            elif 'gov/' in r['file'] or 'finance-lite' in r['file'] or 'dividend' in r['file'] or 'idx/' in r['file']:use='제외 • 구조 확인만'
            elif 'evidence' in r['file']:use='DART·KIND·삼성전자 사례 대조'
            elif 'dartlab' in r['file']:use='DART 재무·주식수, KIND 업종 보관본 및 대조'
            else:use='목록 점검 전용'
            assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
            records.append({**r,'use':use})
    x=pd.DataFrame(records)
    assert x.file.is_unique and not x.url.str.contains('dataguide|fnguide',case=False).any()
    assert set(x.file)=={p.relative_to(RAW).as_posix() for p in RAW.rglob('*') if p.is_file() and p.suffix!='.jsonl'}
    x.sort_values('file').to_csv('data_manifest.csv',index=False,encoding='utf-8-sig')
    print('verified',len(x))
def trace():
    m=db.sql("""select * from 'data/processed/krx.parquet' where
     (id='117930' and d between '20170217' and '20170308') or
     (id='009540' and d between '20230327' and '20230503') or
     (id='005930' and (d between '20180427' and '20180508' or d between '20240311' and '20240314')) or
     (id='097230' and (d between '20240321' and '20240325' or d between '20240522' and '20240524'))
     order by id,d""").df()
    save(m,'case_quotes')
    print(m[m.name.ne(m.name.shift())|m.d.isin(['20170306','20180430','20180504','20240523','20240312'])].to_string(index=False))
    r=(RAW/'evidence/fix.html').read_text('utf8')
    assert all(code in r for code in ['20240321002002','20240322001064','20240523000216'])
    assert '20240312000736' in (RAW/'evidence/normal.html').read_text('utf8')
    assert '6,566,976' in (RAW/'evidence/normal_check.html').read_text('utf8',errors='ignore')
    a=fromstring((RAW/'evidence/kind.html').read_bytes().decode('cp949','replace'))
    z=[[''.join(c.itertext()).strip() for c in row.xpath('./td')] for row in a.xpath('//tr')]
    k={v[2]:v[3] for v in z if len(v)>=4}
    q=db.read_parquet(str(RAW/'dartlab/metadata/corpListVintage/corpList_20261228.parquet')).df()
    q=q[q.시장구분=='유가']
    print('KIND',len(k),len(q),(q.종목코드.map(k)==q.업종).sum())
    print(db.sql("""select count(*) as n,count(distinct id) codes,count(distinct d) dates,
    count(*) filter(where volume=0) as halted_proxy,
    count(*) filter(where price<=0) zeros from 'data/processed/krx.parquet'""").fetchall())
    q=db.sql("""with a as (select id,d,name,lag(name) over(partition by id order by d) as prev from 'data/processed/krx.parquet')
    select * from a where prev!=name order by d""").df()
    save(q,'name_changes')
    print('name',len(q))
    a=pd.read_csv(OUT/'macro.csv').rename(columns={'short':'cd','long':'g10'})
    a.index=pd.PeriodIndex(a.pop('month'),freq='M')
    dif=pd.read_csv(OUT/'rate_diff_bp.csv')
    dif.index=pd.PeriodIndex(dif.pop('month'),freq='M')
    m=a.copy()
    m.loc[dif.index,dif.columns]+=dif/10000
    z=pca(a).merge(pca(m)[['month','H']],on='month',suffixes=['','_daily'])
    z=z[z.month<='2026-11']
    print('H mismatch',z.loc[z.H!=z.H_daily,'month'].tolist())
    save(z,'signal_check')
if __name__=='__main__':sources();trace()
