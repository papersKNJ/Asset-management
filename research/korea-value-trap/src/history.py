from mirror import fetch,duckdb,RAW
from concurrent.futures import ThreadPoolExecutor
import json,time,threading
s=set()
for f in (RAW/'sto/stk_bydd_trd').glob('*.json'):
    if '201601'<=f.stem[:6]<='202112' and f.stem[-2:]>'24':
        s.update(x['ISU_CD'] for x in json.loads(f.read_bytes())['OutBlock_1'])
q="""select distinct stockCode from 'data/raw/dartlab/dart/scan/report/stockTotal.parquet'
where year<='2021' and stockCode is not null"""
ids=sorted(s & {x[0] for x in duckdb.sql(q).fetchall()})
print(len(ids))
stop=threading.Event()
def download(code):
    if stop.is_set():return
    try:fetch('dart/finance/'+code+'.parquet')
    except Exception as e:
        print(code,type(e).__name__,getattr(e,'code',''))
        if getattr(e,'code',0) in (401,403,429):stop.set()
    time.sleep(.6)
with ThreadPoolExecutor(5) as p:list(p.map(download,ids))
