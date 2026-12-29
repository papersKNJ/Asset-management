"""Download official ECOS metadata and monthly series. Credentials stay in fetch.get."""
import sys, time, json
from concurrent.futures import ThreadPoolExecutor
from fetch import ecos, RAW, ROOT
tables='161Y006 104Y016 731Y004 403Y002 403Y005 404Y014 901Y009 901Y026 901Y025 901Y100 901Y066 901Y067 511Y002 901Y073 901Y033 721Y001'.split()
def fetch_series(row):
    if isinstance(row,str):
        method='StatisticItemList'
        args='1/10000/'+row
        name=row
    else:
        method='StatisticSearch'
        args='1/5000/'+row['stat']+'/M/199901/202611/'+row['item']
        name='m_'+row['name']
    for i in range(3):
        try:
            rows=ecos(method,args,'wide/'+name)
            print(name,len(rows),flush=True)
            return
        except (RuntimeError,AssertionError) as e:
            print(name,str(e)[:90],flush=True)
            time.sleep(1+i)
    raise RuntimeError(name)
if __name__=='__main__':
    ecos('StatisticTableList','1/10000','wide/tables')
    requests=tables if sys.argv[1]=='meta' else json.loads((ROOT/'runs/macro23/series.json').read_text('utf8'))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch_series,requests))
