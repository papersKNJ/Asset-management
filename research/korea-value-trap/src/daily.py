"""Fill missing non-month-end sessions from the same authorized quotation API."""
from collect import days
from fetch import RAW
import http.client as hc,os,gzip,json,time,hashlib,datetime as dt,threading
from concurrent.futures import ThreadPoolExecutor
lock=threading.Lock()
def fill(seq):
    conn=hc.HTTPSConnection('data-dbg.krx.co.kr',timeout=25)
    key=os.environ['KRX_API_KEY']
    for i,d in enumerate(seq):
        f='sto/stk_bydd_trd/'+d+'.json'
        if (RAW/f).exists():continue
        path='/svc/apis/sto/stk_bydd_trd?basDd='+d
        try:
            conn.request('GET',path,headers={'AUTH_KEY':key,'Accept-Encoding':'gzip'})
            r=conn.getresponse()
            if r.status!=200:
                print(d,r.status)
                return
            b=r.read()
            if r.getheader('Content-Encoding')=='gzip':b=gzip.decompress(b)
            a=json.loads(b)['OutBlock_1']
            assert a and all(x['BAS_DD']==d for x in a) and key.encode() not in b
            with lock:
                if not (RAW/f).exists():
                    with (RAW/f).open('xb') as out:out.write(b)
                    with (RAW/'sessions.jsonl').open('a',encoding='utf8') as out:out.write(json.dumps(dict(file=f,url='https://data-dbg.krx.co.kr'+path,utc=dt.datetime.now(dt.timezone.utc).isoformat(),sha256=hashlib.sha256(b).hexdigest()))+'\n')
            if i%100==0:print(i,d,len(a),r.getheader('Content-Encoding'))
        except (hc.HTTPException,OSError) as e:
            print(d,type(e).__name__)
            conn.close()
        time.sleep(.25)
    conn.close()
if __name__=='__main__':
    ds=days()
    dates=[d for i,d in enumerate(ds[:-2]) if '20151001'<=d<'20261201' and d[:6]==ds[i+2][:6]]
    priority=[d for d in dates if d[:6] in ('201702','201703','201804','201805','202303','202304','202305','202306','202307') or d>='20260801']
    all_ds=list(dict.fromkeys(priority+dates))
    with ThreadPoolExecutor(4) as pool:list(pool.map(fill,[all_ds[i::4] for i in range(4)]))
