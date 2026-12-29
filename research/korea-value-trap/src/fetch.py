from pathlib import Path
import json,os,sys,hashlib,time,datetime as dt,gzip
from urllib.request import urlopen,Request,build_opener,HTTPRedirectHandler
from urllib.parse import urlencode
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw'
class StopRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args): return None
def get(file,url,post=None):
    path=RAW/file
    if path.exists():return path.read_bytes()
    path.parent.mkdir(exist_ok=True,parents=True)
    headers={'User-Agent':'Mozilla/5.0'}
    secret=''
    if url.startswith('https://data-dbg.krx.co.kr/'):
        secret=os.environ['KRX_API_KEY']
        headers['AUTH_KEY']=secret
    if url.startswith('https://ecos.bok.or.kr/'):
        secret=os.environ['ECOS_API_KEY']
    req=Request(url.replace('{key}',secret),headers=headers,data=urlencode(post).encode() if post else None)
    try:
        with build_opener(StopRedirect()).open(req,timeout=35) as h: data=h.read()
        if secret and secret.encode() in data:raise ValueError()
        if file.endswith('.json'):
            j=json.loads(data)
            if 'RESULT' in j or 'respCode' in j:
                print(file,j.get('RESULT',{}).get('CODE',j.get('respCode')))
                raise ValueError()
        if file.endswith('.zip') and data[:2]!=b'PK': raise ValueError()
        with path.open('xb') as f:f.write(data)
        with (RAW/'sources.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(file=file,url=url,post=post,utc=dt.datetime.now(dt.timezone.utc).isoformat(),sha256=hashlib.sha256(data).hexdigest()))+'\n')
        return data
    except Exception as e:
        raise RuntimeError(file,type(e).__name__,getattr(e,'code',None)) from None
def krx(service,d):
    return json.loads(get(f"{service}/{d}.json",f"https://data-dbg.krx.co.kr/svc/apis/{service}?basDd={d}"))['OutBlock_1']
def ecos(method,query,file):
    data=json.loads(get('ecos/'+file+'.json','https://ecos.bok.or.kr/api/'+method+'/{key}/json/kr/'+query))[method]
    assert int(data['list_total_count'])==len(data['row'])
    return data['row']
if __name__=='__main__':
    for s in ['sto/stk_bydd_trd','sto/stk_isu_base_info','idx/kospi_dd_trd']:
        try:
            a=krx(s,'20241227')
            print(s,len(a),a[:1],[r['IDX_NM'] for r in a if '총수익' in r.get('IDX_NM','')])
        except Exception as e: print(e)
    for t in ['721Y001','817Y002']:
        try:
            a=ecos('StatisticItemList','1/1000/'+t,t)
            print(t,[(r['ITEM_CODE'],r['ITEM_NAME'],r['CYCLE'],r['START_TIME'],r['END_TIME']) for r in a if r['CYCLE'] in ['M','D'] and any(y in r['ITEM_NAME'] for y in ('3년','10년','91일'))])
        except Exception as e:print(e)
    print(len(get('dart/list.html','https://opendart.fss.or.kr/disclosureinfo/fnltt/dwld/main.do')))
