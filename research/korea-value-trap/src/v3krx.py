from v3source import *
import http.cookiejar
ref='https://data.krx.co.kr/contents/MDC/MDI/mdiLoader/index.cmd?menuId=MDC0201020506'
op=u.build_opener(u.HTTPCookieProcessor(http.cookiejar.CookieJar()))
op.addheaders=[('User-Agent','Mozilla/5.0'),('Referer',ref)]
def request(name,path,args):
    target=INPUT/name
    if target.exists():return json.loads(target.read_bytes())
    url='https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd'
    args=dict(bld='dbms/MDC/STAT/'+path,locale='ko_KR',**args)
    b=op.open(url,p.urlencode(args).encode(),timeout=40).read()
    obj=json.loads(b)
    assert any(isinstance(a,list) and a for a in obj.values()),str(obj)[:100]
    target.parent.mkdir(exist_ok=True,parents=True)
    target.write_bytes(b)
    target.with_suffix('.json.source').write_text(json.dumps(dict(url=url,post=args,file=name,utc=dt.datetime.now(dt.timezone.utc).isoformat(),sha256=hashlib.sha256(b).hexdigest()),ensure_ascii=False),'utf8')
    time.sleep(.52)
    return obj
def sector(d):
    return request('sector/'+d+'.json','standard/MDCSTAT03901',dict(mktId='STK',trdDd=d,money='1',csvxls_isNo='false'))['block1']
if __name__=='__main__':
    op.open(ref,timeout=30).read()
    for i,d in enumerate(sorted(read(OLD/'coverage.csv').cutoff.unique())):
        z=sector(d)
        assert len(z)>500
        if i%12==0:print(i,d,len(z),z[0],flush=True)
