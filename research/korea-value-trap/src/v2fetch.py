from pathlib import Path
import urllib.request as u, urllib.parse as p,json,sys,hashlib,time,datetime as dt
from mirror import ROOT,REV
DIR=ROOT/'runs'/'recovery'
RAW=DIR/'raw'
OUT=DIR/'tables'
for d in (RAW,OUT):d.mkdir(exist_ok=True,parents=True)
def fetch(file,url,post=None,headers=None):
    f=RAW/file
    if f.exists():return f.read_bytes()
    assert url.startswith(('https://dart.fss.or.kr/','https://kind.krx.co.kr/','https://opendart.fss.or.kr/','https://www.samsung.com/','https://seibro.or.kr/','https://huggingface.co/','https://www.seibro.or.kr/','https://data.krx.co.kr/','https://www.krx.co.kr/','https://www.ksd.or.kr/'))
    req=u.Request(url,data=p.urlencode(post).encode() if isinstance(post,dict) else post,headers=headers or {'User-Agent':'Mozilla/5.0'})
    with u.urlopen(req,timeout=75) as r:b=r.read()
    if not b or (file.endswith('.parquet') and b[:4]!=b'PAR1'):raise ValueError(file)
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.open('xb') as h:h.write(b)
    meta=dict(url=url,post=post.decode() if isinstance(post,bytes) else post,file=file,utc=dt.datetime.now(dt.timezone.utc).isoformat(),sha256=hashlib.sha256(b).hexdigest())
    f.with_suffix(f.suffix+'.source').write_text(json.dumps(meta,ensure_ascii=False),'utf8')
    return b
def hf(rel):
    return fetch('hf/'+rel,'https://huggingface.co/datasets/eddmpython/dartlab-data/resolve/'+REV+'/'+rel)
if __name__=='__main__':
    for f,url in {'kind':'https://kind.krx.co.kr/disclosureinfo/dividendinfo.do?method=searchDividendInfoMain','biz':'https://opendart.fss.or.kr/disclosureinfo/biz/main.do','seibro':'https://seibro.or.kr/websquare/control.jsp?w2xPath=/IPORTAL/user/company/BIP_CNTS01041V.xml','ex':'https://seibro.or.kr/websquare/websquare.html?w2xPath=/IPORTAL/user/company/BIP_CNTS01041V.xml','dart':'https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20260318001455','krx':'https://kind.krx.co.kr/disclosure/todaydisclosure.do?method=searchTodayDisclosureMain'}.items():
        try:print(f,len(fetch(f+'.html',url)))
        except Exception as e: print(f,str(e)[:90])
    for sub in ['dart/scan/sharesOutstanding','dart/allFilings/byCode/00_recent','dart/report/024720','dart/scan/report/auditOpinion','dart/scan/docsIndex']:
        try:print(sub,len(hf(sub+'.parquet')))
        except Exception as e:print(str(e)[:90])
