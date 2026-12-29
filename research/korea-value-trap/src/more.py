from mirror import fetch,REV
from fetch import get
from collect import days
from urllib.request import urlopen
import json,re,time
base='https://huggingface.co/api/datasets/eddmpython/dartlab-data/tree/'+REV+'/metadata/corpListVintage?limit=300'
vs=[x['path'] for x in json.load(urlopen(base))]
ds=days()
for m in range(7,12):
    cut=[d for d in ds if d[:6]=='2026%02d'%m][-2]
    rel=max(f for f in vs if f[-16:-8]<cut)
    print(rel,fetch(rel))
for part in ['20240321002002','20240322001064']:
    get('evidence/'+part+'.html','https://dart.fss.or.kr/dsaf001/main.do?rcpNo='+part)
get('evidence/revised.html','https://dart.fss.or.kr/report/viewer.do?rcpNo=20240523000216&dcmNo=9958985&eleId=1&offset=1012&length=30865&dtd=dart4.xsd')
