import json,time,sys
from collect import days
from fetch import get,RAW
def sector(d):
    return json.loads(get(f'sector/{d}.json','https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd',dict(bld='dbms/MDC/STAT/standard/MDCSTAT03901',locale='ko_KR',mktId='STK',trdDd=d,money='1',csvxls_isNo='false')))
if __name__=='__main__':
    ds=days()
    cutoff=[d for i,d in enumerate(ds[:-2]) if d[:6]==ds[i+1][:6]!=ds[i+2][:6] and '201701'<=d[:6]<='202611']
    for d in cutoff[::-1]:
        a=sector(d)
        print(d,a.keys(),str(a)[:215])
        if not any(isinstance(v,list) and len(v)>400 for v in a.values()):break
        time.sleep(.45)
