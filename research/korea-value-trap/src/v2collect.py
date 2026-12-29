import re
from v2fetch import *
from lxml.html import fromstring
from concurrent.futures import ThreadPoolExecutor
def stock(y,q):
    page=1
    while True:
        form=dict(pageIndex=page,pageSize=10,pageUnit=10,recordCountPerPage=500,sortStdr='crp',sortOrdr='asc',textCrpCik='',textCrpNm='',selectYear=y,reportCode=[0,11013,11012,11014,11011][q],corpType='P',gubun='LA')
        b=fetch(f'stock/{y}_{q}_{page}.html','https://opendart.fss.or.kr/disclosureinfo/biz/list.do',form)
        info=re.search(r'\[(\d+)/(\d+)\] \[총 ([,\d]+)건\]',b.decode('utf8'))
        assert info and int(info[1])==page
        if page==1:print(y,q,info.groups())
        if int(info[2])==page:return
        page+=1
        time.sleep(.38)
def view(no):
    try:
        main=fetch(f'dividend/{no}.html','https://dart.fss.or.kr/dsaf001/main.do?rcpNo='+no).decode('utf8')
        k=re.search(r'viewDoc\("'+no+r'",\s*"(\d+)",\s*"0",\s*"0",\s*"0",\s*"HTML"',main)
        if not k:return no,'not_html'
        time.sleep(.28)
        b=fetch(f'cash/{no}.html',f'https://dart.fss.or.kr/report/viewer.do?rcpNo={no}&dcmNo={k[1]}&eleId=0&offset=0&length=0&dtd=HTML')
        if len(b)<1000:return no,'small'
        time.sleep(.35)
        return no,'ok'
    except Exception as e:return no,str(e)[:60]
def download(nos):
    todo=[n for n in dict.fromkeys(nos) if not (RAW/f'cash/{n}.html').exists()]
    print('request count',len(todo))
    with ThreadPoolExecutor(3) as pool:
        for start in range(0,len(todo),24):
            xx=list(pool.map(view,todo[start:start+24]))
            issues=[x for x in xx if x[1]!='ok']
            if start%120==0 or issues:print(start,issues[:3])
            if len(issues)>5 or any('429' in s for n,s in issues):break
if __name__=='__main__':
    if 'shares' in sys.argv:
        print(view('20261029800101'))
        for y,q in [(2025,4),(2026,3),(2026,2),(2026,1),(2025,3),(2025,2),(2025,1),(2024,4),(2024,2)]:stock(y,q)
