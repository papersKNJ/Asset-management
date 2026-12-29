from v4base import *
PRE=OUT
R4=INPUT
LONG=WORK/'long'
WORK=ROOT/'runs'/'execution'
INPUT=WORK/'raw'
OUT=WORK/'tables'
for f in (OUT,INPUT):f.mkdir(exist_ok=True,parents=True)
v2fetch.RAW=INPUT
def put(df,name):df.to_csv(OUT/(name+'.csv'),index=False,encoding='utf-8-sig')
def tab(name,base=OUT,**kw):return read(base/(name+'.csv'),**kw)
def kindlist(co,a,b,word=''):
    fields={f.get('name'):'' for f in fromstring((RAW/'kind_search.html').read_text('utf8')).xpath('//form[@id="searchForm"]//input[@name and @type!="checkbox"]|//form[@id="searchForm"]//select[@name]')}
    fields.update(dict(method='searchDetailsSub',currentPageSize=100,pageIndex=1,orderMode='0',orderStat='D',forward='details_sub',marketType='1',fromDate=a,toDate=b,repIsuSrtCd=co,searchCorpName=word or co,searchCodeType='number'))
    url='https://kind.krx.co.kr/disclosure/details.do'
    return fetch(f'lists/{co}_{a}_{b}.html',url,fields,{'User-Agent':'Mozilla/5.0','X-Requested-With':'XMLHttpRequest','Referer':url+'?method=searchDetailsMain'}).decode('utf8')
def entries(html):
    for r in fromstring(html).xpath('//tbody/tr'):
        a=r.xpath('./td')
        if len(a)<4:continue
        match=re.search(r"'(\d{14})'",a[3].xpath('.//a/@onclick')[0])
        if match:yield [a[1].text_content().strip()[:10],a[2].text_content().strip(),match[1],''.join(a[3].text_content().split())]
def report(no):
    no=str(no)
    file='reports/'+no
    html=fetch(file+'.html','https://kind.krx.co.kr/common/disclsviewer.do?method=search&acptno='+no).decode('utf8')
    opts=fromstring(html).xpath('//option[@selected and contains(@value,"|")]')
    if not opts:return
    key=opts[0].get('value').split('|')[0]
    time.sleep(.4)
    path=fetch(file+'.path','https://kind.krx.co.kr/common/disclsviewer.do?method=searchContents&docNo='+key).decode('utf8')
    link=re.search(r"setPath\('[^']*','(https://kind\.krx\.co\.kr/external/[^']+\.htm)'",path)
    if not link or key not in link[1] or no[8:] not in link[1]:return
    time.sleep(.4)
    return len(fetch(file+'.htm',link[1]))
