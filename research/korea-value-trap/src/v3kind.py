from v3source import *
def kind(a,b,page=1,size=300,types='0501|0502|0503|',prefix='kind'):
    form=dict(method='searchDetailsSub',currentPageSize=size,pageIndex=page,orderMode='0',orderStat='D',forward='details_sub',marketType='1',fromDate=a,toDate=b,disclosureType05=types,pDisclosureType05=types)
    html=fromstring((RAW/'kind_search.html').read_text('utf8'))
    fields={f.get('name'):'' for f in html.xpath('//form[@id="searchForm"]//input[@name and @type!="checkbox"]|//form[@id="searchForm"]//select[@name]')}
    fields.update(form)
    return fetch(f'{prefix}/{a}_{b}_{page}.html','https://kind.krx.co.kr/disclosure/details.do',fields,{'User-Agent':'Mozilla/5.0','X-Requested-With':'XMLHttpRequest','Referer':'https://kind.krx.co.kr/disclosure/details.do?method=searchDetailsMain'}).decode('utf8','replace')
if __name__=='__main__':
    s=kind('2024-01-01','2024-12-31')
    rows=fromstring(s).xpath('//tbody/tr')
    print(len(s),len(rows),re.sub(r'\s+',' ',fromstring(s).text_content())[:210])
    print(et.tostring(rows[0],encoding='unicode')[:830] if rows else s[:145])
    print([l.strip()[:148] for l in s.splitlines() if '총' in l or 'totalCount' in l][-4:])
