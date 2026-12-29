from v2collect import *
def registry(y,ty):
    page=1
    while True:
        form=dict(currentPage=page,maxResults=100,maxLinks=10,sort='date',series='desc',textCrpCik='',keyword='',businessCode='all',option='corp',startDate=f'{y}0101',endDate=f'{y}1228' if y==2026 else f'{y}1231',corporationType='P',publicType=ty)
        for attempt in range(4):
            try:
                b=fetch(f'registry/{y}_{ty}_{page}.html','https://dart.fss.or.kr/dsab007/detailSearch.ax',form)
                break
            except (ConnectionError,TimeoutError) as e:
                if attempt==3:raise
                print(y,ty,page,type(e).__name__)
                time.sleep(8*2**attempt)
        info=re.search(r'\[(\d+)/(\d+)\] \[총 ([,\d]+)건\]',b.decode('utf8'))
        assert info and int(info[1])==page,(y,ty,page)
        if page==1:print(y,ty,info.groups())
        if int(info[2])==page:return
        page+=1
        time.sleep(.39)
if __name__=='__main__':
    for y in range(2026,2015,-1):
        with ThreadPoolExecutor(2) as pool:list(pool.map(lambda t:registry(y,t),['A003','A001','A002']))
