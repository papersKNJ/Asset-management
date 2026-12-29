from v3kind import *
from concurrent.futures import ThreadPoolExecutor
def getlist(y):
    a,b=f'{y}-01-01',f'{y}-12-31'
    no=1
    while True:
        s=kind(a,b,page=no,size=100,prefix='annual')
        rows=fromstring(s).xpath('//tbody/tr')
        count=int(rows[0][0].text_content().strip())+100*(no-1)
        if no==1:total=count
        assert count==total and len(rows)==min(100,total-100*(no-1))
        if no%10==1:print(y,no,total,flush=True)
        time.sleep(.5)
        if no*100>=total:return
        no+=1
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:list(pool.map(getlist,[2023,2022,2021,2020,2019,2018,2017,2016,2015]))
