from v2fetch import *
from lxml import etree as et
def query(a,b,end=10000,action='divStatInfoPList'):
    root=et.Element('reqParam',action=action,task='ksd.safe.bip.cnts.Company.process.EntrFnafInfoPTask')
    fields=dict(RGT_STD_DT_FROM=a,RGT_STD_DT_TO=b,ISSUCO_CUSTNO='',KOR_SECN_NM='',SECN_KACD='',RGT_RSN_DTAIL_SORT_CD='',LIST_TPCD='',START_PAGE='1',END_PAGE=str(end))
    for k,v in fields.items():et.SubElement(root,k,value=v)
    return fetch(f'ksd/{action}_{a}_{b}_{end}.xml','https://seibro.or.kr/websquare/engine/proworks/callServletService.jsp',et.tostring(root),{'Content-Type':'application/xml;charset=UTF-8','Referer':'https://seibro.or.kr/websquare/control.jsp?w2xPath=/IPORTAL/user/company/BIP_CNTS01041V.xml','User-Agent':'Mozilla/5.0'})
if __name__=='__main__':
    if 'probe' in sys.argv:
        print(query('20260101','20261130',15).decode('utf8','replace')[:1250])
    if 'all' in sys.argv:
        for y in range(2026,2015,-1):
            a,b=f'{y}0101',f'{y}1231' if y!=2026 else '20261228'
            data=query(a,b)
            tree=et.fromstring(data)
            n=len(tree.findall('.//result'))
            print(y,n,len(data),tree.attrib)
            if not n:break
            time.sleep(.45)
