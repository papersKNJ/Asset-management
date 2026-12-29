from ksd import *
def sched(ty,start,end,mode='01',issuer=''):
    fields=dict(DT_TPCD=mode,FROMDATE=start,TODATE=end,ISSUCO_CUSTNO=issuer,LIST_TPCD='',RGT_RACD=ty)
    return lookup('termByImptSkedulList',fields,f'schedule/{ty}_{mode}_{start}_{end}_{issuer}.xml')
def lookup(action,fields,file):
    root=et.Element('reqParam',action=action,task='ksd.safe.bip.cnts.Company.process.EntrSkedulPTask')
    for k,v in fields.items():et.SubElement(root,k,value=v)
    return fetch(file,'https://seibro.or.kr/websquare/engine/proworks/callServletService.jsp',et.tostring(root),{'Content-Type':'application/xml;charset=UTF-8','Referer':'https://seibro.or.kr/websquare/control.jsp?w2xPath=/IPORTAL/user/company/BIP_CNTS01040V.xml','User-Agent':'Mozilla/5.0'})
if __name__=='__main__':
    for typ,mode in [('102','03'),('201','01'),('103','03')]:
        b=sched(typ,'20250101','20251231',mode)
        print(typ,len(b),b.decode('utf8','replace')[:640])
    for no in [25,26,27,28,29,32]:
        name=f'BIP_CNTS010{no}V.xml'
        b=fetch(name,'https://seibro.or.kr/IPORTAL/user/company/'+name)
        print(name,len(b))
