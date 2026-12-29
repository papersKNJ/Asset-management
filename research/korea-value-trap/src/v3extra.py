from v3rights import *
def gather():
    for d in ['20250312','20200414','20260724']:
        daily(d)
        time.sleep(.5)
    t=schedule('207')
    t['id']=t.SHOTN_CD_ISSUIN_NO+'0'
    a=universe()
    z=a[a.id.eq('004920')&a.code.eq('202')&a.d.str.startswith('2026')]
    for r in z.itertuples():
        lookup('issuDetailsList3',dict(ISSUCO_CUSTNO=r.issuer,RGT_STD_DT=r.record,RGT_RACD=r.code),f'rights/{r.id}_{r.code}_{r.record}_issuDetailsList3.xml')
    for r in t[t.id.isin(['003030','005440','010060','001230','025000'])].itertuples():
        co,d=r.ISSUCO_CUSTNO,r.RGT_STD_DT
        b=lookup('issuDetailsList7',dict(ISSUCO_CUSTNO=co,RGT_STD_DT=d,RGT_RACD='207'),f'spin/{r.id}_{d}.xml')
        print(r.id,d,len(b),flush=True)
        time.sleep(.5)
if __name__=='__main__':gather()
