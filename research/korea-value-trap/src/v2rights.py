from v2data import *
from schedule import lookup
def get():
    s=read(OUT/'schedule.csv')
    s['month']=s.ex.str[:4]+'-'+s.ex.str[4:6]
    x=read(OUT/'panel.csv')
    t=s[s.RGT_RACD.eq(102)].merge(x[x.w.gt(0)][['month','id']].drop_duplicates())
    for co,d in [('10221','20260911'),('1416','20260918'),('1217','20260807')]:
        for act in ['faceDiviMergBasicInfoListEL1','issuDetailsList3','payDetailsList2']:
            lookup(act,dict(ISSUCO_CUSTNO=co,RGT_STD_DT=d,RGT_RACD='202'),f'reverse/{co}_{act}.xml')
    for co,d in [('914','20261021')]+[(str(i.ISSUCO_CUSTNO),i.record) for i in t.itertuples()]:
        b=lookup('issuDetailsList1',dict(ISSUCO_CUSTNO=co,RGT_STD_DT=d,RGT_RACD='102'),f'bonus/{co}_{d}.xml')
        print(co,d,len(b),flush=True)
        time.sleep(.5)
if __name__=='__main__':get()
