from v3source import *
from schedule import lookup
def targets():
    old=read(OLD/'exits.csv')
    z=[]
    for code in ['210','206','211']:
        x=schedule(code)
        x['id']=x.SHOTN_CD_ISSUIN_NO+'0'
        z.append(x.merge(old,on='id'))
    return pd.concat(z,ignore_index=True)
def download():
    for r in targets().itertuples():
        co,ty,d=r.ISSUCO_CUSTNO,r.RGT_RACD,r.RGT_STD_DT
        file=f'events/{r.id}_{d}_{ty}.xml'
        b=lookup('issuDetailsList7',dict(ISSUCO_CUSTNO=co,RGT_STD_DT=d,RGT_RACD=ty),file)
        print(r.id,ty,len(b),flush=True)
        time.sleep(.55)
if __name__=='__main__':download()
