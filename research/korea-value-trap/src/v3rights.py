from v3source import *
from schedule import lookup
def universe():
    chunks=[]
    for f in sorted((RAW/'schedule').glob('*.xml')):
        if '_20250101_' in f.name and not f.name.startswith('103_'):continue
        a=et.parse(str(f))
        chunks.extend({c.tag:c.get('value') for c in r} for r in a.findall('.//result'))
    s=pd.DataFrame(chunks)
    s['id']=s.SHOTN_CD_ISSUIN_NO+'0'
    s=s.rename(columns=dict(DT_BEGIN_DT='d',RGT_RACD='code',RGT_STD_DT='record',ISSUCO_CUSTNO='issuer',RGT_RACD_NM_DETAIL='detail'))
    s=s[['id','d','code','record','issuer','detail','LIST_TPCD']].drop_duplicates()
    ids=set(read(OUT/'sector_history.csv').id)
    return s[s.id.isin(ids)].copy()
def download():
    s=universe()
    h=read(OUT/'panel.csv').query('w>0')[['month','id']].drop_duplicates()
    for e in s[~s.code.isin(['103','206'])].itertuples():
        dt0=pd.Timestamp(e.d)
        if not ((h.id==e.id)&(h.month>=(dt0-pd.Timedelta(days=4)).strftime('%Y-%m'))&(h.month<=(dt0+pd.Timedelta(days=65)).strftime('%Y-%m'))).any():continue
        acts={'101':['issuDetailsList','newstkWarntDocIssuDetailsViewEL1'],'102':['issuDetailsList1'],'201':['issuDetailsList3'],'202':['issuDetailsList3'],'205':['issuDetailsList6','payDetailsList3']}[e.code]
        for act in acts:
            name=f'rights/{e.id}_{e.code}_{e.record}_{act}.xml'
            if (INPUT/name).exists():continue
            b=lookup(act,dict(ISSUCO_CUSTNO=e.issuer,RGT_STD_DT=e.record,RGT_RACD=e.code),name)
            print(e.id,e.code,e.d,len(b),flush=True)
            time.sleep(.5)
if __name__=='__main__':download()
