from v2data import *
import v2fetch
OLD=OUT
WORK=ROOT/'runs'/'extension'
INPUT=WORK/'raw'
OUT=WORK/'tables'
for folder in (INPUT,OUT):folder.mkdir(exist_ok=True,parents=True)
v2fetch.RAW=INPUT
def put(df,name):
    df.to_csv(OUT/(name+'.csv'),encoding='utf-8-sig',index=False)
def daily(d):
    rel='dart/allFilings/'+d+'.parquet'
    hf(rel)
    return INPUT/'hf'/rel
def schedule(ty,mode='01',a='20160101',b='20261228'):
    from schedule import sched
    root=et.fromstring(sched(ty,a,b,mode))
    return pd.DataFrame([{c.tag:c.get('value') for c in r} for r in root.findall('.//result')])
if __name__=='__main__':
    for t in ['210','206','211']:
        try:
            r=schedule(t)
            print(t,len(r),r.LIST_TPCD.value_counts().to_dict())
            print(r[r.ISSUCO_NM.str.contains('세아특수강|신세계푸드|현대홈쇼핑')][['ISSUCO_NM','ISSUCO_CUSTNO','RGT_STD_DT']])
        except Exception as e:print(str(e)[:90])
    for d in ['20240320','20180330','20260814']:
        try:
            z=db.read_parquet(str(daily(d)))
            print(d,z.columns,z.shape,z.filter("regexp_matches(report_nm,'사업보고서|분기보고서|반기보고서')").shape)
        except Exception as e:print(str(e)[:95])
