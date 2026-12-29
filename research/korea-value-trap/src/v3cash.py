from v3exit import *
from collect import days
def cash_targets():
    for f in sorted((INPUT/'events').glob('*.xml')):
        r=et.parse(str(f)).find('.//result')
        if r is None or r.find('STK_FIX_RATIO').get('value')!='0':continue
        code=f.name[:6]
        eff=r.find('ISSU_DT').get('value') or f.name[7:15]
        yield code,f.name[7:15],eff
if __name__=='__main__':
    ds=days()
    for code,record,eff in cash_targets():
        for d in sorted(set([eff,ds[np.searchsorted(ds,record,side='right')]])):
            if d not in ds:continue
            try:
                r=db.read_parquet(str(daily(d)))
                print(code,d,r.filter(f"stock_code='{code}' and regexp_matches(report_nm,'주식교환|포괄적교환|종료보고')").project('rcept_no,trim(report_nm),length(content_raw)').fetchall(),flush=True)
                time.sleep(.6)
            except Exception as e:print(str(e)[:75])
