from fetch import ecos,get,krx,RAW
import time,sys,json
if 'base' in sys.argv:
    for x,key in dict(cd='2010000',g3='5020000',g10='5050000',aa='7020000').items():
        r=ecos('StatisticSearch',f'1/1000/721Y001/M/199501/202611/{key}',x)
        print(x,len(r),r[0],r[-1]['DATA_VALUE'])
    for yr in [2010,2020]:
        r=ecos('StatisticSearch',f'1/5000/802Y001/D/{yr}0101/{min(20261228,(yr+9)*10000+1231)}/0088000','days'+str(yr))
        print(len(r),r[0],r[-1]['TIME'])
    print(len(get('dart/items.html','https://opendart.fss.or.kr/disclosureinfo/fnltt/dwld/list.do')))
    # KOSPI price index and total return index require separate validation.
def days():
    return sorted(i['TIME'] for file in RAW.glob('ecos/days*.json') for i in json.loads(file.read_bytes())['StatisticSearch']['row'] if float(i['DATA_VALUE'] or 0)>0)
if 'stock' in sys.argv:
    ds=days()
    ends=[d for d,n in zip(ds,ds[1:]) if d[:6]!=n[:6]]
    priority=[d for d in ds if '20151001'<=d<'20261201']
    ordered=list(dict.fromkeys([d for d in reversed(priority) if d in ends or ds[ds.index(d)+1] in ends]+priority[::-1]))
    errors=0
    for i,d in enumerate(ordered):
        if (RAW/f'sto/stk_bydd_trd/{d}.json').exists():continue
        try:
            a=krx('sto/stk_bydd_trd',d)
            assert a and all(r['BAS_DD']==d for r in a)
            if i%100==0:print(i,len(ordered),d,len(a))
            errors=0
        except Exception as e:
            print('issue',d,e)
            errors+=1
            if errors>=3:break
            time.sleep(2)
        time.sleep(.13)
