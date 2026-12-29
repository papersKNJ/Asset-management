from schedule import sched
from lxml import etree as et
import time
for typ in ['103','101','102','201','202','205','206']:
    for yr in (range(2026,2015,-1) if typ=='103' else [2017]):
        try:
            end='20261228' if yr==2026 or typ!='103' else f'{yr}1231'
            b=sched(typ,f'{yr}0101',end,'03' if typ[0]=='1' else '01')
            e=et.fromstring(b)
            print(typ,yr,e.get('result'),len(e.findall('.//result')),flush=True)
            time.sleep(.5)
        except Exception as e:print(typ,yr,str(e)[:100],flush=True)
