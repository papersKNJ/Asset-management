from get6 import *
def collect():
    paths={x['path'] for x in json.loads((RAW/'history/tree.json').read_bytes())['tree']}
    dates=set()
    for r in read(A/'market.csv'):
        d=r['date'].replace('-','')
        if '2020'<=d<'2026' and (not r['archive_mode'] or r['variants']=='2' or d[4:] in ('0102','1230','1229','1228','0628','0927')):dates.add(d)
    rows=[]
    for d in sorted(dates):
        path=f'Index/DERIVATION/{d[:4]}/{d}.json'
        if path not in paths:continue
        b=fetch('idx'+d+'.json',base+path)
        part=json.loads(b)['response']['body']['items']['item']
        for x in part:
            if x['idxNm']=='코스피 200 TR':
                assert x['basDt']==d
                rows.append([dt.date.fromisoformat(d),x['clpr'],x['vs']])
    save(B/'direct.csv','date tr_close change',rows)
    print(len(dates),len(rows))
if __name__=='__main__':collect()
