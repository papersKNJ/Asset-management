from sort7 import *
from get6 import base
url=base+'Index/DERIVATION/2026/20260102.json'
f=B/'20260102.json'
if not f.exists():
    b=urlopen(url,timeout=25).read()
    f.write_bytes(b)
    (B/'source.txt').write_text(url+'\n'+dt.datetime.now(dt.timezone.utc).isoformat()+'\n'+sha(b))
row=next(x for x in json.loads(f.read_bytes())['response']['body']['items']['item'] if x['idxNm']=='코스피 200 TR')
print(row['basDt'],row['clpr'],row['vs'])
close=float(row['clpr'])
assert abs(close-float(row['vs'])-797.55)<1e-7
save(B/'last_market.csv','date observed supplemental',[['2026-01-02',close/797.55-1,close/797.55-1]])
