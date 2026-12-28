from get6 import *
from tiger import URL,parse
if __name__=='__main__':
    ends={r['date'][:7]:r['date'] for r in read(ROOT/'data/processed/R001/ks200_price.csv') if '2008-12'<=r['date']<'2010-02'}
    for d in ends.values():
        key=d.replace('-','')
        b=fetch('warm'+key+'.html',URL+key)
        try:print(d,len(parse(b)),flush=True)
        except Exception:print(d,'empty')
