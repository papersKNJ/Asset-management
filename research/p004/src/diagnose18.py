"""Post-estimation attribution, including short benchmark positions. No new tests."""
from sort18 import *
def run():
    w=pd.read_csv(D/'overlay.csv',dtype={'ticker':str,'sector':str})
    names=pd.read_csv(S/'R004/month_end.csv',dtype={'ticker':str})[['d','ticker','nm']].rename(columns={'d':'signal'})
    z=w.merge(panel()[['signal','ticker','observed','entry','beta','ret','supplemental_premium']],on=['signal','ticker'],validate='1:1')
    z=z.merge(names,on=['signal','ticker'],how='left',validate='1:1')
    assert len(z)==len(w)
    z['weight']=z.M5D5-z.M5D1-z.M1D5+z.M1D1
    z['raw']=z.weight*z.ret*10000
    z['hedged']=z.raw-z.weight*z.beta*z.supplemental_premium*10000
    z[['signal','entry','ticker','nm','sector','weight','ret','raw','hedged']].to_csv(D/'contributions.csv',index=False)
    rows=[]
    for tag,g in [('observed',z[z.observed]),('supplemental',z)]:
        for period,h in [('2025',g[g.entry>='2025']),('ex2025',g[g.entry<'2025']),('all',g)]:
            a=h.groupby('ticker')
            val=a[['raw','hedged']].sum()/h.signal.nunique()
            val['months']=a.size()
            val['name']=a.nm.last()
            val['tag']=tag;val['period']=period
            rows.append(val.reset_index())
    pd.concat(rows).to_csv(R/'stocks.csv',index=False)
if __name__=='__main__':run()
