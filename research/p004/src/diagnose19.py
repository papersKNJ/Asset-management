"""Post-estimation diagnostics. Ex-post scale matching and gross side attribution."""
from momentum19 import *
def run():
    a=pd.read_csv(D/'comparisons.csv')
    rows=[]
    for tag in tags:
        z,cal,p,codes=inputs(tag)
        orders=pd.read_csv(D/f'{tag}_orders.csv',dtype={'ticker':str})
        assert z.ticker.tolist()==orders.ticker.tolist() and z.signal.tolist()==orders.signal.tolist()
        market=np.r_[1,cal.market.cumprod()];cash=np.r_[1,cal.cash.cumprod()]
        i=z.month.values
        for h in horizons:
            age=np.minimum(h,len(cal)-i)
            exit_value=p['value'][np.arange(len(z)),age]
            hedge=-z.beta.values*(market[i+age]/market[i]-cash[i+age]/cash[i])
            for target in targets:
                x=(exit_value-1+(hedge if target=='hedged' else 0))*1e4/len(cal)/h
                for style in ['ew','vw','cap20','tilt']:
                    g=a[(a.tag==tag)&(a.h==h)&(a['style']==style)&(a.target==target)]
                    ratio=g.net_mom.std()/g.net_high.std()
                    diff=orders[style+'_high']-orders[style+'_mom']
                    long=x*diff.values
                    L=long[z.fullM.values==5].sum()
                    H=long[z.fullM.values==1].sum()
                    np.testing.assert_allclose(L+H,g.gross_add.mean(),atol=1e-7)
                    rows.append(dict(tag=tag,h=h,target=target,style=style,scale=ratio,matched=ratio*g.net_high.mean()-g.net_mom.mean(),
                        long=L,short=H,cost=g.cost_change.mean(),add=g.net_add.mean(),only2025=g[g.entry>='2025'].net_add.mean()))
    pd.DataFrame(rows).to_csv(R/'diagnostics.csv',index=False)
if __name__=='__main__':run()
