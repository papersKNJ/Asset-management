from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import norm

def check(root):
    cases=pd.read_csv(root/'cases.csv').set_index('date')
    legs=pd.read_csv(root/'legs.csv')
    anchors=pd.read_csv(root/'anchors.csv')
    tests=pd.read_csv(root/'sensitivity.csv')
    ledger=pd.read_csv('runs/R004/daily.csv',index_col='date')
    assert len(cases)==5
    for t,x in cases.iterrows():
        pair=legs[legs.date==t]
        assert len(pair)==2 and (pair.strike < x.final).all()
        K=pair.strike
        w=pair.iv/np.sqrt(365)
        D=np.exp(-ledger.at[t,'rate']/365)
        assert x.iv_margin<0<x.parity_margin and x.black_loss>x['var']
        np.testing.assert_allclose(x.close_loss,-ledger.at[x.expiry,'pnl']/ledger.at[t,'n'],atol=1e-10)
        for A,col in [(x.spot,'iv_call'),(x.A,'black_call')]:
            d1=np.log(A/(D*K))/w+.5*w
            np.testing.assert_allclose(A*norm.cdf(d1)-D*K*norm.cdf(d1-w),pair[col],atol=1e-10,rtol=1e-12)
        np.testing.assert_allclose(x.parity_loss,x.spot_minus_A-x.discount-x.actual_put-x.interest,atol=1e-10)
        np.testing.assert_allclose(x.iv_loss,-x.discount-x.iv_put-x.interest,atol=1e-10)
        a=anchors[(anchors.date==t)&(anchors['rank']<=5)]
        assert (a.omit_loss>x['var']).sum()==x.omit_hits
        assert (a.A<x.A_critical).sum()==x.single_hits
        s=tests[tests.date==t].set_index('method')
        assert not s.at['spot','hit'] and s.loc[['top3','top5','top7','all3pct'],'hit'].all()
        print(x.expiry,'PASS')
if __name__=='__main__':
    check(Path('runs/R010/tables'))
