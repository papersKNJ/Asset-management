import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from src.strategy import paths,trailing

class Strategy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dates=pd.bdate_range('2018-01-01',periods=600)
        i=np.arange(len(dates))
        b=cls.b=pd.DataFrame(index=dates)
        b['spot']=100+5*np.sin(i/8)
        b['roll']=i%20==0
        b['rate']=.02
        b['n']=10.
        b['eq']=10*b.spot
        b['k1'],b['k2']=105.,110.
        b['premium']=np.where(b.roll,10.,0.)
        b['op']=10-.4*(i%20)
        b['settlement']=0.
        b['nav']=10*b.spot+10-b.op
        b['bank']=(1+b.rate*b.index.to_series().diff().dt.days.fillna(0)/365).cumprod()
        b['tr']=b.spot

    def test_cash_stock(self):
        s=paths(self.b)
        np.testing.assert_allclose(s(w=0),1000*self.b.bank)
        np.testing.assert_allclose(s(),1000*self.b.spot/self.b.spot.iloc[0])

    def test_half_cover(self):
        b=self.b
        s=paths(b)
        def ret(h):
            return s(h)[b.roll].pct_change().dropna()
        np.testing.assert_allclose(ret(.5),(ret(0)+ret(1))/2,atol=1e-12)

    def test_roll(self):
        b=self.b
        a=b[b.roll]
        n=1000/a.spot.iloc[0]
        payoff=n*np.maximum(0,a.spot.iloc[1]-a[['k1','k2']].iloc[0]).mean()
        value=n*a.spot.iloc[1]+a.premium.iloc[0]*a.bank.iloc[1]-payoff
        self.assertAlmostEqual(paths(b)(1).loc[a.index[1]],value)

    def test_no_future(self):
        b=self.b
        r=pd.DataFrame({'P0':b.spot,'P1':b.nav}).pct_change(fill_method=None).dropna().reindex(b.index)
        t=b[b.roll].index[25]
        before=trailing(b,r).loc[t]
        r.loc[t:,'P1']=99.
        self.assertAlmostEqual(before,trailing(b,r).loc[t])
