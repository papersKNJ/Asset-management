import unittest
import pandas as pd
import numpy as np
from src.close_only import ledger


class CloseLedger(unittest.TestCase):
    def setUp(self):
        days = pd.to_datetime(['2015-08-13','2015-08-17','2015-08-18'])
        self.a = pd.DataFrame([dict(date=t,entry=days[0],expiry=pd.Timestamp('2015-09-10'),
            spot=200.,benchmark=1000.,strike=k,mark=1.,source='trade',volume=10,iv=.2,iv_source='krx',
            delta=.25,gamma=.02,vega=.1,theta=-.01,rho=.01) for t in days for k in (210.,215.)])
        self.a['rate'] = .0365

    def test_missing_close(self):
        self.a.loc[2,'source']='prev_base'
        b,a=ledger(self.a)
        self.assertTrue(np.isnan(a.loc[2,'mark']))
        self.assertTrue(np.isnan(b.nav.iloc[1]))
        self.assertTrue(b.pnl.isna().all())
        self.assertAlmostEqual(b.nav.iloc[0],1000)
        self.assertAlmostEqual(b.cash.iloc[1],b.cash.iloc[0]*1.0004)
        self.assertAlmostEqual(b.cash.iloc[2],b.cash.iloc[1]*1.0001)

    def test_missing_roll(self):
        self.a.loc[0,'volume']=0
        self.assertRaises(ValueError,ledger,self.a)

    def test_settlement(self):
        self.a.loc[4:5,'date']=self.a.expiry.iloc[0]
        self.a.loc[4:5,'entry']=self.a.expiry.iloc[0]
        self.a.loc[4:5,'expiry']=pd.Timestamp('2015-10-08')
        self.a.loc[4:5,'spot']=211.5
        b,_=ledger(self.a)
        n=1000/200
        self.assertAlmostEqual(b.settlement.iloc[2],n*.75)
        self.assertAlmostEqual(b.nav.iloc[2],n*(211.5-.75)+b.cash.iloc[1]*1.0024)
