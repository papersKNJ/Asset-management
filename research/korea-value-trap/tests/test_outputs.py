import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from signals import *
class Observed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=pd.read_csv(OUT/'panel_price.csv',low_memory=False,dtype={'id':str,'corp_code':str})
        cls.r=pd.read_csv(OUT/'price_returns.csv')
    def test_unique_and_dates(self):
        a=self.x
        self.assertFalse(a.duplicated(['spec','month','id']).any())
        self.assertTrue(a.id.str.len().eq(6).all())
        self.assertTrue(a.corp_code.str.len().eq(8).all())
        self.assertTrue((a[['date','date_prior','date_fy']].max(axis=1)<a.cutoff).all())
        self.assertTrue((a.cutoff<a['T']).all())
        self.assertTrue((a[a.spec=='sector'].vintage<a[a.spec=='sector'].cutoff).all())
    def test_pricing(self):
        p=self.x[self.x.month<'2026-12'].copy()
        self.assertFalse(p.ret.isna().any())
        for col in ['P0','P1','P2','P3','P4','P5']:
            q=p.assign(v=p.ret*p[col]).groupby(['spec','month']).v.sum()
            r=self.r.set_index(['spec','month'])[col]
            self.assertLess((q-r).abs().max(),1e-10)
    def test_identity(self):
        r=self.r
        self.assertLess((r.P3-r.P2+.125*(1-r.H)*(r.DR-r.DW)).abs().max(),1e-10)
        self.assertLess((r.P5-r.P0-(r.P3-r.P4)).abs().max(),1e-10)
        self.assertLess((r.P3_10-r.P2_10-(r.P3-r.P2-.001*(r.P3_turn-r.P2_turn))).abs().max(),1e-10)
        a=r[r.spec=='pool']
        p=a.H.mean()
        q=a.groupby('H').QD.mean()
        self.assertAlmostEqual((a.P3-a.M).mean(),.125*p*(1-p)*(q[1]-q[0]))
    def test_adv(self):
        l=pd.read_csv(OUT/'daily_fill_stress.csv')
        self.assertTrue((l.fill_qty.abs()*l.price<=l.adv*.05+.01).all())
        self.assertTrue((l.loc[~l.tradeable_proxy,'fill_qty']==0).all())
        self.assertLessEqual(l.groupby(['spec','month','policy']).d.nunique().max(),6)
    def test_samsung(self):
        a=pd.read_csv(OUT/'filings.csv',dtype={'id':str})
        v=a[(a.id=='005930')&(a.rcept_no==20240312000736)&(a.fs_div=='CFS')]
        self.assertEqual(v.op.item(),6566976000000)
        q=pd.read_csv(OUT/'case_quotes.csv',dtype={'id':str}).query("id=='005930'").set_index('d')
        self.assertEqual(q.loc[20180504,'shares'],q.loc[20180427,'shares']*50)
        self.assertEqual(q.loc[20180504,'price']-q.loc[20180504,'diff'],q.loc[20180427,'price']/50)
    def test_model_weights(self):
        x=pd.read_csv(OUT/'model_targets.csv')
        self.assertTrue(np.allclose(x.groupby('spec')[['P0','P1','P2','P3','P4','P5']].sum(),1))
        a=pd.read_csv(OUT/'latest_orders_stress.csv')
        self.assertTrue(np.allclose(a.request_qty,a.fill_qty+a.cancelled_qty))
    def test_raw_market(self):
        from prepare import db
        m=db.sql("select count(*),count(distinct (id,d)),count(distinct d),sum((price*shares<>cap)::int) from 'data/processed/krx.parquet'").fetchall()[0]
        self.assertEqual(m,(2527882,2527882,2738,0))
    def test_signal(self):
        r=pd.read_csv(OUT/'signal_check.csv')
        self.assertEqual(len(r),249)
        self.assertTrue((r.H==r.H_daily).all())
        self.assertTrue((pd.PeriodIndex(r.month,freq='M')-2==pd.PeriodIndex(r.observed,freq='M')).all())
