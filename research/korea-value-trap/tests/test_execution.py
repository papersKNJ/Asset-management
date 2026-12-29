import sys,unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
from v5base import tab,LONG,PRE,OUT,np,pd
from v5execution import taxbp,execute
@unittest.skipUnless((OUT/'influence.csv').exists(),'build execution tables')
class Checks5(unittest.TestCase):
    def test_rights(self):
        a=tab('rights')
        self.assertEqual((a.id.nunique(),len(a)),(9,10))
        for c in ['price_doc','ratio_doc']:
            self.assertTrue((a[c].astype(str).str[:8]<a.d).all())
        self.assertTrue((a.d<a.quoted.astype(str)).all())
        self.assertTrue(np.allclose((a.close-a.prelim).clip(lower=0),a.intrinsic))
        p=tab('pending')
        self.assertTrue(np.allclose(p.amount,p.qty*(p.close-p.strike).clip(lower=0)))
        self.assertTrue((p.d<p.quoted.astype(str)).all())
        self.assertFalse(p.spec.eq('strict').any())
    def test_terms(self):
        a=tab('delisting')
        self.assertEqual(len(a),145)
        self.assertEqual(a.basis.eq('unknown').sum(),35)
        u=a[a.basis.ne(a.v4)]
        self.assertEqual(u.stock_value.notna().sum(),12)
        self.assertEqual(u.stated_cash.notna().sum(),3)
        self.assertTrue(a[a.basis.eq('unknown')].stock_value.isna().all())
    def test_interest(self):
        a=tab('rmw_accounts')
        p=a[a.added & a.ym.mod(100).ne(12)]
        self.assertEqual(p.rcept_no.nunique(),250)
        self.assertTrue(p.prior_interest.isna().all() and p.interest.ge(0).all())
        self.assertTrue(p.direct_amt.notna().ne(p.note_amt.notna()).all())
        self.assertTrue(np.allclose(a.interest[a.prior_interest.notna()],a.prior_interest.dropna()))
        self.assertEqual(tab('rmw_delta').query("mode=='reported' and target=='QD'").n.iloc[0],96)
    def test_order_cap(self):
        t=tab('orders10')
        self.assertTrue((t.day.between(0,5)&(t.cutoff<t.d)).all())
        self.assertTrue((abs(t.done)*t.price<=.05*t.adv+.01).all())
        self.assertTrue((t.loc[~t.live,'done']==0).all())
        self.assertTrue(np.allclose(t.prior+t.done,t.after))
        self.assertTrue(np.allclose(t.order-t.done,t.remaining))
        self.assertTrue((abs(t.child)*t.price<=.05*t.adv+.01).all())
        self.assertTrue(np.allclose(t.withheld+t.budget_cut,t.remaining))
        self.assertTrue(np.allclose(t.fee,.001*abs(t.done)*t.price))
    def test_book(self):
        a=tab('execution')
        self.assertTrue((a.cash>=0).all())
        self.assertTrue(np.allclose(a.nav/a.start-1,a.ret))
        self.assertTrue(np.allclose(a[a.spec.str.contains('tax')].fees,a[a.spec.str.contains('tax')].tax))
        self.assertTrue((a[a.bp.gt(0)].tax==0).all())
        for _,x in a.groupby(['spec','policy','bp','anchor']):
            self.assertTrue(np.allclose(x.start.iloc[1:],x.nav.iloc[:-1]))
            self.assertEqual(len(x),len(pd.period_range(x.month.min(),x.month.max(),freq='M')))
        x=a.query("spec=='strict' and bp==10")
        y=tab('execution',LONG).query("spec=='strict' and bp==10")
        self.assertTrue(np.allclose(x.ret,y.ret))
        self.assertEqual(x.month.nunique(),107)
        self.assertLess(tab('attribution').residual.abs().max(),1e-10)
    def test_latest(self):
        t=tab('model_orders')
        self.assertTrue(t.cutoff.eq('20261127').all() and t['T'].eq('20261130').all())
        self.assertTrue(np.allclose(t.groupby('policy').target.sum(),1))
        self.assertTrue(np.allclose(t.target_qty,t.qty+t.done+t.remaining))
        self.assertTrue((abs(t.signed_krw)<=.05*t.adv+.01).all())
        self.assertTrue((t.planned.abs()<=t.limit_qty).all())
    def test_tax(self):
        self.assertEqual([taxbp(x) for x in ['20190602','20190603','20210101','20230101','20240101','20250101','20260101']],[30,25,23,20,18,15,20])
        a,ca,left,fees,tax=execute(np.array([4.]),0,np.array([-4.]),np.array([100.]),np.array([6000.]),np.array([True]),0,20)
        self.assertAlmostEqual(ca,299.4)
        self.assertAlmostEqual(fees,tax)
    def test_influence(self):
        a=tab('influence').set_index('test')
        self.assertEqual(a.loc['full','n'],115)
        u=tab('april').query("id=='017900'").set_index('policy')
        self.assertAlmostEqual((a.loc['full','scaled12']-a.loc['subtract_017900_april','scaled12'])*115/12,u.contribution.P3-u.contribution.P2)
        self.assertLess(a.loc['omit_202604','scaled12'],0)
    def test_bounds(self):
        a=tab('targets_sensitivity').pivot(index='month',columns='mark',values='gross')
        self.assertTrue((a.low<=a.intrinsic+1e-10).all() and (a.high>=a.intrinsic-1e-10).all())
        self.assertEqual((a.high-a.low>1e-10).sum(),3)
        x=tab('returns',LONG).query("spec=='strict'").set_index('month')
        self.assertTrue(np.allclose((x.P3-x.P2).dropna(),a.intrinsic[x.P3.notna()]))
