import sys,unittest
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'.deps'),str(base/'src')]
from v2data import read,pd,np
work=base/'runs/continuation'
def data(name,where='tables'):
    return read(work/where/(name+'.csv'))
def long(name):return data(name,'long')
@unittest.skipUnless((work/'tables/forecast_error_test.csv').exists(),'Continuation has not been built')
class Continuation(unittest.TestCase):
    def test_originals(self):
        x=data('increment')
        self.assertEqual(len(x),61)
        self.assertTrue((~x.revised & x.raw_html & x.rcept_no.isna()).all())
        p=data('affected')
        self.assertTrue((p.available.astype(str)<p.cutoff).all())
        self.assertTrue(p.kind.isin(x.kind).any())
        self.assertTrue((p.originals|p.spec.ne('first')).all())
        self.assertEqual(data('coverage').query("spec=='strict' and month=='2026-06'").eligible.iloc[0],72)
    def test_first_month(self):
        t=data('early_panel')
        self.assertTrue((t.date_prior<t.cutoff).all() and (t.date<t.cutoff).all())
        self.assertTrue((t.month=='2017-05').all())
        self.assertGreaterEqual(t.groupby(['spec','industry']).size().min(),20)
        self.assertLess(data('early_counts').query("month=='2017-04'").max_industry.max(),20)
        self.assertTrue(data('early_events').empty and data('early_ksd').empty)
        self.assertTrue(np.allclose(t.profit,2*t.op/(t.assets+t.assets_prior)))
    def test_exits(self):
        x=data('delisting')
        self.assertEqual(x.basis.value_counts().to_dict(),dict(stock_mark=48,cash_terms=6,auction_scenario_only=41,unknown=50))
        a=data('new_exits')
        self.assertEqual(a.id.nunique(),11)
        self.assertTrue(np.allclose(a.stock_value,a.ratio*a.new_price))
        self.assertTrue((a.new_volume>0).all())
        self.assertTrue(x[x.basis.eq('unknown')][['stated_cash','stock_value']].isna().all().all())
    def test_entitlements(self):
        a=data('claims')
        self.assertEqual(len(a),6)
        self.assertTrue((a.quoted>a.end).all())
        self.assertAlmostEqual(a.set_index('id').at['000040','grant'],.9355*.25)
        b=data('settled_cohorts')
        self.assertTrue(np.allclose(b.spread,b.P3-b.P2))
        self.assertTrue(np.allclose(b[['P3','P2']].sum(),data('cash_by_month')[['P3','P2']].sum()))
        j=b.merge(long('returns').query("spec=='strict'"),on='month')
        self.assertTrue(j.loc[j.month.isin(a.month),'P2_y'].isna().all())
        self.assertTrue(np.allclose(j.P2_x[j.P2_y.notna()],j.P2_y.dropna()))
    def test_gaps(self):
        r=long('returns').query("spec=='strict'")
        self.assertEqual(len(r),115)
        self.assertEqual(r.P2.count(),109)
        self.assertEqual(long('windows').query("spec=='strict'").n.max(),33)
        self.assertEqual(long('paired_windows').query("spec=='strict'").n.max(),65)
        self.assertTrue((r.P3.isna()==r.missing.gt(0)).all())
        self.assertEqual(long('execution_windows').query("spec=='strict' and bp==10").n.max(),24)
        e=long('execution')
        self.assertTrue(np.allclose(e.ret,e.nav/e.start-1))
        self.assertTrue((e.cash>=0).all())
        self.assertTrue((e[e.reset].start==1e11).all())
        orders=long('orders10')
        self.assertTrue((orders.done.abs()*orders.price<=.05*orders.adv+.01).all())
    def test_factor_attribution(self):
        a=data('regression_input').query("spec=='strict'")
        self.assertTrue(np.allclose(a.MKT-a.RF,a.MKT_RF,atol=1.2e-6))
        self.assertTrue(np.allclose(a.P32,a.P3-a.P2,equal_nan=True))
        v=data('regressions').query("spec=='strict' and lag==12")
        self.assertTrue((v.groupby('target').n.nunique()==1).all())
        for (name,_),g in v.groupby(['target','model']):
            self.assertAlmostEqual(g.contribution.sum(),a[name].mean(),places=10)
        q=data('rmw_fit').query("lag==12 and term=='const'")
        self.assertTrue((q.groupby(['mode','target']).n.nunique()==1).all())
    def test_forecasts(self):
        p=data('predictions')
        self.assertTrue((p.last_label.astype(str)<p.cutoff).all())
        self.assertTrue((p.trained_through<p.month).all())
        self.assertFalse(p.duplicated(['month','id']).any())
        self.assertTrue((p[p.full].trap==((p[p.full].A==1)&(p[p.full].B==1)|(p[p.full].F==1))).all())
        q=data('qd_predictions')
        self.assertTrue((q.train_end<=q.observed).all() and (q.observed<q.month).all())
        weights=data('ml_targets').groupby(['month','sector','basket'])[['P2','logit_w','boost_w']].sum()
        self.assertTrue(np.allclose(weights.P2,weights.boost_w) and np.allclose(weights.P2,weights.logit_w))
