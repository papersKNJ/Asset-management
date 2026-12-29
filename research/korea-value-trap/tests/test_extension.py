import sys,unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
from v2data import read,np,pd
from portfolio import P
out=root/'runs/extension/tables'
def table(n):return read(out/(n+'.csv'))
@unittest.skipUnless((out/'execution_summary.csv').exists(),'Extension inputs not built')
class Extension(unittest.TestCase):
    def test_history(self):
        s=table('sector_history')
        self.assertTrue(s.match.all() and not s.duplicated(['id','d']).any())
        self.assertEqual(s.d.nunique(),115)
        self.assertListEqual(s[(s.id=='000210')&s.change].industry.tolist(),['기타금융','화학'])
    def test_versions(self):
        k=table('kind')
        self.assertFalse(k.kind.duplicated().any())
        b=table('batches')
        self.assertTrue((b.n==b.maximum).all() and (b.n==b.unique).all() and len(b)==12)
        v=table('versions_linked')
        self.assertFalse(v.kind.duplicated().any())
        self.assertTrue(v.loc[v.raw_html,'rcept_no'].isna().all())
        self.assertListEqual(v.query("id=='025560' and ym==202312").sort_values('date').assets.tolist(),[102246104619,103781272550])
    def test_targets(self):
        p=read(out/'panel.csv',converters={'available':str,'date_last':str})
        self.assertTrue(((p.available<p.cutoff)&(p.cutoff<p['T'])).all())
        self.assertTrue(p.query("spec=='strict'").direct.all())
        self.assertTrue(p.query("spec=='first'").originals.all())
        self.assertFalse(p.duplicated(['month','id','spec']).any())
        self.assertTrue(np.allclose(p.groupby(['spec','month'])[P].sum(),1))
        self.assertGreaterEqual(p.groupby(['spec','month','sector']).size().min(),20)
        self.assertTrue((p.loc[p.bridge,'date_last']<p.loc[p.bridge,'cutoff']).all())
        s=table('sector_history').set_index(['id','d'])
        self.assertTrue((s.industry.reindex(pd.MultiIndex.from_frame(p[['id','cutoff']])).to_numpy()==p.industry).all())
    def test_exits(self):
        d=table('delisting')
        self.assertEqual(d.id.nunique(),145)
        self.assertTrue((d.d<d.delisted.astype(str)).all())
        self.assertTrue(d[d.basis.isin(['unknown','auction_scenario_only'])][['stock_value','stated_cash']].isna().all().all())
        self.assertAlmostEqual(d.set_index('id').at['138490','stock_value'],16795.89625)
        self.assertEqual(d.stated_cash.dropna().sum(),240950)
        self.assertAlmostEqual(d.set_index('id').at['282690','stock_value'],.1558169*5*19200)
        self.assertEqual(d.stock_value.count(),37)
        x=table('outcome_exchanges')
        self.assertTrue(x.stock12.notna().eq(x.reason.eq('ok')).all())
        self.assertTrue((x[x.stock12.notna()].liquid<=x[x.stock12.notna()].horizon).all())
        self.assertTrue(table('security').query("id=='019440' and month=='2026-01'").tr.isna().all())
    def test_returns(self):
        r=table('returns').query("spec=='strict' and basis=='tr'")
        self.assertEqual(r.P3.count(),107)
        self.assertTrue(r.P3.isna().eq(r.missing.gt(0)).all())
        self.assertTrue(r.restarted.iloc[1:].eq(r.P3.shift().isna().iloc[1:]).all())
        self.assertLess(r.error.max(),1e-10)
        self.assertEqual(table('windows').query("spec=='strict' and basis=='tr'").n.max(),30)
        self.assertTrue((table('right_sales').query('eligible').same_month).all())
    def test_paired_spread(self):
        p=table('paired_gross').query("spec=='strict'")
        self.assertEqual(p.spread.count(),110)
        self.assertTrue(p.loc[p.H==1,'spread'].eq(0).all())
        self.assertTrue(p.spread.isna().eq(p.blocking.gt(0)).all())
        self.assertTrue(p.loc[p.extra,'P2'].isna().all())
    def test_books(self):
        a=table('orders10')
        self.assertTrue((a.done.abs()*a.price<=.05*a.adv+.01).all())
        self.assertTrue((a.live|a.done.eq(0)).all())
        self.assertTrue(np.allclose(a.prior+a.done,a.after))
        e=table('execution')
        self.assertTrue(np.allclose(e.nav/e.start-1,e.ret))
        self.assertTrue(np.allclose(e.fees,e.volume*e.bp/1e4))
        self.assertTrue(e.cash.ge(0).all() and e.loc[e.reset,'start'].eq(1e11).all())
        prior=e.groupby(['spec','bp','policy','anchor']).nav.shift()
        self.assertTrue(np.allclose(prior[~e.reset],e.start[~e.reset]))
        self.assertTrue((e.groupby(['spec','bp','month']).size()==3).all())
        self.assertEqual(e.query("spec=='strict' and bp==10 and policy=='P3'").month.nunique(),104)
    def test_cohorts(self):
        y=table('outcomes')
        self.assertTrue(y[~y.mature][['A','B','F','trap','stock12']].isna().all().all())
        self.assertTrue(y.loc[y.trap.eq(1),'F'].eq(1).where(y.F.eq(1),y.A.eq(1)&y.B.eq(1)).all())
        self.assertTrue((y[y.B.notna()].stock12<y[y.B.notna()].peer12).eq(y[y.B.notna()].B).all())
        b=table('bounds')
        self.assertTrue(b.missing_lo.le(b.observed).all() and b.missing_hi.ge(b.observed).all())
