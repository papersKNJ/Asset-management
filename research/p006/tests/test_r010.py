"""R010 calendar, accounting, tails, leak prevention and decision regressions."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.r010 import gap,window,distribution,walk

def read(k):
    return pd.read_csv(Path("runs/R010")/(k+".csv"))


class R010(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=read("signals")
        cls.w=read("predictions")
        cls.d=read("decisions")
        cls.a=cls.d[cls.d.ready]
        cls.x=cls.d[cls.d.forecast]

    def test_calendar_and_ineligible(self):
        self.assertEqual((self.s.base.nunique(),self.s.hit.sum(),self.s.ready.sum()),(134,31,24))
        self.assertEqual(self.d.groupby("stage").size().tolist(),[134,134])
        self.assertTrue(self.d.loc[~self.d.ready,"ev"].isna().all())
        self.assertTrue(self.d.loc[~self.d.ready,"y"].eq(0).all())
        self.assertEqual(self.x.groupby("stage").paired.sum().tolist(),[15,16])
        self.assertEqual(self.x.loc[~self.x.paired,"expiry"].tolist(),["2026-05-14"])
        self.assertTrue(self.x.loc[~self.x.paired,"win"].isna().all())

    def test_historical_order_ledger(self):
        prior=pd.read_csv("runs/R007/cycles.csv")
        for k in ("base","stage","paired","ready"):
            self.assertTrue(self.d[k].equals(prior[k]))
        for k in ("roll","buy","cash_bp","settle_bp","y"):
            np.testing.assert_allclose(self.d[k],prior[k],atol=1e-8,rtol=0)
        np.testing.assert_allclose(1e4*(self.d.roll-self.d.buy),self.d.y,atol=1e-8,rtol=0)

    def test_timing_and_unseen_current_outcomes(self):
        for st in ("E","L"):
            p=self.w[self.w.stage==st].reset_index(drop=True)
            o=read("outcomes_"+st)
            for i in self.s.index[self.s.ready]:
                h=self.s.loc[:i].copy()
                q=o.loc[:i].copy()
                q.loc[i,["terminal","z_end","cash_bp","y","settle_bp","r_cost","b_cost"]]=1000.
                q.at[i,"paired"]=not q.at[i,"paired"]
                now=walk(h,q,st).iloc[-1]
                if now.n_ready:
                    self.assertLess(now.last_expiry,self.s.at[i,"signal"])
                for key in ("lower","upper","cash_hat","ev","p_low","p_in","p_high"):
                    self.assertAlmostEqual(now[key],p.at[i,key],places=8)
                self.assertEqual(now.call_ev,p.at[i,"call_ev"])
                self.assertEqual(now.call_p,p.at[i,"call_p"])

    def test_window_slope_and_limits(self):
        for u in self.a.itertuples():
            for f in (.1,.5,.9):
                r=u._replace(f=f)
                for cash in (2.,0.,-1.,-100000.):
                    lo,hi,peak=window(r,cash)
                    x=np.linspace(0.,max(hi+1.,2*r.k4),701)
                    np.testing.assert_array_equal(gap(r,cash,x)>0,((x>lo)|(cash>0))&(x<hi))
                    self.assertEqual(hi==lo,peak<=0)
                    if peak>0:
                        self.assertAlmostEqual(gap(r,cash,hi),0.,places=8)
                    self.assertEqual(lo==0,cash>0)

    def test_cash_error_is_parallel_shift(self):
        p=self.d[self.d.paired]
        np.testing.assert_allclose(p.y-p.pred_at_terminal,p.cash_error,atol=1e-8)
        np.testing.assert_allclose(p.y-p.ev,p.cash_error+p.settle_error,atol=1e-8)
        np.testing.assert_array_equal(p.inside,p.pred_at_terminal.gt(0))
        np.testing.assert_array_equal((p.actual_low<p.terminal)&(p.terminal<p.actual_high),p.y.gt(0))

    def test_integral_and_tail_sign(self):
        p=self.a
        np.testing.assert_allclose(p.p_low+p.p_in+p.p_high,1.,atol=1e-12)
        np.testing.assert_allclose(p.bp_low+p.bp_in+p.bp_high,p.ev,atol=1e-9)
        np.testing.assert_allclose(p.p_in*p.conditional_in-(1-p.p_in)*p.loss_out,p.ev,atol=1e-9)
        self.assertTrue((p.bp_low.lt(0)&p.bp_high.lt(0)&p.bp_in.gt(0)).all())
        self.assertTrue((p.p_star.lt(p.p_in)==p.ev.gt(0)).all())
        for r in p.itertuples():
            test=distribution(r,r.cash_hat,[-1.,.25,2.],kind="emp")
            vals=gap(r,r.cash_hat,r.S*(1+r.v*np.array([-1.,.25,2.])))
            self.assertAlmostEqual(test["ev"],vals.mean())
            self.assertAlmostEqual(test["p_in"],np.mean(vals>0))

    def test_relative_return_and_oracle_isolation(self):
        self.assertEqual(len(self.x),32)
        self.assertTrue(self.x.ev.lt(0).all() and self.x.p_in.lt(.5).all())
        self.assertFalse(self.d.call_ev.any() or self.d.call_p.any())
        self.assertEqual(self.x.call_known_terminal.sum(),12)
        for row in read("performance").itertuples():
            d=self.d[self.d.stage==row.stage]
            chosen=np.where(d["call_"+row.rule],d.roll,d.buy)
            self.assertAlmostEqual(row.vs_buy_bp,1e4*(chosen-d.buy).sum()/134)
            self.assertEqual(row.n,134)

    def test_score_denominator_and_errors(self):
        for r in read("scores").query("sample=='test'").itertuples():
            h=self.x[self.x.stage==r.stage]
            p=h[h.paired]
            self.assertEqual(r.n,len(h))
            self.assertEqual(r.pairs,len(p))
            self.assertAlmostEqual(r.brier_in,((h.p_in-h.inside.astype(int))**2).mean())
            self.assertAlmostEqual(r.brier_win,((p.p_in-p.y.gt(0).astype(int))**2).mean())
            self.assertEqual(r.correct,15 if r.stage=="E" else 14)

    def test_resampling_and_refits(self):
        q=read("bootstrap")
        self.assertTrue((q.valid+q.invalid).eq(5000).all())
        self.assertTrue(q.query("metric=='ev_minus_buy'")[["estimate","lo","hi"]].eq(0).all().all())
        s=read("sensitivity")
        self.assertTrue(s.calendar.eq(134).all())
        v=read("sensitivity_predictions")
        for r in s.itertuples():
            h=v[(v.stage==r.stage)&(v.kind==r.kind)&(v.key==r.key)]
            self.assertEqual(len(h),r.n)
            self.assertAlmostEqual((h.call_ev*h.y).sum()/134,r.ev_vs_buy,places=8)
            self.assertAlmostEqual((h.call_p*h.y).sum()/134,r.p_vs_buy,places=8)
            if r.kind=="main":
                k=self.x[self.x.stage==r.stage]
                np.testing.assert_allclose(h.ev,k.ev,atol=1e-9)
            if r.kind=="omit_date":
                self.assertFalse(h.expiry.eq(r.key).any())
