"""P006/R012 regression tests for timing, positivity, attribution and denominator consistency."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.r012 import AUG,MAIN,WINDOWS,RULES,severity,forecast,baseline


def read(k,n=12):
    return pd.read_csv(Path(f"runs/R{n:03d}")/(k+".csv"))


class R012(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=read("signals")
        cls.c=read("cycles")
        cls.r=read("refit")

    def test_same_calendar(self):
        for frame,expected in [(self.c,16),(self.r,15)]:
            for (st,n),g in frame.groupby(["stage","horizon"]):
                self.assertEqual(g.expiry.tolist(),self.t.expiry.tolist())
                self.assertEqual((len(g),g.ready.sum(),g.forecast.sum()),(134,24,expected))
                self.assertEqual(g.test_loss.sum(),4 if st=="E" else 5)
                self.assertTrue(g.loc[~g.forecast,"L_positive"].isna().all())
                self.assertFalse(g.loc[~g.forecast,"call_positive"].any())
                self.assertTrue((g.last_train[g.forecast]<g.signal[g.forecast]).all())

    def test_asof_and_truncation(self):
        for st in ("E","L"):
            prior=read("predictions",10)
            ref=prior[prior.stage==st].reset_index(drop=True)
            o=read("outcomes_"+st,10)
            d,a=baseline(self.t,o,st,ref)
            for i in d.index[d.forecast]:
                changed=a.loc[:i].copy()
                changed.at[i,"high"]=not a.at[i,"high"]
                changed.at[i,"observed"]=not a.at[i,"observed"]
                changed.at[i,"loss"]=9999.
                changed.at[i,"paired"]=not a.at[i,"paired"]
                for n in WINDOWS:
                    q=forecast(d.loc[:i],changed,n,self.t.loc[:i,"rv"+str(n)])
                    r=self.c[(self.c.stage==st)&(self.c.horizon==n)].iloc[i]
                    for k in ["p","L_linear","L_positive","ev_positive","ev_linear"]:
                        self.assertAlmostEqual(q.at[i,k],r[k],places=7)

    def test_r011_reproduction(self):
        orig=read("sensitivity_predictions",11)
        for key,n in [("base",20),("rv10",10)]:
            for st in ("E","L"):
                a=orig[(orig.key==key)&(orig.stage==st)]
                b=self.c[self.c.forecast&(self.c.stage==st)&(self.c.horizon==n)]
                self.assertEqual(a.expiry.tolist(),b.expiry.tolist())
                np.testing.assert_allclose(a.L_full,b.L_linear,atol=1e-8)
                np.testing.assert_allclose(a.ev_full,b.ev_linear,atol=1e-8)
                np.testing.assert_array_equal(a.call_full,b.call_linear)

    def test_positive_mean_preserves_true_zeros(self):
        x=np.zeros((4,1))
        a=severity(x,x[-1],np.zeros(4))
        self.assertAlmostEqual(a["positive_factor"],np.exp(-a["positive_factor"]))
        self.assertAlmostEqual(severity(x,x[-1],np.ones(4))["positive_factor"],1.)
        self.assertEqual(severity(x[:0],x[-1],np.ones(0))["positive_factor"],1.)
        z=self.c[self.c.forecast]
        self.assertTrue(z.L_positive.gt(0).all())
        self.assertEqual(z.L_linear.eq(0).sum(),4)
        self.assertTrue(z.loc[z.L_linear.eq(0),"expiry"].eq(AUG).all())
        jan=z[(z.expiry=="2026-01-08")&(z.stage=="L")]
        self.assertTrue(jan.loss.eq(0).all() and jan.y.gt(0).all())
        may=z[(z.expiry=="2026-05-14")&(z.stage=="E")]
        self.assertTrue(may.loss.isna().all() and may.y.eq(0).all())

    def test_effective_threshold_and_corrections(self):
        v=self.c[self.c.forecast]
        for r in RULES:
            np.testing.assert_array_equal(v["L_"+r]<v.break_even_loss,v["call_"+r])
            np.testing.assert_allclose(v["ev_"+r],(1-v.p)*v.other-v.p*v["L_"+r],atol=1e-8)
        np.testing.assert_allclose(v.L_linear,v.raw.clip(lower=0),atol=1e-8)
        np.testing.assert_allclose(v.L_fallback,np.where(v.raw<=0,v.l0,v.raw),atol=1e-8)
        for k in (10,25,50):
            np.testing.assert_allclose(v["L_floor"+str(k)],np.maximum(v.raw,k/100*v.l0),atol=1e-8)

    def test_contribution_and_refit(self):
        self.assertTrue(self.r.loc[self.r.expiry.eq(AUG),"omitted"].all())
        self.assertFalse(self.r.loc[self.r.expiry.eq(AUG),"forecast"].any())
        for _,g in self.r.groupby(["stage","horizon"]):
            self.assertEqual(g.loc[g.forecast,"n_train"].tolist(),list(range(8,23)))
        q=read("august")
        np.testing.assert_allclose(q.full_bp,q.contribution_bp+q.direct_bp,atol=1e-10)
        np.testing.assert_allclose(q.refit_bp,q.direct_bp+q.retraining_bp,atol=1e-10)
        for r in q.itertuples():
            g=self.r[(self.r.stage==r.stage)&(self.r.horizon==r.horizon)]
            self.assertAlmostEqual(r.refit_bp,g["gain_"+r.method].sum()/134)

    def test_policy_and_robustness(self):
        table=read("performance")
        for r in table.itertuples():
            g=self.r if r.scope=="refit" else self.c
            v=g[(g.stage==r.stage)&(g.horizon==r.horizon)]
            chosen=v["call_"+r.method] & ((v.expiry!=AUG)|(r.scope!="direct"))
            z=np.where(chosen,v.roll,v.buy)
            self.assertEqual(r.n,134)
            self.assertAlmostEqual(1e4*(z-v.buy).mean(),r.vs_buy_bp)
        scenarios=read("sensitivity_predictions")
        s=read("sensitivity").set_index(["kind","key","stage","horizon","method"])
        for key,h in scenarios.groupby(["kind","key","stage","horizon"]):
            for m in MAIN:
                self.assertAlmostEqual(s.at[(*key,m),"bp"],(h["call_"+m]*h.y).sum()/134)
        self.assertTrue(s.calendar.eq(134).all())
        self.assertGreater(s.loc[(slice(None),slice(None),slice(None),slice(None),"positive"),"minimum"].min(),0.)

    def test_pairing_and_bootstrap(self):
        b=read("bootstrap")
        self.assertTrue((b.valid+b.invalid).eq(5000).all())
        a=b[(b.metric=="vs10")&(b.horizon==10)]
        self.assertTrue(a.constant.all() and a.estimate.eq(0).all())
        for x in read("overlap").itertuples():
            self.assertEqual(x.union,x.fills+x.fills10-x.both)
            if x.union==0:
                self.assertTrue(np.isnan(x.jaccard))
        may=read("may_hybrid").query("stage=='L'")
        self.assertTrue((may.call==may.L_days.eq(15)).all())
