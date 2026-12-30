"""R006 full-sample and matched-event consistency tests."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.r006 import inputs, build, risk_panel

P=Path("runs/R006")


def load(k):
    return pd.read_csv(P/(k+".csv"))


class R006(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=load("cycles")
        cls.e=load("events")
        cls.z=load("exposures")
        cls.p=load("paths")
        cls.b=load("bootstrap")
        cls.s=load("policy")

    def test_all_months_and_r005(self):
        old=pd.read_csv("runs/R005/cycles.csv").set_index(["stage","base"])
        q=self.c.set_index(["stage","base"])
        self.assertTrue(q.index.is_unique and q.index.equals(old.index))
        np.testing.assert_allclose(q.roll5,old.ret,rtol=0,atol=1e-12)
        self.assertTrue(q.executed.equals(old.executed))
        for k,d in self.c.groupby("stage"):
            self.assertEqual((len(d),d.scheduled.sum(),d.executed.sum(),d.matched.sum()),
                             (134,25,23,22) if k=="E" else (134,25,24,23))
            invalid=d[d.executed&~d.matched]
            self.assertEqual(invalid.expiry.tolist(),["2026-01-08"])
            f=d[~d.matched]
            self.assertTrue((f.H==f.roll).all() and (f.buy==f.H).all())
            self.assertTrue((d.loc[~d.prior_done,"prior"]==d.loc[~d.prior_done,"H"]).all())

    def test_equal_at_order_only(self):
        d=self.z.query("when=='order_date' and valid")
        self.assertEqual(len(d),45)
        self.assertTrue(d.keep.between(0,1).all())
        np.testing.assert_allclose(d.roll_E,d.buy_E,rtol=0,atol=1e-10)
        np.testing.assert_allclose((100-d.H_E)*d.keep,100-d.roll_E,rtol=0,atol=1e-10)
        np.testing.assert_allclose(d.H_G*d.keep,d.buy_G,rtol=0,atol=1e-10)
        self.assertTrue((d.gamma_diff<0).all())
        self.assertTrue((d.prior_error_pp.abs()>1).any())
        self.assertTrue((self.p.query("age>0 and common_greek").gap_pp.abs()>1).any())

    def test_signal_size_known_before_order(self):
        data,_=inputs()
        p=risk_panel(data)
        for stage in ["E","L"]:
            a=build(data,p,stage)
            perturb=p.copy()
            idx=a.loc[a.scheduled,"order_date"]
            perturb.loc[idx,"keep"]=np.nan
            b=build(data,perturb,stage)
            self.assertFalse(b.matched.any())
            self.assertTrue(a.prior.equals(b.prior) and a.prior_frac.equals(b.prior_frac))
            self.assertTrue(a.prior_done.equals(a.scheduled&a.old_ok&a.keep_t.notna()))

    def test_debit_and_payoff(self):
        d=self.c[self.c.matched]
        old=np.maximum(d.st-d.k1,0)+np.maximum(d.st-d.k2,0)
        new=np.maximum(d.st-d.new1,0)+np.maximum(d.st-d.new2,0)
        terminal=(d.keep*old-new)/2
        cash=(d.sell_pt-d.keep*d.buy_pt-(1+d.keep)*d.order_spot/1e4)*d.bank_to_end
        np.testing.assert_allclose(1e4*(cash+terminal)/d.s0,d.gap_bp,rtol=0,atol=1e-8)
        self.assertTrue((cash<0).all())

    def test_paths_and_r005(self):
        prior=pd.read_csv("runs/R005/daily.csv").set_index("date")
        for (stage,base),d in self.p.groupby(["stage","base"]):
            self.assertTrue(d.date.is_unique)
            for name,k in [("H","H"),("roll",stage)]:
                np.testing.assert_allclose(d[name+"_nav"],prior.loc[d.date,k]/prior.at[base,k],rtol=0,atol=1e-10,equal_nan=True)
            before=d[d.age<0]
            self.assertTrue(before.gap_bp.notna().equals(before.common_nav))
            np.testing.assert_allclose(before.roll_nav,before.buy_nav,rtol=0,atol=1e-12,equal_nan=True)
            self.assertTrue((before.loc[before.common_nav,"gap_bp"].abs()<1e-9).all())
            self.assertFalse(d.common_greek.iloc[-1])
            init=d[d.age==0].iloc[0]
            self.assertAlmostEqual(init.gap_pp,0,places=9)
            e=self.e[(self.e.stage==stage)&(self.e.base==base)].iloc[0]
            self.assertAlmostEqual(d.gap_bp.iloc[-1],e.gap_bp,places=8)
            for n in ["roll","buy"]:
                v=d.loc[(d.age>=0)&d.common_nav,n+"_nav"]
                self.assertAlmostEqual(100*(1-v.min()/init.H_nav),e[n+"_maxloss"],places=9)
        self.assertEqual((~self.e.nav_complete).sum(),1)
        self.assertTrue(self.e.query("end_move_pct<0").nav_complete.all())

    def test_capture_and_tail(self):
        for stage,g in self.c.groupby("stage"):
            s=self.s[self.s.stage==stage].set_index("arm")
            for n,r in s.iterrows():
                v=np.sort(g[n])
                self.assertAlmostEqual(r.es95,-100*(v[:6].sum()+.7*v[6])/6.7,places=10)
                self.assertEqual(r.n,134)
            x=load("outcomes").query("stage==@stage and group=='up'").iloc[0]
            e=self.e[(self.e.stage==stage)&(self.e.end_move_pct>0)]
            for n in ["H","roll","buy"]:
                y=(e[n+"_end_bp"]/100/e.tr_value).sum()/e.tr_post_pct.sum()*100
                self.assertAlmostEqual(x[n+"_post_capture"],y,places=10)
            self.assertTrue((e.tr_post_pct>0).all())
        self.assertFalse(load("tail").scheduled.any())

    def test_scenario_and_block_counts(self):
        z=load("scenario_cycles")
        self.assertEqual(z.groupby(["stage","fee_bp","screen","carry"]).size().tolist(),[134]*16)
        self.assertTrue((self.b.valid<=5000).all())
        self.assertTrue((self.b.query("metric=='U_pp'").valid==5000).all())
        for stage,g in self.c.groupby("stage"):
            for _,row in self.b.query("stage==@stage and metric=='gap_bp'").iterrows():
                self.assertAlmostEqual(row.estimate,g.gap_bp.mean(),places=10)
            fees=load("sensitivity").query("screen=='base' and carry=='base' and stage==@stage")
            self.assertTrue(fees.sort_values("fee_bp").gap_bp.is_monotonic_decreasing)

    def test_terminal_ranges(self):
        x=load("crossings")
        z=load("terminal").merge(x,on=["stage","base"],validate="m:1")
        self.assertEqual(len(x),45)
        self.assertTrue((x.inside==(x.actual_gap_bp>0)).all())
        self.assertTrue((z.move_pct.between(z.lower_pct,z.upper_pct)==(z.gap_bp>0)).all())


if __name__=="__main__":
    unittest.main()
