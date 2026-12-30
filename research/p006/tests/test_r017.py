"""Timing, restrictions, payoff and attribution tests, R017."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.r017 import SCENARIOS,KEY,MODELS,SEP,DEC,train,small
from src.r017_eval import weights


def read(k,n=17):
    return pd.read_csv(Path(f"runs/R{n:03d}")/(k+".csv"))


class R017(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=read("cycles")
        cls.a=read("predictions")
        cls.s=read("performance")

    def test_small(self):
        small()

    def test_calendar(self):
        self.assertEqual(len(self.c),134*2*len(SCENARIOS))
        for (sc,st),g in self.c.groupby(KEY):
            omit=SCENARIOS[sc][1]
            self.assertEqual(len(g),134)
            self.assertTrue(g.expiry.is_unique)
            self.assertEqual(g.expiry.tolist()[:-1],g.base.tolist()[1:])
            q=g[g.forecast]
            self.assertEqual(g.ready.sum(),24)
            self.assertEqual(len(q),16-len(omit))
            self.assertTrue((q.last_expiry<q.signal).all() and (q.signal<q.order_date).all() and (q.order_date<q.expiry).all())
            self.assertFalse(q.expiry.isin(omit).any())
            self.assertEqual(g[g.valid].expiry.iloc[:8].tolist(),g[g.valid&~g.forecast].expiry.tolist())
            np.testing.assert_array_equal(q.n_prior,np.arange(8,8+len(q)))
            np.testing.assert_allclose(g.y,1e4*(g.roll-g.buy),atol=1e-8,rtol=0)
            self.assertTrue((q.high==(q.terminal>q.upper)).all() and (q.under==(q.terminal<q.lower)).all())
            for row in q.itertuples():
                prior=g[g.valid&(g.expiry<row.signal)]
                self.assertEqual(row.n_cond,(~prior.high).sum())
                self.assertEqual(row.n_loss,prior.loss_obs.sum())
                self.assertEqual(row.cond_dates,"|".join(prior.loc[~prior.high,"expiry"]))
                self.assertEqual(row.loss_dates,"|".join(prior.loc[prior.loss_obs,"expiry"]))
        self.assertTrue(self.s.calendar.eq(134).all())

    def test_cut_future(self):
        for _,g in self.c.query("scenario in ['base','both']").groupby(KEY):
            # At each forecast delete later cases and corrupt the current payoff and label.
            for i in g.index[g.forecast]:
                d=g.loc[:i].copy()
                d.loc[i,["high","loss_obs","under"]]=~d.loc[i,["high","loss_obs","under"]].astype(bool)
                d.loc[i,["terminal","loss_bp","y"]]=99999.
                d.loc[d.index[:-1],"forecast"]=False
                res=train(d).iloc[-1]
                for k in ("q_main","loss_main","n_cond","n_loss","q_fast","loss_fast","q_strong","loss_strong"):
                    self.assertAlmostEqual(g.at[i,k],res[k],places=6)

    def test_retrain(self):
        for st in ("E","L"):
            g=self.c[self.c.stage==st]
            base=g[g.scenario=="base"].set_index("expiry")
            for sc,dates in [("sep",[SEP]),("dec",[DEC]),("both",[SEP,DEC])]:
                x=g[(g.scenario==sc)&g.forecast].set_index("expiry")
                b=base.loc[x.index]
                before=x.index<min(dates)
                after=x.index>max(dates)
                for k in ["lower","upper","p0","h","q_main","loss_main"]:
                    np.testing.assert_allclose(x[k][before],b[k][before])
                    self.assertTrue((abs(x[k][after]-b[k][after])>1e-7).any())
                self.assertTrue((b.n_prior[after]==x.n_prior[after]+len(dates)).all())
                for date in dates:
                    for k in ("cond_dates","loss_dates","range_dates"):
                        self.assertFalse(x[k].str.contains(date,regex=False).any())

    def test_mass_ev_ledger(self):
        a=self.a
        np.testing.assert_allclose(a.p_low+a.p_in+a.p_high,1.)
        np.testing.assert_allclose(a.p_low,(1-a.p_high)*a.q,atol=1e-10)
        self.assertTrue((a[["p_low","p_high","p_in","L","G","l0"]]>0.).all().all())
        ev=a.p_in*a.G-a.p_low*a.L-a.p_high*a.l0
        np.testing.assert_allclose(a.ev,ev,atol=1e-9)
        self.assertTrue((a.call==(ev>0)).all() and (a.filled==(a.call&a.paired)).all())
        np.testing.assert_allclose(a.gain_bp,a.filled*a.y)
        self.assertTrue(a.loc[~a.paired,"tail_err_bp"].isna().all())
        self.assertTrue(a.err_bp.notna().equals(a.under&a.paired))

    def test_ablation(self):
        a=self.a
        k=[*KEY,"expiry"]
        for field in ("G","l0","upper","lower"):
            self.assertTrue(a.groupby(k)[field].nunique().eq(1).all())
        for field,models in [("p_high",["upper","joint","prob","loss"]),("L",["joint","loss"]),
                             ("L",["upper","prob"]),("p_low",["joint","prob"]),("p_low",["upper","loss"])]:
            self.assertTrue(a[a.model.isin(models)].groupby(k)[field].nunique().eq(1).all())
        self.assertEqual(len(a),len(MODELS)*self.c.forecast.sum())

    def test_r016(self):
        old=read("performance",16).query("spec=='main' and model=='plus' and horizon==15")
        new=self.s.query("model=='upper' and scenario in ['base','fee0','fee2','fee5']").set_index(KEY)
        for k in ("orders","fills","vs_buy_bp","up","down","es95"):
            np.testing.assert_allclose(old.set_index(KEY).loc[new.index,k],new[k],rtol=0,atol=1e-9)

    def test_bootstrap(self):
        k=[*KEY,"model"]
        s=self.s.set_index(k)
        ci=read("bootstrap").set_index(k)
        for block in [3,6,12]:
            np.testing.assert_array_equal(weights(block).sum(1),134)
        for metric,q in ci.groupby("metric"):
            np.testing.assert_allclose(q.estimate,s.loc[q.index,metric],atol=1e-10)
        self.assertTrue((ci.valid+ci.invalid==5000).all())

    def test_attribution(self):
        d=read("decomposition")
        self.assertTrue((d.call==(d.p_low<d.break_even_p)).all())
        self.assertTrue((d.call==(d.L<d.break_even_loss)).all())
        np.testing.assert_allclose(d.ev,d.ev_upper+d.prob_delta_ev+d.size_delta_ev,atol=1e-9)
        f=read("influence")
        np.testing.assert_allclose(f.refit_vs_buy_bp,f.full_vs_buy_bp-f.direct_effect_bp+f.retrain_effect_bp,atol=1e-9)
        a=read("october")
        np.testing.assert_allclose(a.vs_buy_bp,a.fixed_without_oct_bp+a.oct_bp,atol=1e-10)
        self.assertEqual(len(read("by_expiry")),len(d))
        self.assertEqual(len(read("summary_ko")),len(self.s))
        self.assertTrue(Path("runs/R017/lower_risk.png").is_file())


if __name__=="__main__":
    unittest.main()
