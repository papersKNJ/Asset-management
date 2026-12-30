"""R008 invariance to future information, incremental predictions and top-month impacts."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.r008 import walk,project,COLS,TOP,MODELS
from src.r007 import logistic,ridge

P=Path("runs/R008")
def read(k):
    return pd.read_csv(P/(k+".csv"))


class R008(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=read("cycles")
        cls.top=read("top_decisions")
        cls.sc=read("scores")
        cls.boot=read("bootstrap")

    def test_inputs(self):
        old=pd.read_csv("runs/R007/cycles.csv")
        for key in ["base","expiry","stage","test","forecast","paired","signal","order_date"]:
            self.assertTrue(old[key].equals(self.c[key]))
        np.testing.assert_allclose(self.c.y,old.y,rtol=0,atol=1e-10)
        for stage,g in self.c.groupby("stage"):
            self.assertEqual((len(g),g.base.nunique(),g.scheduled.sum(),g.ready.sum(),g.forecast.sum()),(134,134,25,24,16))
            self.assertEqual(g.test.sum(),15 if stage=="E" else 16)
            self.assertTrue(g[g.forecast].last_expiry.lt(g[g.forecast].signal).all())
            self.assertTrue(g[g.ready].signal.lt(g[g.ready].order_date).all())
            self.assertTrue((g[~g.ready].roll==g[~g.ready].buy).all())

    def test_prefix_blind(self):
        for _,g in self.c.groupby("stage"):
            d=g.reset_index(drop=True)
            for i in d.index[d.forecast]:
                t=d.loc[:i,COLS+["proxy","top","fee_bp"]].copy()
                t.loc[i,["fill_b","fill_r","paired"]]=False
                t.loc[i,["stock","roll","buy","y","settle_bp","cash_bp"]]=[.26,-.45,.61,-10600.,30.,-400.]
                p=walk(t).iloc[-1]
                for k in MODELS:
                    for symbol in ("p_","y_"):
                        fld=symbol+k
                        self.assertAlmostEqual(p[fld],d.loc[i,fld],places=8)
                        self.assertEqual(p["roll_"+fld],d.loc[i,"roll_"+fld])
                self.assertTrue(p.forecast and not p.test)

    def test_projection(self):
        for _,g in self.c.groupby("stage"):
            for _,t in g[g.forecast].iterrows():
                h=g[(g.expiry<t.signal)&g.paired]
                for lab,fields in [("linear",["move_iv","delta"]),("nonlinear",["move_iv","delta","proxy"])]:
                    x=h[fields].to_numpy()
                    e,v,info=project(x,h.gamma.to_numpy(),t[fields].to_numpy(float),t.gamma)
                    self.assertLess(abs(e.sum()),1e-8)
                    self.assertLess(abs(x.T@e).max(),1e-8)
                    self.assertAlmostEqual(v,t[lab+"_value"],places=8)
                    self.assertEqual(info["rank"],len(fields)+1)
                    self.assertAlmostEqual(np.median(e),t[lab+"_median"],places=9)
                for m,fields in [("B",["move_iv","delta"]),("G",["move_iv","delta","gamma"])]:
                    x=h[fields].to_numpy()
                    y=h.y.to_numpy()
                    cur=t[fields].to_numpy(float)
                    self.assertAlmostEqual(logistic(x,y,cur),t["p_"+m],places=8)
                    self.assertAlmostEqual(ridge(x,y,cur)[0],t["y_"+m],places=8)

    def test_scores(self):
        for _,s in self.sc.iterrows():
            g=self.c[self.c.test&(self.c.stage==s.stage)]
            v=g["p_"+s.model]
            win=g.y.gt(0)
            self.assertEqual(s.hits,(v.gt(.5)==win).sum())
            self.assertAlmostEqual(s.brier,((v-win)**2).mean(),places=10)
            self.assertAlmostEqual(s.auc,np.mean(v[win].to_numpy()[:,None]>v[~win].to_numpy()[None,:]),places=11)
            self.assertAlmostEqual(s.mae,(g["y_"+s.model]-g.y).abs().mean(),places=9)
        self.assertEqual((self.c.raw_gate!=self.c.proxy_gate).sum(),0)
        self.assertEqual((self.c.roll_y_B!=self.c.roll_y_G).sum(),0)

    def test_top_attribution(self):
        a=read("top_effect")
        for stage,d in self.c.groupby("stage"):
            high=d.loc[d.raw_gate].nlargest(2,"y")
            self.assertEqual(tuple(high.expiry),TOP)
            g=d[d.test&~d.top]
            key=a.query("stage==@stage and scenario=='both_fixed' and pair=='B_G'").iloc[0]
            self.assertAlmostEqual(d.loc[d.raw_gate & ~d.top,"y"].sum()/134,key.raw_bp,places=10)
            self.assertAlmostEqual(g.brier_gain_G.mean(),key.gain_brier,places=12)
            self.assertAlmostEqual(g.gain_p_G_bp.sum()/134,key.p_calendar_bp,places=10)
        self.assertTrue(a.n_months.eq(134).all())

    def test_refit_gaps_and_fallback(self):
        for stage,g in self.top.groupby("stage"):
            orig=g[g.scenario=="base"].set_index("expiry")
            fixed=g[g.scenario=="both_fixed"].set_index("expiry")
            refit=g[g.scenario=="both_refit"].set_index("expiry")
            np.testing.assert_allclose(fixed.p_G,orig.p_G,equal_nan=True)
            for t in refit.index:
                fewer=sum(t>dt for dt in TOP)
                self.assertEqual(refit.at[t,"n_train"],orig.at[t,"n_train"]-fewer)
            self.assertFalse(refit.loc[list(TOP),"test"].any())
            self.assertFalse(refit.loc[list(TOP),"roll_p_G"].any())
            self.assertFalse(refit.loc[list(TOP),"roll_p_B"].any())
            self.assertTrue((refit.loc[refit.test,"p_G"]-orig.loc[refit.test,"p_G"]).abs().max()>.001)

    def test_bootstrap(self):
        self.assertTrue((self.boot.valid+self.boot.invalid==5000).all())
        # Separate resampling implementation: draw month labels, not counts.
        n=134
        rng=np.random.default_rng(6008)
        start=rng.integers(0,n,size=(5000,23))
        j=np.hstack([(start[:,i,None]+np.arange(6))%n for i in range(23)])[:,:n]
        for stage,d in self.c.groupby("stage"):
            scores=d.brier_gain_G.to_numpy()[j]
            x=np.nanmean(scores,axis=1)
            t=self.boot.query("pair=='B_G' and block==6 and scenario=='base' and metric=='brier' and stage==@stage").iloc[0]
            np.testing.assert_allclose(np.quantile(x,[.025,.975]),[t.lo,t.hi],rtol=0,atol=1e-10)

    def test_gains_and_sensitivities(self):
        v=read("sensitivity")
        self.assertTrue(v.n_months.eq(134).all())
        self.assertTrue(read("performance").n.eq(134).all())
        for stage,g in self.c.groupby("stage"):
            item=v[(v.stage==stage)&(v.pair=="B_G")&(v.kind=="warm")&(v.key=="8")].iloc[0]
            self.assertAlmostEqual(item.gain_brier,g.brier_gain_G.mean(),places=12)
            self.assertAlmostEqual(item.p_calendar_bp,g.gain_p_G_bp.mean(),places=11)
            self.assertAlmostEqual(item.y_calendar_bp,g.gain_y_G_bp.mean(),places=11)


if __name__=="__main__":
    unittest.main()
