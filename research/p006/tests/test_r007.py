"""R007 checks on input timing, action accounting and reporting denominators."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.r007 import walk, ridge
from src.r007_secondary import gate

P=Path("runs/R007")
def read(name):
    return pd.read_csv(P/(name+".csv"))


class TestR007(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=read("cycles")
        cls.t=read("updated_L")
        cls.stats=read("scores").set_index(["stage","rule"])

    def test_calendar_and_quantity(self):
        r=pd.read_csv("runs/R006/cycles.csv").set_index(["stage","base"])
        for stage,g in self.c.groupby("stage"):
            self.assertEqual((g.base.nunique(),g.scheduled.sum(),g.ready.sum(),g.forecast.sum()),(134,25,24,16))
            self.assertEqual(g.test.sum(),15 if stage=="E" else 16)
            s=g[g.ready]
            self.assertTrue((s["asof"]==s.signal).all() and (s.signal<s.order_date).all())
            np.testing.assert_allclose(g.keep,r.loc[stage].keep_t,equal_nan=True,atol=1e-13,rtol=0)
            np.testing.assert_allclose(g.y,r.loc[stage].prior_gap_bp,atol=1e-8,rtol=0)
            self.assertTrue((g[g.phase=="training"].action=="buy").all())
            self.assertTrue((g[~g.ready].action=="hold").all())
            self.assertTrue((g[~g.filled].chosen==g[~g.filled].H).all())
        nonfills=self.c[self.c.ready & ~self.c.filled]
        self.assertEqual(nonfills.expiry.tolist(),["2026-05-14"])
        self.assertTrue(nonfills.forecast.all() and not nonfills.test.any())

    def test_truncate_and_blind_current_outcome(self):
        for frame in [self.c.query("stage=='E'"),self.c.query("stage=='L'"),self.t]:
            d=frame.reset_index(drop=True)
            for i in d.index[d.can_score]:
                h=d.iloc[:i+1].loc[:,:"settle_bp"].copy()
                # A decision is due even if no quote ultimately arrives. Blind trade and expiry at i.
                h.loc[i,["paired","fill_r","fill_b"]]=False
                h.loc[i,["y","roll","buy","stock"]]=[9999.,-.7,.9,.8]
                now=walk(h,detailed=False).iloc[-1]
                r=d.iloc[i]
                self.assertEqual(now.action,r.action)
                self.assertEqual(now.n_train,r.n_train)
                if r.forecast:
                    self.assertLess(now.last_expiry,r["asof"])
                    self.assertAlmostEqual(now.pred,r.pred,places=8)
                    self.assertAlmostEqual(now.prob,r.prob,places=9)

    def test_known_boundary(self):
        # Constant features yield the intercept. The first decision after eight paired cases ties.
        x=np.ones((8,4))
        y=np.array([-1.,1.]*4)
        p,coef,_,_=ridge(x,y,np.ones(4)*500)
        self.assertEqual(p,0)
        self.assertTrue((coef==0).all())
        t=self.c.query("stage=='E' and paired").iloc[:9].loc[:,:"settle_bp"].copy()
        t.loc[:,["iv","dte","delta","gamma"]]=1.
        t.loc[t.index[:8],"y"]=y
        r=walk(t.reset_index(drop=True),detailed=False).iloc[-1]
        self.assertEqual((r.action,r.forecast,r.prob,r.pred),("buy",True,.5,0.))

    def test_trade_not_conditioning_order(self):
        a=self.c.query("expiry=='2026-01-08'")
        self.assertTrue((a.action=="roll").all() and a.filled.all())
        self.assertEqual(a.signal.nunique(),1)
        self.assertEqual(a.keep.nunique(),1)
        self.assertAlmostEqual(a.settle_bp.min(),a.settle_bp.max(),places=10)
        self.assertAlmostEqual(a.y.max()-a.y.min(),a.cash_bp.max()-a.cash_bp.min(),places=9)
        self.assertTrue((self.t.query("expiry=='2026-01-08'").phase=="no_features").all())
        self.assertTrue((self.t[self.t.ready]["asof"]<self.t[self.t.ready].order_date).all())
        np.testing.assert_allclose(self.t.keep,self.c.query("stage=='L'").keep,equal_nan=True)

    def test_policies(self):
        perf=read("performance")
        for stage,g in self.c.groupby("stage"):
            p=perf.query("stage==@stage").set_index("rule")
            self.assertTrue(p.n.eq(134).all())
            self.assertAlmostEqual(p.loc["ridge","vs_buy_bp"],g.loc[g.action=="roll","y"].sum()/134,places=9)
            self.assertAlmostEqual(p.loc["ridge","vs_roll_bp"],-g.loc[g.action=="buy","y"].sum()/134,places=9)
            self.assertAlmostEqual(p.loc["oracle","vs_buy_bp"],g.y.clip(lower=0).mean(),places=9)
            self.assertTrue((p.vs_buy_bp<=p.loc["oracle","vs_buy_bp"]+1e-9).all())
            self.assertLess(p.es95.max()-p.es95.min(),1e-9)

    def test_discrimination(self):
        for stage,g in self.c[self.c.test].groupby("stage"):
            for strategy,field,cutoff in [("ridge","pred",0),("logit","prob",.5)]:
                a=self.stats.loc[(stage,strategy)]
                self.assertEqual(a.hits,((g[field]>cutoff)==(g.y>0)).sum())
                pos=g.loc[g.y>0,field].to_numpy()
                neg=g.loc[g.y<0,field].to_numpy()
                self.assertAlmostEqual(a.auc,np.mean(pos[:,None]>neg[None,:]),places=12)
                self.assertAlmostEqual(a.test_buy_bp,g.loc[g[field]>cutoff,"y"].sum()/len(g),places=9)
            self.assertAlmostEqual(self.stats.loc[(stage,"logit")].brier,((g.prob-g.y.gt(0))**2).mean(),places=10)

    def test_secondary(self):
        t=read("median_rules").query("block==6")
        self.assertEqual(len(t),16)
        for k,g in self.c.groupby("stage"):
            m=g.test & (g.gamma<=gate(g))
            self.assertEqual(m.sum(),6)
            v=t.query("stage==@k and feature=='gamma' and side=='low'").iloc[0]
            self.assertAlmostEqual(v.vs_buy_bp,g.loc[m,"y"].sum()/134,places=10)
            self.assertLess(v.joint_lo,0)
            self.assertGreater(v.joint_hi,0)

    def test_scenarios(self):
        s=read("scenario_cycles")
        self.assertTrue(s.groupby(["stage","scenario","key"]).size().eq(134).all())
        b=read("bootstrap")
        self.assertTrue((b.n+b.invalid==5000).all())
        for k,g in self.c.groupby("stage"):
            q=b.query("metric=='vs_buy_bp' and stage==@k")
            np.testing.assert_allclose(q.estimate,g.vs_buy_bp.mean(),atol=1e-11,rtol=0)
            a=s.query("scenario=='diagnostic' and key=='jan26' and stage==@k")
            self.assertTrue((a.vs_buy_bp.abs()<1e-10).all())


if __name__=="__main__":
    unittest.main()
