"""R015 checks timing, rules, labels, loss lock, omissions, score pairing and exports."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.r015 import SCENARIOS,KEY,ALL,GROUP,COMPACT,AUG,MAY,OCT,small,walk
from src.r015_eval import weights,auc


def read(k,n=15):
    return pd.read_csv(Path(f"runs/R{n:03d}")/(k+".csv"))


class R015(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=read("cycles")
        cls.a=read("predictions")
        cls.s=read("performance")

    def test_small_edges(self):
        small()
        a=np.array([[.2,.9,.3],[.4,.4,.4],[.6,.2,.1]])
        np.testing.assert_allclose(auc(a,np.array([False,True,False])),[1,.5,.5])

    def test_calendar(self):
        self.assertEqual(len(self.c),134*8*len(SCENARIOS))
        for (sc,st,h),g in self.c.groupby(KEY):
            due=SCENARIOS[sc][1]
            self.assertEqual(len(g),134)
            self.assertTrue(g.expiry.is_unique)
            self.assertEqual(g.expiry.tolist()[:-1],g.base.tolist()[1:])
            q=g[g.forecast]
            self.assertEqual(len(q),16-len(due))
            self.assertTrue((q.last_expiry<q.signal).all() and (q.signal<q.order_date).all() and (q.order_date<q.expiry).all())
            self.assertFalse(q.expiry.isin(due).any())
            for d in due:
                self.assertFalse(q.range_dates.dropna().str.contains(d,regex=False).any())
                self.assertFalse(q.prior_dates.dropna().str.contains(d,regex=False).any())
            np.testing.assert_allclose(g.y,1e4*(g.roll-g.buy),atol=1e-8,rtol=0)
        self.assertTrue(self.s.calendar.eq(134).all())

    def test_cut_future_and_current_label(self):
        sig=read("signals",12).set_index("base")
        for _,part in self.c[self.c.scenario.isin(["base","both"])].groupby(KEY):
            g=part.reset_index(drop=True)
            for k in ("skew","mom"):
                g[k]=g.base.map(sig[k])
            for i in g.index[g.forecast]:
                d=g.loc[:i].copy()
                a=d[["high","paired"]].copy()
                a.loc[i]=~a.loc[i]
                d.loc[i,["terminal","y"]]=99999.
                res=walk(d,a,d.rv_input).iloc[-1]
                self.assertEqual(res.direction,g.at[i,"direction"])
                self.assertEqual(res.same_n,g.at[i,"same_n"])
                cols=["prob_"+k for k in ALL]
                np.testing.assert_allclose(res[cols].astype(float),g.loc[i,cols].astype(float),atol=1e-8,rtol=0)

    def test_fixed_severity(self):
        a=self.a
        groups=a.groupby([*KEY,"expiry"])
        self.assertTrue(groups.size().eq(len(ALL)).all())
        self.assertTrue(groups[["l0","upper","other","cutoff","y"]].nunique().eq(1).all().all())
        self.assertTrue(a.p.between(0,1,inclusive="neither").all())
        np.testing.assert_array_equal(a.call,a.p<a.cutoff)
        np.testing.assert_allclose(a.ev,(1-a.p)*a.other-a.p*a.l0,atol=1e-8,rtol=0)
        old=read("comparison",13).query("source=='linear' and rule in ('anchor','r010')").copy()
        old["model"]=old.rule.replace({"anchor":"r012"})
        test=old.merge(self.s,on=["scenario",*GROUP],validate="1:1")
        self.assertEqual(len(test),len(old))
        np.testing.assert_allclose(test.mean_bp,test.vs_buy_bp,atol=1e-8,rtol=0)
        np.testing.assert_array_equal(test.fills_x,test.fills_y)

    def test_asymmetry(self):
        a=self.a.query("model=='asym'")
        self.assertTrue((a[a.direction=="below"].p<=a[a.direction=="below"].p0+1e-10).all())
        self.assertTrue((a[a.direction=="above"].p>=a[a.direction=="above"].p0-1e-10).all())
        neutral=a[(a.direction=="inside")|(a.same_n==0)]
        np.testing.assert_allclose(neutral.p,neutral.p0,atol=1e-10,rtol=0)
        b=a.query("scenario=='base' and horizon==15 and stage=='L'")
        self.assertEqual((b.p<b.p0-1e-9).sum(),5)
        self.assertEqual((b.p>b.p0+1e-9).sum(),0)
        self.assertTrue(b[b.expiry==AUG].same_n.eq(0).all())

    def test_missing_fill(self):
        e=self.a.query("scenario=='base' and stage=='E'")
        x=e[e.expiry==MAY]
        self.assertTrue(x.high.all() and not x.paired.any() and x.brier.notna().all())
        self.assertTrue(x.gain_bp.eq(0).all())
        self.assertEqual(len(x),len(ALL)*4)

    def test_attribution(self):
        t=read("influence")
        np.testing.assert_allclose(t.full_vs_buy_bp,t.direct_vs_buy_bp+t.direct_bp,rtol=0,atol=1e-10)
        np.testing.assert_allclose(t.refit_vs_buy_bp,t.direct_vs_buy_bp+t.retrain_bp,rtol=0,atol=1e-10)
        np.testing.assert_allclose(t[t.removed=="may"].retrain_bp,0,atol=1e-10)
        z=read("direction")
        keys=["scenario",*GROUP]
        check=z.groupby(keys).sum(numeric_only=True)
        s=self.s.set_index(keys).loc[check.index]
        for k in ["fills","orders","n","events","vs_buy_bp"]:
            np.testing.assert_allclose(s[k],check[k],atol=1e-8,rtol=0)
        np.testing.assert_allclose(check.brier_contribution,s.gain_r010,atol=1e-8,rtol=0)

    def test_bootstrap(self):
        for i in (3,6,12):
            self.assertTrue((weights(i).sum(1)==134).all())
        v=read("bootstrap")
        j=v[v.metric!="above_minus_below"].merge(self.s,on=["scenario",*GROUP],validate="m:1")
        for metric,k in [("vs_buy_bp","vs_buy_bp"),("brier_gain_r010","gain_r010"),("brier_gain_pooled","gain_pooled")]:
            b=j[j.metric==metric]
            np.testing.assert_allclose(b.estimate,b[k],rtol=0,atol=1e-9)
        self.assertTrue(v.valid.add(v.invalid).eq(5000).all())

    def test_korean(self):
        s=self.s[self.s.scenario.isin(["base","both","direct_both","oct","triple"])]
        u=read("summary_ko")
        for field,col in [("Brier","brier"),("환매 대비 월평균(bp)","vs_buy_bp"),("R010 대비 Brier 감소","gain_r010")]:
            np.testing.assert_allclose(u[field],s[col],atol=5.1e-8,rtol=0)
        a=self.a[self.a.scenario.isin(["base","both"])&self.a.model.isin(COMPACT)]
        b=read("by_expiry")
        self.assertEqual(b["만기"].tolist(),a.expiry.tolist())
        for field,data in [("R010 고정 손실(bp)",a.l0),("모형 확률(%)",a.p*100),("손익분기 확률(%)",a.cutoff*100),("선택-환매(bp)",a.gain_bp)]:
            np.testing.assert_allclose(b[field],data,atol=5.1e-8,rtol=0)
