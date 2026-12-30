"""Regression tests for R014 calendar, timing, directional rules, omission and aggregate reports."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.r013 import bounds
from src.r014 import small,GRID,SCENARIOS,KEY,SPEC,AUG,MAY,SHORT,direction
from src.r014_eval import benchmark,weights

def get(k):
    return pd.read_csv(Path("runs/R014")/(k+".csv"))


class R014(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=get("cycles")
        cls.a=get("predictions")
        cls.s=get("performance")

    def test_edges_tie(self):
        small()
        self.assertEqual(len(set(map(tuple,GRID))),36)

    def test_calendar(self):
        self.assertEqual(len(self.c),134*8*len(SCENARIOS))
        for (sc,st,h),g in self.c.groupby(KEY):
            omit=SCENARIOS[sc][1]
            self.assertEqual(len(g),134)
            self.assertTrue(g.expiry.is_unique)
            self.assertEqual(g.expiry.tolist()[:-1],g.base.tolist()[1:])
            q=g[g.forecast]
            self.assertEqual(len(q),16-len(omit))
            self.assertTrue((q.last_train<q.signal).all() and (q.last_severe<q.signal).all())
            self.assertTrue((q.signal<q.order_date).all() and (q.order_date<q.expiry).all())
            self.assertFalse(q.expiry.isin(omit).any())
            for d in omit:
                self.assertFalse(q.train_dates.str.contains(d,regex=False).any())
            np.testing.assert_allclose(g.y,1e4*(g.roll-g.buy),rtol=0,atol=1e-8)
        self.assertTrue(self.s.calendar.eq(134).all())

    def test_cut_history(self):
        cols=["forecast","skew","mom","rv_input","signal","n_severe","last_severe",
              "ready","expiry","omitted","observed"]
        chosen=self.c[self.c.scenario.isin(["base","both"])]
        for _,g in chosen.groupby(KEY):
            g=g.reset_index(drop=True)
            for i in g.index[g.forecast]:
                part=g.loc[:i,cols].copy()
                part.loc[:i-1,"forecast"]=False
                part.loc[i,"observed"]=not part.at[i,"observed"]
                now=bounds(part).tail(1)
                self.assertEqual(now.train_dates.iat[0],g.at[i,"train_dates"])
                self.assertEqual(direction(now)[0],g.at[i,"direction"])

    def test_full_grid(self):
        a=self.a
        self.assertFalse(a.duplicated(["scenario",*SPEC,"expiry"]).any())
        expected=np.select([a.rv_input<a.lo_rv,a.rv_input>a.hi_rv],[a.low_pct,a.high_pct],0)/100
        np.testing.assert_allclose(a.weight,expected,rtol=0,atol=1e-10)
        np.testing.assert_allclose(a.estimate,a.start+expected*(a.l0-a.start),rtol=0,atol=1e-8)
        np.testing.assert_array_equal(a.call,a.estimate<a.break_even_loss)
        self.assertTrue(a.groupby(["scenario","stage","horizon","source","expiry"]).size().eq(36).all())
        benchmark(self.s)

    def test_omitted_vs_direct(self):
        f=get("influence")
        np.testing.assert_allclose(f.full_mean_bp,f.event_bp+f.direct_mean_bp,atol=1e-10,rtol=0)
        np.testing.assert_allclose(f.refit_mean_bp,f.training_bp+f.direct_mean_bp,atol=1e-10,rtol=0)
        np.testing.assert_allclose(f.query("removed=='may'").training_bp,0,atol=1e-10)
        k=f[(f.removed=="both")&(f.low_pct==0)&(f.high_pct==50)&(f.horizon==15)&(f.source=="linear")]
        self.assertEqual(k.refit_dates.tolist(),["2024-07-11"]*2)
        self.assertTrue(k.refit_no_top_bp.abs().lt(1e-10).all())
        v=get("leave_one").query("horizon==15 and source=='linear' and low_pct==0 and high_pct==50")
        self.assertEqual(v["drop"].nunique(),14)
        self.assertTrue(v[v["drop"]=="2024-07-11"].fills.eq(0).all())

    def test_direction_sum(self):
        z=get("by_direction")
        cols=["scenario",*SPEC]
        fields=["fills","orders","scored","mean_bp","vs_original_bp"]
        sums=z.groupby(cols)[fields].sum()
        np.testing.assert_allclose(sums,self.s.set_index(cols).loc[sums.index,fields],rtol=0,atol=1e-9)
        self.assertTrue(z[z.scored==0].mae.isna().all())

    def test_labels_and_switches(self):
        a=self.a.query("scenario=='base' and horizon==15 and source=='linear'")
        m=a[(a.expiry==MAY)&(a.stage=="E")]
        self.assertTrue(m.high.all() and not m.paired.any() and m.loss.isna().all() and m.gain_bp.eq(0).all())
        z=a.query("stage=='L' and expiry=='2026-01-08'")
        self.assertTrue(z.paired.all() and z.loss.eq(0).all())
        b=a[(a.expiry==AUG)&(a.stage=="L")]
        m=a[(a.expiry==MAY)&(a.stage=="L")]
        self.assertTrue(b.direction.eq("below").all() and m.direction.eq("above").all())
        np.testing.assert_array_equal(b.call,b.low_pct<b.cross_pct)
        np.testing.assert_array_equal(m.call,m.high_pct<m.cross_pct)
        self.assertEqual((b.call.to_numpy()&~m.call.to_numpy()).sum(),6)

    def test_resampling(self):
        v=get("bootstrap")
        for k in (3,6,12):
            self.assertTrue((weights(k).sum(1)==134).all())
        self.assertTrue(v.valid.eq(5000).all())
        j=v.merge(self.s,on=["scenario",*SPEC],validate="m:1")
        self.assertEqual(len(j),len(v))
        np.testing.assert_allclose(j.estimate,np.where(j.metric=="vs_buy",j.mean_bp,j.vs_original_bp),atol=1e-10)

    def test_exhibits(self):
        s=self.s[self.s.scenario.isin(["base","both","direct_both"])]
        k=get("summary_ko")
        for name,col in [("환매 대비(bp)","mean_bp"),("미보정 대비(bp)","vs_original_bp"),("체결","fills"),("손실 MAE(bp)","mae")]:
            np.testing.assert_allclose(k[name],s[col],atol=5.1e-7,rtol=0)
        a=self.a[self.a.scenario.isin(["base","both"])]
        b=a[pd.MultiIndex.from_frame(a[["low_pct","high_pct"]]).isin(SHORT)]
        d=get("by_expiry")
        self.assertEqual(d["만기"].tolist(),b.expiry.tolist())
        for name,col in [("적용 손실(bp)","estimate"),("예상 차이(bp)","ev"),("선택-환매(bp)","gain_bp")]:
            np.testing.assert_allclose(d[name],b[col],atol=5.1e-7,rtol=0)
