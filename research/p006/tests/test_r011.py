"""P006/R011 timing, model arithmetic, evaluation denominators, sensitivity checks."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.r011 import baseline,fit,walk

def read(k,n=11):
    return pd.read_csv(Path(f"runs/R{n:03d}")/(k+".csv"))


class R011(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=read("cycles")
        cls.t=read("signals")
        cls.w=read("predictions",10)

    def test_calendar_and_flags(self):
        c=self.c
        self.assertEqual((len(c),c.expiry.nunique()),(268,134))
        self.assertEqual(c.groupby("stage").forecast.sum().tolist(),[16,16])
        self.assertEqual(c.groupby("stage").test_pair.sum().tolist(),[15,16])
        self.assertEqual(c.groupby("stage").test_loss.sum().tolist(),[4,5])
        self.assertEqual(c[c.forecast&c.high].expiry.nunique(),5)
        self.assertTrue(c.loc[~c.forecast,"p_full"].isna().all())
        self.assertFalse(c.loc[~c.forecast,"call_full"].any())
        self.assertTrue((c.loc[c.forecast,"last_expiry"]<c.loc[c.forecast,"signal"]).all())

    def test_reference_upper_not_post_order(self):
        for key in ("upper","p_high","ev","conditional_high"):
            np.testing.assert_allclose(self.c[key],self.w[key],equal_nan=True,atol=1e-9,rtol=0)
        h=self.c[self.c.ready]
        np.testing.assert_array_equal(h.high,h.terminal.gt(h.upper))
        jan=h.query("stage=='L' and expiry=='2026-01-08'").iloc[0]
        self.assertTrue(jan.high and jan.y>0 and jan.loss==0)
        miss=h.query("stage=='E' and expiry=='2026-05-14'").iloc[0]
        self.assertTrue(miss.high and not miss.paired and pd.isna(miss.loss))

    def test_train_only_identity(self):
        x=np.zeros((2,2))
        v,b=fit(x,np.ones(2),np.array([1.,0.]),np.zeros(2))
        self.assertEqual(v,0.)
        np.testing.assert_allclose(b,0.)
        v,_=fit(x,np.ones(2),np.ones(2))
        self.assertAlmostEqual(v,1/3)
        self.assertEqual(fit(np.zeros((0,2)),np.zeros(2),np.array([]))[0],0.)

    def test_remove_future_and_change_outcomes(self):
        for st in ["E","L"]:
            o=read("outcomes_"+st,10)
            q=self.w[self.w.stage==st].reset_index(drop=True)
            ref=self.c[self.c.stage==st].reset_index(drop=True)
            for i in q.index[q.forecast]:
                t=self.t.loc[:i].copy()
                v=o.loc[:i].copy()
                v.at[i,"terminal"]=1. if ref.at[i,"high"] else 10000.
                v.at[i,"paired"]=not o.at[i,"paired"]
                v.loc[i,["z_end","roll","buy","y","cash_bp","settle_bp","r_cost","b_cost"]]=10000.
                d,a=baseline(t,v,st,q.loc[:i])
                self.assertNotEqual(a.at[i,"high"],ref.at[i,"high"])
                m=walk(d,a,full_only=True).iloc[-1]
                for k in ("p_full","L_full","ev_full","call_full","call_size","call_prob"):
                    self.assertAlmostEqual(float(ref.at[i,k]),float(m[k]),places=7)

    def test_prob_and_severity_history(self):
        q=self.c
        for u in q[q.forecast].itertuples():
            h=q[(q.stage==u.stage)&q.ready&(q.expiry<u.signal)]
            self.assertEqual(len(h),u.n_train)
            self.assertEqual(h.observed.sum(),u.n_severe)
            self.assertEqual(h.loc[h.observed,"expiry"].max(),u.last_severe)
            self.assertAlmostEqual((h.high.sum()+1)/(len(h)+2),u.p_past)
            self.assertAlmostEqual(h.loss.mean(),u.L_past)
            for f in ("mom","rv","skew"):
                self.assertAlmostEqual(h[f].median(),getattr(u,"median_"+f))

    def test_frozen_non_event_and_policy_value(self):
        h=self.c[self.c.forecast]
        self.assertTrue(h.p_full.between(0,1).all() and h.L_full.ge(0).all())
        np.testing.assert_allclose(h.ev_full,(1-h.p_full)*h.other-h.p_full*h.L_full,atol=1e-9)
        np.testing.assert_allclose(h.ev_r010,h.ev,atol=1e-9)
        np.testing.assert_allclose(h.other*(1-h.p0),h.bp_low+h.bp_in,atol=1e-9)
        for u in read("policies").itertuples():
            g=self.c[self.c.stage==u.stage]
            sel=g["call_"+u.rule]
            r=np.where(sel,g.roll,g.buy)
            self.assertEqual(u.n,134)
            self.assertAlmostEqual(u.vs_buy_bp,1e4*(r-g.buy).sum()/134)
            self.assertAlmostEqual((u.gained-u.lost)/134,u.vs_buy_bp)

    def test_scores_use_eligible_denominators(self):
        for u in read("scores").itertuples():
            v=self.c[(self.c.stage==u.stage)&self.c.forecast]
            s=v[v.test_loss]
            p=v[v.paired]
            self.assertAlmostEqual(u.brier,((v["p_"+u.model]-v.high.astype(float))**2).sum()/len(v))
            self.assertAlmostEqual(u.mae,(s["L_"+u.model]-s.loss).abs().sum()/len(s))
            self.assertAlmostEqual(u.tail_mae,(p["cost_"+u.model]-p.tail_loss).abs().sum()/len(p))
            self.assertEqual(u.n_severe,len(s))

    def test_blocks_and_predictions(self):
        q=read("bootstrap")
        self.assertTrue((q.valid+q.invalid).eq(5000).all())
        self.assertTrue(q.query("baseline=='buy' and metric=='return_bp'").constant.all())
        for row in q.query("baseline=='r010' and metric in ['brier','mae','tail_mae']").itertuples():
            t=read("scores").set_index(["stage","model"])
            self.assertAlmostEqual(t.loc[(row.stage,"r010"),row.metric]-t.loc[(row.stage,"full"),row.metric],row.estimate)
        r=read("rank_checks")
        self.assertTrue((r.valid+r.invalid).eq(5000).all())
        for u in r.itertuples():
            h=self.c[(self.c.stage==u.stage)&self.c.forecast]
            x=h.loc[h.high,u.feature].to_numpy()[:,None]
            y=h.loc[~h.high,u.feature].to_numpy()
            self.assertAlmostEqual(u.auc,((x>y)+.5*(x==y)).mean())

    def test_robustness_and_floor(self):
        q=read("sensitivity")
        v=read("sensitivity_predictions")
        self.assertEqual(len(q),104)
        for r in q.itertuples():
            h=v[(v.stage==r.stage)&(v.key==r.key)&(v.kind==r.kind)]
            self.assertEqual((len(h),r.calendar),(r.n,134))
            self.assertAlmostEqual((h.call_full*h.y).sum()/134,r.call_full_bp)
            if r.kind=="date":
                self.assertFalse(h.expiry.eq(r.key).any())
        extra=read("rv10_refits").query("key=='base'")
        for u in extra.itertuples():
            h=v[(v.stage==u.stage)&(v.key=="rv10")&v.call_full]
            self.assertEqual((len(h),u.zero_floor),(4,1))
            self.assertAlmostEqual(u.best_bp+u.net_other_bp,u.call_full_bp)
            self.assertAlmostEqual(h.y.sum()/134,u.call_full_bp)
