"""Regression, accounting, event ordering and look-ahead checks for P006 R009."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.r009 import labels
from src.r009_predict import forecast,policy,probs,MODEL


def read(name,n=9):
    return pd.read_csv(Path(f"runs/R{n:03d}")/(name+".csv"))


class R009(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=read("paths")
        cls.c=read("cycles")
        cls.f=read("forecasts")

    def test_calendar_and_fills(self):
        a,c=self.a,self.c
        self.assertEqual((len(a),a.expiry.nunique(),a.hit.sum(),a.ready.sum()),(134,134,31,24))
        self.assertEqual(c.groupby("stage").size().tolist(),[134,134])
        self.assertEqual(c.groupby("stage").paired.sum().tolist(),[23,24])
        ref=read("cycles",7)
        pd.testing.assert_frame_equal(c[["stage","base","paired","roll","buy","y"]],
                                      ref[["stage","base","paired","roll","buy","y"]])
        np.testing.assert_allclose(c.y,10000*(c.roll-c.buy),rtol=0,atol=1e-8)
        np.testing.assert_allclose(c.y,c.cash_bp+c.settle_bp,rtol=0,atol=1e-8)
        self.assertTrue(c.loc[~c.paired,"y"].eq(0).all())
        self.assertTrue(c.loc[~c.paired,"win"].isna().all())
        self.assertTrue(a.loc[~a.hit,"draw_v"].isna().all())

    def test_boundaries(self):
        a=pd.DataFrame(dict(z_end=[np.nan,-.1,0.,.1,1.,1.01,2.],draw_v=[np.nan,0.,.5,.49,.5,.25,1.]))
        np.testing.assert_array_equal(labels(a),[-1,0,1,2,3,4,5])

    def test_ordered_paths(self):
        path=read("spot_daily")
        for r in self.a[self.a.hit].itertuples():
            x=path[path.base==r.base]
            self.assertEqual((x.date.iloc[0],x.date.iloc[-1]),(r.signal,r.expiry))
            v=(x.spot.to_numpy()/r.s_t-1)*100/r.v_pct
            np.testing.assert_allclose(v,x.z,atol=1e-11)
            self.assertAlmostEqual(max(a-min(v[i:]) for i,a in enumerate(v)),r.draw_v)
            self.assertAlmostEqual(max(v)-v[-1],r.giveback)
            self.assertLessEqual(r.draw_from,r.draw_to)
        d=read("crossings").query("ready")
        self.assertEqual((d.pre_expiry_one.sum(),d.peak_fade.sum(),d.recovered.sum()),(10,0,11))
        self.assertEqual(d.groupby("label").size().to_dict(),{1:6,2:4,3:3,4:8,5:3})

    def test_strategy_nav(self):
        nav=read("nav_daily")
        old=read("daily",5).set_index("date")
        self.assertEqual(len(nav),451)
        self.assertTrue(nav.common.equals(nav[["roll_nav","buy_nav"]].notna().all(axis=1)))
        for stage,g in nav.groupby("stage"):
            np.testing.assert_allclose(g.roll_nav,g.date.map(old[stage])/g.base.map(old[stage]),atol=1e-11,rtol=0)
        bad=self.c[self.c.paired & self.c.nav_complete.eq(False)]
        self.assertEqual([tuple(x) for x in bad[["stage","expiry","n_nav","n_dates"]].values],
                         [("L","2026-05-14",2,17)])
        for r in self.c[self.c.paired].itertuples():
            h=nav[(nav.stage==r.stage)&(nav.base==r.base)&nav.common]
            for s in ["roll","buy"]:
                v=np.r_[r.pre_nav,h[s+"_nav"]]
                self.assertAlmostEqual(v[-1]-1,getattr(r,s))
                self.assertAlmostEqual(max((1-a/max(v[:j+1]))*100 for j,a in enumerate(v)),getattr(r,s+"_mdd"))

    def test_positive_interval_and_timing(self):
        p=read("payoff")
        self.assertEqual(len(p),47)
        np.testing.assert_array_equal((p.lower_v<p.z_end)&(p.upper_v>p.z_end),p.y>0)
        np.testing.assert_allclose(p.z_end,p.z_order+p.z_after,atol=1e-10)
        self.assertTrue((p.draw_v+1e-10>=p[["draw_pre","draw_post","draw_from_positive"]].max(axis=1)).all())
        for s,g in p.groupby("stage"):
            m=g[g.band=="inside"]
            self.assertEqual(((m.draw_v>=.5).sum(),(m.draw_post>=.5).sum()),(3,2))
            self.assertEqual((m.y>0).sum(),7 if s=="E" else 6)

    def test_chronology_and_prior(self):
        for k,col,count in [("forecasts","ready",16),("all_hits","hit",23)]:
            d=read(k)
            v=d[d.forecast]
            self.assertEqual(len(v),count)
            self.assertTrue((v.last_expiry<v.signal).all())
            for m in MODEL:
                np.testing.assert_allclose(probs(v,m).sum(axis=1),1.,atol=1e-10)
            for i in v.index:
                h=d[d[col] & (d.expiry<d.signal.iat[i])]
                self.assertEqual(d.n_train.iat[i],len(h))
                freq=(np.bincount(h.label,minlength=6)+.5)/(len(h)+3)
                np.testing.assert_allclose(probs(d,"prior")[i],freq,atol=1e-10)
        self.assertTrue(self.f.loc[self.f.expiry=="2026-05-14","forecast"].item())

    def test_remove_future_and_change_current_path_prices_fill(self):
        original=read("policies")
        for i in self.f.index[self.f.forecast]:
            h=self.a.loc[:i].copy()
            h.loc[i,["z_end","draw_v"]]=[8.,5.] if h.at[i,"label"]!=5 else [-8.,1.]
            f=forecast(h)
            self.assertNotEqual(f.label.iat[i],self.f.label.iat[i])
            for model in MODEL:
                np.testing.assert_allclose(probs(f,model)[i],probs(self.f,model)[i],atol=1e-10)
            for stage,g in self.c.groupby("stage"):
                t=g.reset_index(drop=True).loc[:i].copy()
                t.loc[i,["y","roll","buy"]]=[1e4,1.,0.]
                t.at[i,"paired"]=not t.at[i,"paired"]
                o=policy(f,t).iloc[-1]
                ref=original[original.stage==stage].iloc[i]
                for model in MODEL:
                    self.assertAlmostEqual(o["exp_"+model],ref["exp_"+model])
                    self.assertEqual(o["call_"+model],ref["call_"+model])

    def test_scoring_and_policy(self):
        f=self.f[self.f.forecast]
        for m in MODEL:
            p=probs(f,m)
            score=read("scores").query("model==@m and sample=='ready' and task=='joint'").iloc[0]
            self.assertAlmostEqual(score.brier,((np.eye(6)[f.label]-p)**2).sum()/len(f))
            self.assertEqual(score.hits,(p.round(12).argmax(1)==f.label).sum())
        for stage,t in read("policies").groupby("stage"):
            self.assertEqual(t[t.call_full].expiry.tolist(),["2026-01-08"])
            diff=1e4*(np.where(t.call_full,t.roll,t.buy)-t.buy)
            observed=read("performance").query("stage==@stage and rule=='full'").vs_buy_bp.item()
            self.assertAlmostEqual(diff.sum()/134,observed)

    def test_resampling_and_matched_calendar(self):
        v=read("sensitivity")
        self.assertTrue(v.calendar.eq(134).all())
        self.assertTrue(v.joint_gain.lt(0).all())
        q=read("bootstrap")
        self.assertTrue((q.valid+q.invalid).eq(5000).all())
        u=q.query("sample=='ready' and metric=='joint_prior_brier'")
        np.testing.assert_allclose(u.estimate,v.query("kind=='main'").joint_gain.item(),atol=1e-10)
        for _,g in read("matched_forecasts").groupby(["sample","method","task"]):
            self.assertEqual(g.expiry.tolist(),self.f[self.f.forecast].expiry.tolist())

    def test_ranks_and_ties_survive_csv(self):
        s=read("scores").query("sample=='ready' and task in ['inside','deep']")
        t=read("matched_scores").query("sample=='ready' and method=='joint'")
        for k in ["hits","auc","brier"]:
            cols=["task","model"]
            np.testing.assert_allclose(s.sort_values(cols)[k],t.sort_values(cols)[k],atol=1e-11,rtol=0)
        for r in read("losses").query("model=='prior' and sample=='ready' and task=='terminal'").itertuples():
            h=self.a[self.a.ready & (self.a.expiry<r.expiry)]
            self.assertEqual(np.bincount(h.label//2,minlength=3).argmax(),r.choice)
