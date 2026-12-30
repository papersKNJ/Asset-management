"""R013 regression tests against the frozen inputs, costs, masks, and paths."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.r013 import AUG,MAY,KEY,bounds,predict,small,OMIT
from src.r013_eval import GROUP,blocks

def read(k,n=13):
    return pd.read_csv(Path(f"runs/R{n:03d}")/(k+".csv"))


class R013(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=read("cycles")
        cls.a=read("predictions")
        cls.s=read("comparison")
        cls.b=cls.c.query("scenario=='base'")
        cls.r=cls.a.query("scenario=='base'")

    def test_frozen(self):
        for tag,src in [("base","cycles"),("aug","refit")]:
            a=self.c[self.c.scenario==tag]
            old=read(src,12)
            self.assertEqual(a.expiry.tolist(),old.expiry.tolist())
            for k in ["L_linear","L_positive","other","p","p0","l0","high","loss","y","call_linear","call_positive"]:
                np.testing.assert_allclose(a[k],old[k],rtol=0,atol=1e-8,equal_nan=True)
        for _,g in self.c.groupby(KEY):
            self.assertTrue(g.expiry.is_unique and len(g)==134)
            self.assertEqual(g.expiry.tolist()[:-1],g.base.tolist()[1:])
            self.assertTrue((g.last_train[g.forecast]<g.signal[g.forecast]).all())
            self.assertTrue((g.last_severe[g.forecast]<g.signal[g.forecast]).all())

    def test_small_ties_and_edges(self):
        small()
        g=self.b.query("stage=='E' and horizon==10").reset_index(drop=True)
        i=g.index[g.forecast][0]
        d=g[["forecast","skew","mom","rv_input","signal","n_severe","last_severe","ready","expiry","omitted","observed"]].loc[:i].copy()
        for col in ["skew","mom","rv_input"]:
            d.loc[i,col]=d.loc[:i-1].query("observed")[col].max()
        self.assertEqual(bounds(d).at[i,"out_n"],0)
        d.loc[i,"mom"]+=.00001
        self.assertEqual(bounds(d).at[i,"out_n"],1)

    def test_timing_delete_suffix(self):
        cols=["forecast","skew","mom","rv_input","signal","n_severe","last_severe","ready","expiry","omitted","observed"]
        rows={(u.stage,u.horizon,u.expiry,u.source,u.rule):u.ev for u in self.r.itertuples()}
        for _,group in self.b.groupby(KEY):
            g=group.reset_index(drop=True)
            for i in g.index[g.forecast]:
                h=g.loc[:i,cols].copy()
                h.loc[:i-1,"forecast"]=False
                h.loc[i,"observed"]=not h.at[i,"observed"]
                check=bounds(h)
                self.assertEqual(check.at[i,"train_dates"],g.at[i,"train_dates"])
                self.assertEqual(check.at[i,"out_n"],g.at[i,"out_n"])
                self.assertEqual(check.at[i,"out_rv"],g.at[i,"out_rv"])
                for rule in ("outside","mix50"):
                    now=g.loc[i:i].copy()
                    now[["out_n","out_rv"]]=check.loc[i:i,["out_n","out_rv"]]
                    now[["loss","y","terminal"]]=12345.
                    for src in ("linear","positive"):
                        st,n,day=g.stage.iat[i],g.horizon.iat[i],g.expiry.iat[i]
                        expected=rows[(st,n,day,src,rule)]
                        self.assertAlmostEqual(predict(now,src,rule)[3][0],expected,places=7)

    def test_predictions(self):
        for _,g in self.a.groupby([*KEY,"source","expiry"]):
            self.assertEqual(len(g),9)
            self.assertEqual(g[g.rule!="r010"].p.nunique(),1)
            self.assertEqual(g.l0.nunique(),1)
            self.assertEqual(g.other.nunique(),1)
        q=self.a
        np.testing.assert_allclose(q.L,q.start+(q.l0-q.start)*q.weight,atol=1e-8,rtol=0)
        np.testing.assert_array_equal(q.call,q.L<q.threshold)
        k=q[q.rule=="outside"]
        np.testing.assert_array_equal(k.weight,k.out_n.gt(0).astype(int))
        self.assertTrue(self.r.query("rule=='anchor'").ev.lt(0).all())
        self.assertTrue(self.r.query("rule=='original' and call").out_rv.eq(1).all())

    def test_no_fill_and_true_zero(self):
        m=self.r[self.r.expiry==MAY]
        e=m[m.stage=="E"]
        self.assertTrue(e.high.all() and e.loss.isna().all() and not e.paired.any())
        self.assertTrue(e.ae.isna().all() and e.gain_bp.eq(0).all())
        z=self.r.query("stage=='L' and expiry=='2026-01-08'")
        self.assertTrue(len(z)>0 and z.high.all() and z.loss.eq(0).all() and z.test_loss.all())
        self.assertTrue(self.r[self.r.expiry==AUG].ae.isna().all())
        self.assertFalse(self.b.loc[self.b.expiry>MAY,"ready"].any())

    def test_direct_and_retrain(self):
        j=read("influence")
        np.testing.assert_allclose(j.base_bp,j.contribution_bp+j.direct_bp,rtol=0,atol=1e-10)
        np.testing.assert_allclose(j.refit_bp,j.training_bp+j.direct_bp,rtol=0,atol=1e-10)
        self.assertTrue((j.calendar==134).all())
        for case,dates in OMIT.items():
            g=self.c[self.c.scenario==case]
            self.assertFalse(g.loc[g.expiry.isin(dates),"forecast"].any())
            for d in dates:
                self.assertFalse(g.train_dates.dropna().str.contains(d,regex=False).any())
        u=j[j.removed=="may"]
        np.testing.assert_allclose(u.refit_mae,u.direct_mae,rtol=0,atol=1e-9)
        np.testing.assert_allclose(u.refit_bp,u.direct_bp,rtol=0,atol=1e-10)
        np.testing.assert_allclose(j[j.removed=="aug"].direct_mae,j[j.removed=="aug"].base_mae,rtol=0,atol=1e-9)

    def test_r012_fees_and_base(self):
        prior=read("sensitivity",12)
        for k,key in (("base","main"),("fee0","0"),("fee2","2"),("fee5","5")):
            cols=["stage","horizon"]
            g=self.s.query("scenario==@k and rule=='original'").sort_values(cols+["source"])
            old=prior[prior.key==key].sort_values(cols+["method"])
            self.assertEqual(len(g),16)
            np.testing.assert_allclose(g.mean_bp,old.bp,atol=1e-8,rtol=0)
            np.testing.assert_allclose(g.mae,old.mae,atol=1e-8,rtol=0)
            np.testing.assert_array_equal(g.fills,old.fills)

    def test_paired_blocks(self):
        for k in [3,6,12]:
            self.assertTrue((blocks(k).sum(1)==134).all())
        v=read("bootstrap")
        j=v.merge(self.s,on=["scenario",*GROUP],validate="m:1")
        self.assertEqual(len(j),len(v))
        for metric,g in j.groupby("metric"):
            np.testing.assert_allclose(g.estimate,g[metric],atol=1e-9,rtol=0)
        self.assertTrue((v.loc[v.metric.str.startswith("mean"),"valid"]==5000).all())

    def test_exhibits(self):
        k=read("summary_ko")
        a=self.s.query("scenario=='base'")
        for col,ref in [("MAE(bp)","mae"),("환매 대비 월평균(bp)","mean_bp"),("롤업 체결","fills")]:
            np.testing.assert_allclose(k[col],a[ref],rtol=0,atol=5.1e-7)
        b=self.r[self.r.rule.isin(["original","mix50","outside","anchor"])]
        q=read("by_expiry")
        self.assertEqual(q["만기"].tolist(),b.expiry.tolist())
        for name,ref in [("실제 초과 손실(bp)","loss"),("적용 손실(bp)","L"),("절대오차(bp)","ae"),("선택-환매(bp)","gain_bp")]:
            np.testing.assert_allclose(q[name],b[ref],rtol=0,atol=5.1e-7,equal_nan=True)
        y=read("switches")
        a=self.r.query("rule=='original' and call")
        np.testing.assert_allclose(y["환매 전환 기준값 비중(%)"],a.lambda_cross*100,rtol=0,atol=5.1e-7)
