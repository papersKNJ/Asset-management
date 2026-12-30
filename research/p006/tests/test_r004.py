"""Regression and boundary checks for P006 R004 static + subsequent matching."""
import unittest
import tempfile
from pathlib import Path
import subprocess
import sys
import pandas as pd
import numpy as np
from src.r004_match import ratio, match, mix, capture, compare, ceiling, evaluate, trailing, draws


OUT=Path("runs/R004")


def load(name):
    return pd.read_csv(OUT/(name+".csv"))


class TestR004(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=load("scenarios").query("scenario=='base'").copy()
        cls.x=cls.p.stock.to_numpy()
        cls.h=cls.p.full5.to_numpy()

    def test_coverage(self):
        a=load("cycles")
        self.assertEqual(a.shape[0],5*134)
        self.assertEqual(a.groupby("q_pct").base.nunique().tolist(),[134]*5)
        self.assertEqual(a.groupby("q_pct").active.sum().tolist(),[0,134,134,134,134])
        s=load("summary")
        self.assertTrue(s.n.eq(134).all() and s.up_n.eq(76).all() and s.down_n.eq(58).all())
        for q,b in a.groupby("q_pct"):
            np.testing.assert_allclose(b.ret,(1-q/100)*self.x+q/100*self.h,atol=1e-12,rtol=0)
            np.testing.assert_allclose(b.per_leg*2*b.s0,b.capital*q/100,atol=1e-9,rtol=0)
        d=load("daily")
        self.assertEqual(d.nav50.isna().sum(),49)
        self.assertEqual(d.pair.sum(),2685)
        self.assertTrue(d.nav0.notna().all())
        self.assertEqual(load("post_signal").complete.sum(),27*5)

    def test_capture_and_tail(self):
        x=np.array([.1,.3,-.1,0.])
        u,d=capture(x,np.array([.1,.1,-.05,.2]))
        self.assertAlmostEqual(float(u),50.)
        self.assertAlmostEqual(float(d),50.)
        self.assertTrue(np.isnan(capture(x[:2],x[:2])[1]))
        g=load("grid")
        self.assertEqual(g.q_pct.tolist(),list(range(101)))
        for field in ("up","down"):
            np.testing.assert_allclose(g[field],np.linspace(100,g[field].iat[-1],101),atol=1e-10)
        self.assertGreater(abs(g.es95.iat[50]-(g.es95.iat[0]+g.es95.iat[100])/2),.05)
        tail=load("tails")
        for _,b in tail.groupby("q_pct"):
            self.assertAlmostEqual(b.weight.sum(),6.7)
            self.assertAlmostEqual(b.stock_weight.sum(),6.7)

    def test_no_extrapolation(self):
        np.testing.assert_allclose(ratio(80,np.array([100,90,80,79,101,np.nan])),[0,.5,1,np.nan,np.nan,np.nan])
        self.assertTrue(np.isnan(ratio(100,100)))
        self.assertTrue(np.isnan(ratio(np.nan,90)))
        self.assertAlmostEqual(float(ratio(110,105)),.5)
        for t in [77,101]:
            self.assertTrue(all(np.isnan(v) for v in match(self.x,self.h,t).values()))
        self.assertTrue(np.isnan(match(self.x,self.x,100)["q_pct"]))

    def test_exact_match_and_ceiling(self):
        z=match(self.x,self.h,90)
        self.assertAlmostEqual(float(z["down"]),90)
        self.assertAlmostEqual(float(z["q_pct"]),47.527705,places=5)
        matched=mix(self.x,self.h,z["q_pct"]/100)
        self.assertAlmostEqual(float(z["es95"]),-100*np.sort(matched.repeat(10))[:67].mean())
        policies={m:self.p[f"full{m}"].to_numpy() for m in (2,5,8)}
        self.assertEqual(ceiling(self.x,policies,90)["best_m"],5)
        self.assertEqual(ceiling(self.x,policies,75)["best_m"],2)
        self.assertTrue(np.isnan(ceiling(self.x,policies,70)["best_up"]))
        self.assertEqual(ceiling(self.x,policies,100)["best_m"],0)

    def test_history_uses_past_only(self):
        y=mix(self.x,self.h,.25)
        before=trailing(self.x,self.h,y)
        self.assertTrue(before.source.iloc[:36].eq("warmup").all())
        np.testing.assert_allclose(before.q36_pct.iloc[:36],50)
        np.testing.assert_allclose(before.q36_pct.iloc[36:],25,atol=1e-8)
        y[77:]=.1
        after=trailing(self.x,self.h,y)
        np.testing.assert_allclose(before.q36_pct.iloc[:78],after.q36_pct.iloc[:78])
        b=trailing(self.x,self.x,self.h)
        self.assertEqual(b.source.eq("fallback").sum(),98)
        np.testing.assert_allclose(b.q36_pct,50)

    def test_future_policy_roundtrip_and_ci(self):
        # Known static policy enters as a stand-in, with its original dates shuffled.
        y=load("cycles").query("q_pct==50")[["base","expiry","ret"]].sample(frac=1,random_state=1)
        point,ci,cb=evaluate(self.p,y)
        self.assertAlmostEqual(point.G_pp.item(),0.,places=9)
        self.assertAlmostEqual(point.extra_es_bp.item(),0.,places=8)
        self.assertAlmostEqual(point.q_pct.item(),50.,places=8)
        np.testing.assert_allclose(cb.ret36,cb.policy_ret,atol=1e-11)
        np.testing.assert_allclose(ci.query("metric=='G_pp'")[["lo","hi"]],0,atol=1e-9)
        self.assertEqual(ci.query("metric=='G_pp'").valid.tolist(),[5000]*3)
        with self.assertRaises(ValueError):
            evaluate(self.p,y.iloc[1:])
        with self.assertRaises(ValueError):
            evaluate(self.p,y.assign(ret=np.nan))

    def test_reestimate_q_per_sample(self):
        y=mix(self.x,self.h,.4)
        down=np.flatnonzero(self.x<0)
        y[down[0]]+=.001
        ix=draws(134)[:12]
        batch=compare(self.x[ix],self.h[ix],y[ix])
        self.assertGreater(np.ptp(batch["q_pct"]),.01)
        for i,take in enumerate(ix):
            target=y[take]
            xx=self.x[take]
            hh=self.h[take]
            q=(target-xx)[xx<0].sum()/(hh-xx)[xx<0].sum()
            self.assertAlmostEqual(q*100,batch["q_pct"][i],places=8)
            loss=lambda a:-np.sort(a.repeat(10))[:67].mean()
            self.assertAlmostEqual(1e4*(loss(target)-loss((1-q)*xx+q*hh)),batch["extra_es_bp"][i],places=7)

    def test_candidate_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            target=path/"input.csv"
            candidate=self.p[["base","expiry","scenario"]].assign(ret=mix(self.x,self.h,.625))
            candidate.to_csv(target,index=False)
            cmd=[sys.executable,"-B","-m","src.r004_candidate","--scenario","base","--candidate",str(target),"--out",str(path/"result")]
            subprocess.run(cmd,check=True,capture_output=True)
            point=pd.read_csv(path/"result/comparison.csv")
            self.assertAlmostEqual(point.q_pct.item(),62.5,places=9)
            self.assertAlmostEqual(point.G_pp.item(),0.,places=9)
            self.assertEqual(len(pd.read_csv(path/"result/matched_cycles.csv")),134)
            wrong=cmd.copy()
            wrong[5]="fee2"
            wrong[-1]=str(path/"different")
            self.assertNotEqual(subprocess.run(wrong,capture_output=True).returncode,0)
            self.assertFalse((path/"different").exists())


if __name__=="__main__":
    unittest.main()
