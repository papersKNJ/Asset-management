"""R016 timeline, posterior diagnostics and paired policy accounting."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from src.r016 import SCENARIOS,KEY,OCT,probs,estimate
from src.r016_diag import obj,firth
from src.r016_eval import weights,auc


def read(k,n=16):
    return pd.read_csv(Path(f"runs/R{n:03d}")/(k+".csv"))


class R016(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=read("cycles")
        cls.a=read("predictions")
        cls.s=read("performance")

    def test_synthetic(self):
        X=np.c_[np.ones(4),[0.,0.,1.,1.]]
        y=np.array([0.,1.,0.,1.])
        b=estimate(X,np.zeros(4),y,np.array([4.,1.]))
        np.testing.assert_allclose(b,[0,0])
        for sign in [1,-1]:
            v=estimate(X,np.zeros(4),np.where(X[:,1],sign==1,sign!=1),np.array([4.,1.]))
            self.assertGreater(sign*v[-1],0)
        np.testing.assert_allclose(auc(np.array([[.5,.5],[.1,.9]]),np.array([False,True])),[.5,1])

    def test_calendar(self):
        self.assertEqual(len(self.c),134*8*len(SCENARIOS))
        for (sc,st,h),g in self.c.groupby(KEY):
            omit=SCENARIOS[sc][1]
            self.assertEqual(len(g),134)
            self.assertTrue(g.expiry.is_unique)
            self.assertEqual(g.expiry.tolist()[:-1],g.base.tolist()[1:])
            q=g[g.forecast]
            self.assertEqual(g.ready.sum(),24)
            self.assertEqual(len(q),16-len(omit))
            self.assertTrue((q.last_expiry<q.signal).all() and (q.signal<q.order_date).all() and (q.order_date<q.expiry).all())
            self.assertFalse(q.expiry.isin(omit).any())
            np.testing.assert_allclose(g.y,1e4*(g.roll-g.buy),atol=1e-8,rtol=0)
            np.testing.assert_array_equal(q.low,q.rv_input<q.lo_rv)
            np.testing.assert_array_equal(q.n_prior,np.arange(8,8+len(q)))
        self.assertTrue(self.s.calendar.eq(134).all())

    def test_no_current_label(self):
        for _,g in self.c.query("scenario in ['base','oct'] and horizon==15").groupby(KEY):
            full=probs(g,"main")
            for i in g.index[g.forecast]:
                d=g.loc[:i].copy()
                d.loc[i,"high"]=not d.at[i,"high"]
                d.loc[i,["terminal","y"]]=1e6
                x=probs(d,"main")
                pd.testing.assert_frame_equal(x,full.iloc[:len(x)])

    def test_retrain(self):
        q=self.a.query("scenario in ['base','oct'] and spec=='main' and model=='plus'")
        k=["horizon","stage","expiry"]
        base=q[q.scenario=="base"].set_index(k)
        omit=q[q.scenario=="oct"].set_index(k)
        self.assertFalse(OCT in omit.index.get_level_values("expiry"))
        b=base.loc[omit.index]
        before=omit.index.get_level_values("expiry")<OCT
        np.testing.assert_allclose(b.p[before],omit.p[before])
        self.assertTrue((b.n_train[~before]==omit.n_train[~before]+1).all())
        self.assertTrue((abs(b.p0[~before]-omit.p0[~before])>1e-6).any())
        self.assertTrue((abs(b.p[~before]-omit.p[~before])>1e-6).any())

    def test_fixed_terms(self):
        a=self.a
        for col in ["l0","other","p0","upper","high","y"]:
            self.assertTrue(a.groupby([*KEY,"expiry"])[col].nunique().eq(1).all())
        np.testing.assert_allclose(a.ev,a.other-a.p*(a.l0+a.other),atol=1e-8)
        self.assertTrue((a.call==(a.p<a.cutoff)).all())
        self.assertTrue((a.filled==(a.paired&a.call)).all())
        np.testing.assert_allclose(a.gain_bp,a.filled*a.y,atol=1e-8)
        self.assertTrue(a.query("model=='down'").beta.le(1e-10).all())

    def test_r015(self):
        k=["scenario","stage","horizon","model"]
        old=read("performance",15).set_index(k)
        q=self.s.query("spec=='main' and model in ['r010','r015_asym','r015_strong'] and scenario in ['base','oct','direct_oct']")
        cur=q.assign(model=q.model.str.replace("r015_","")).set_index(k)
        for name in ["brier","logloss","fills","vs_buy_bp","up","down","es95"]:
            np.testing.assert_allclose(old.loc[cur.index,name],cur[name],atol=1e-9,rtol=0)

    def test_score_accounting(self):
        keys=[*KEY,"spec","model"]
        s=self.s.set_index(keys)
        z=read("groups").groupby(keys).sum(numeric_only=True)
        for col,key in [("contribution","brier_gain"),("vs_buy_bp","vs_buy_bp"),("events","events")]:
            np.testing.assert_allclose(z[col],s.loc[z.index,key],atol=1e-9)
        for block in [3,6,12]:
            np.testing.assert_array_equal(weights(block).sum(1),134)
        ci=read("bootstrap").set_index(keys)
        for metric,q in ci.groupby("metric"):
            np.testing.assert_allclose(q.estimate,s.loc[q.index,metric],atol=1e-10)

    def test_firth(self):
        g=self.c.query("forecast and horizon==15 and scenario=='base' and stage=='E'")
        z=g[["mom20","log60"]].to_numpy()
        z=(z-z.mean(0))/z.std(0)
        y=g.high.to_numpy(float)
        X=np.c_[np.ones(len(z)),z,g.low]
        b=np.array([.3,-.8,.7,-.5])
        args=X,np.log(g.p0/(1-g.p0)).to_numpy(),y
        err=check_grad(lambda x:obj(x,*args)[0],lambda x:obj(x,*args)[1],b)
        self.assertLess(err,2e-5)
        # Saturated two-group Firth OR with no events in the second group.
        val=firth(np.empty((8,0)),np.zeros(8),np.r_[np.ones(2),np.zeros(6)],np.repeat([0,1],4))
        self.assertAlmostEqual(val["odds_ratio"],1/9,places=6)
        f=read("firth")
        self.assertTrue(((f.lower<f.odds_ratio)&(f.odds_ratio<f.upper)).all())

    def test_exports(self):
        self.assertEqual(len(read("summary_ko")),len(self.s))
        self.assertEqual(len(read("by_expiry")),248)
        d=read("payoff")
        self.assertEqual(len(d),32)
        self.assertTrue((d.region.eq("over")==d.terminal.gt(d.upper)).all())
        np.testing.assert_allclose(d.y,d.cash_bp+d.settle_bp,atol=1e-8)
        self.assertTrue(Path("runs/R016/controls.png").is_file())


if __name__=="__main__":
    unittest.main()
