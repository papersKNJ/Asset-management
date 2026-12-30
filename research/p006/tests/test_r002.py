from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.r002 import es, metrics

OUT=Path("runs/R002")


class Static(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=pd.read_csv(OUT/"cycles.csv")
        cls.u=pd.read_csv(OUT/"performance.csv")
        cls.daily=pd.read_csv(OUT/"daily.csv")

    def test_first(self):
        # Aug 17 through Sep 10, 2015. Actual number of days at each lagged rate.
        g=(1+.0164/365)**8*(1+.0164*3/365)**2*(1+.0163/365)**2*(1+.0161/365)**2
        g*=(1+.016*3/365)*(1+.016/365)**3
        for m,c in [(2,1.36),(5,.19),(8,.025)]:
            z=self.x[self.x.m==m].iloc[0]
            self.assertEqual(z.entry,"2015-08-17")
            self.assertAlmostEqual(z.nav_end,1000*(249.30/249.47+(c-.0001*235.37)*g/237.32),places=8)
            self.assertEqual(z.payout,0.)

    def test_nonoverlap(self):
        self.assertEqual(self.x.groupby("m").sold.sum().tolist(),[0,132,134,129])
        self.assertTrue(self.u.n.eq(134).all())
        for m,x in self.x.groupby("m"):
            self.assertEqual(x.base.tolist()[1:],x.expiry.tolist()[:-1])
            self.assertTrue((x.base<x.entry).all() and (x.entry<x.expiry).all())
            np.testing.assert_allclose(x.capital.values[1:],x.nav_end.values[:-1],atol=1e-8,rtol=0)
            self.assertTrue(self.daily[self.daily.m==m].date.is_unique)

    def test_accounting(self):
        x=self.x
        np.testing.assert_allclose(x.ret,x.price+x.tr_resid+x.premium+x.interest-x.cost-x.payout,atol=1e-12)
        self.assertTrue(x.loc[~x.sold,["premium","cost","interest","payout","overlay"]].eq(0).all().all())
        d=self.daily.query("step==1").merge(x,on=["m","base"])
        np.testing.assert_allclose(d.nav,d.stock_value-d.cost*d.capital,atol=1e-8,rtol=0)
        n=self.daily.query("end==True")
        self.assertEqual(len(n),536)
        self.assertTrue(n.nav.notna().all())

    def test_exercise(self):
        x=self.x[self.x.sold]
        each=sum(np.maximum(x.st-k,0)*x.per_leg for k in (x.k1,x.k2))
        np.testing.assert_allclose(each,x.payout*x.capital,atol=1e-10,rtol=0)
        self.assertTrue(((x.st>x.k1)&(x.st<x.k2)).any())

    def test_flags(self):
        a=pd.read_csv(OUT/"entry_flags.csv")
        self.assertEqual((len(a),a.entry.nunique()),(7,6))
        self.assertEqual(self.x.groupby("m").flag.sum().tolist(),[0,3,3,1])
        self.assertTrue(self.u.query("scenario=='common' and m!=0").sold.eq(129).all())
        for z in a.itertuples():
            self.assertGreater(z.high_cagr_bp,0)
            self.assertLess(z.low_cagr_bp,0)
        for m,x in self.x.groupby("m"):
            k=self.u[self.u.m==m].set_index("scenario")
            for direction,sign in [("lower",-1),("higher",1)]:
                fix=x.violation.where(x.flag,0)*x.growth/(2*x.s0)*sign
                expect=1000*(1+x.ret+fix).prod()
                self.assertAlmostEqual(k.at[direction,"end"],expect,places=8)
            self.assertAlmostEqual(k.at["skip","end"],1000*(1+x.stock+x.overlay*(~x.flag)).prod(),places=8)

    def test_stats(self):
        self.assertAlmostEqual(es(-np.arange(134)),(sum(range(128,134))+.7*127)/6.7)
        self.assertTrue(np.isnan(metrics(np.array([.1]),np.array([.1]),np.array([30]))["down"]))
        base=self.u[self.u.scenario.eq("base")].set_index("m")
        for m,g in self.x.groupby("m"):
            for label,mask in [("up",g.stock>0),("down",g.stock<0)]:
                self.assertAlmostEqual(base.at[m,label],100*g[mask].ret.mean()/g[mask].stock.mean(),places=9)
        self.assertEqual(pd.read_csv(OUT/"bootstrap.csv").valid.min(),5000)

    def test_daily_omission(self):
        nav=pd.read_csv(OUT/"nav.csv",index_col=0)
        common=nav.notna().all(axis=1)
        marks=pd.read_csv(OUT/"mark_stats.csv").query("mode=='common'")
        self.assertTrue(marks.marks.eq(common.sum()).all())
        self.assertTrue(marks.pairs.eq((common&common.shift(fill_value=False)).sum()).all())
        for z in marks.itertuples():
            a=nav[str(z.m)][common].to_numpy()
            self.assertAlmostEqual(z.mdd,100*(a/np.maximum.accumulate(a)-1).min(),places=9)

    def test_prior(self):
        b=pd.read_csv(OUT/"bridge.csv")
        np.testing.assert_allclose(b.old,b.p002,rtol=0,atol=1e-11)
        y=pd.read_csv(OUT/"neighbors.csv")
        self.assertEqual(len(y),7)
        self.assertTrue(((y.vlo>=100)&(y.vhi>=100)&(y.klo<y.k1)&(y.khi>y.k2)).all())
        self.assertLess(pd.read_csv(OUT/"crossover.csv").log_diff.abs().max(),1e-10)
