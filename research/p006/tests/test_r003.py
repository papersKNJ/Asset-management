"""R003 checks against the actual result files, not mocked inputs."""
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import norm
from src.r003 import REF

OUT=Path("runs/R003")


def load(name):
    return pd.read_csv(OUT/(name+".csv"))


class TestDaily(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=load("panel")

    def test_positions_and_clock(self):
        a=self.a
        b=pd.read_csv("runs/R002/daily.csv").query("m!=0 and not end")
        keys=["base","date","m"]
        self.assertEqual(len(a),7797)
        self.assertEqual(a.base.nunique(),134)
        self.assertEqual(a.date.nunique(),2599)
        daily=load("daily")
        self.assertEqual(len(daily),2599)
        for m in (2,5,8):
            sample=a[a.m==m].sort_values("date")
            self.assertEqual(sample.date.tolist(),daily.date.tolist())
            np.testing.assert_allclose(sample.E*100,daily[f"otm{m}_delta_pct"])
            np.testing.assert_allclose(sample.G,daily[f"otm{m}_G"])
        self.assertEqual(len(a.merge(b[keys],on=keys,validate="1:1")),len(b))
        self.assertTrue((a.dte>0).all() and (a.next_date<=a.expiry).all())
        self.assertTrue(a[a.step==1].date.eq(a[a.step==1].entry).all())
        for k in ["E","G","delta_net","gamma_net"]:
            expected=a.groupby(["base","m"])[k].diff()
            np.testing.assert_allclose(expected,a["change_"+k],atol=1e-11)
        cyc=pd.read_csv("runs/R002/cycles.csv").query("m!=0")
        y=a.merge(cyc[["base","m","per_leg","sold"]],on=["base","m"],validate="m:1",suffixes=("","_old"))
        self.assertTrue(y.sold.eq(y.sold_old).all())
        np.testing.assert_allclose(y.per_leg,y.per_leg_old,atol=1e-12)
        self.assertTrue((a.groupby(["base","m"]).step.max()==a.groupby(["base","m"]).size()).all())

    def test_availability(self):
        a=self.a
        stock=a[~a.sold]
        self.assertEqual(len(stock),134)
        np.testing.assert_allclose(stock.E,1)
        np.testing.assert_allclose(stock.G,0)
        np.testing.assert_allclose(stock.stress_loss_bp,200)
        for name in ["E","G","delta_net","gamma_net","gamma_loss_bp","stress_loss_bp"]:
            self.assertTrue(a[name].notna().equals(a.valid))
        self.assertEqual(a.groupby("m").valid.sum().tolist(),[2462,2499,2360])
        self.assertTrue((a.valid==(~a.sold|(a.iv_valid1.eq(True)&a.iv_valid2.eq(True)))).all())
        self.assertEqual(a.common_valid.sum(),2226*3)
        self.assertEqual((a.common&a.common_valid).sum(),2163*3)
        self.assertTrue((a.pairs>=3).all())
        self.assertTrue((a.G.dropna()<=0).all())
        np.testing.assert_allclose(-a.G/2,a.gamma_loss_bp,atol=1e-11)

    def test_external_run(self):
        s=self.a.query("m==5")
        d=pd.read_csv(REF/"daily.csv")
        b=s.merge(d[["date","A","F"]],on="date",validate="1:1",suffixes=("","_ref"))
        self.assertEqual(len(b),2599)
        self.assertLess((b.A-b.prepaid).abs().max(),1e-9)
        self.assertLess((b.F-b.F_ref).abs().max(),1e-9)
        leg=pd.read_csv(REF/"legs.csv")
        for k in ["1","2"]:
            g=s[s.valid].merge(leg.query("iv_source=='krx'"),left_on=["date","k"+k,"expiry"],
                               right_on=["date","strike","expiry"],validate="1:1")
            self.assertEqual(len(g),2499)
            for col in ["delta","gamma"]:
                self.assertLess((g[col]-g[col+k]).abs().max(),1e-10)
            np.testing.assert_allclose(g.iv,g["iv"+k]/100,atol=1e-12)
        print("P002 R011: F max abs =", (b.F-b.F_ref).abs().max(), "matched legs = 4998")

    def test_bump_reprice(self):
        a=self.a.query("sold and valid")
        disc=np.exp(-a.rate*a.dte/365)
        # Reprice independently in forward coordinates. Spot and prepaid forward
        # move proportionally. Cash cancels under instantaneous spot shocks.
        def value(dx):
            f=a.F*(1+dx)
            result=1+dx
            for k in ["1","2"]:
                K=a["k"+k]
                w=a["iv"+k]*np.sqrt(a.dte/365)/100
                d2=np.log(f/K)/w-.5*w
                premium=disc*(f*norm.cdf(d2+w)-K*norm.cdf(d2))
                result=result-a.per_leg*premium/a.stock_value
            return result
        h=5e-5
        m2,m1,zero,p1,p2=[value(t*h) for t in [-2,-1,0,1,2]]
        E=(m2-8*m1+8*p1-p2)/(12*h)
        G=(-m2+16*m1-30*zero+16*p1-p2)/(12*h*h)
        errE=(E-a.E).abs().max()
        errG=(G-a.G).abs().max()
        print("Five-point repricing:",len(a),"max abs errors E, G =",errE,errG)
        self.assertLess(errE,1e-7)
        self.assertLess(errG,1e-5)
        for bump,name in [(-2,"dn2"),(-1,"dn1"),(1,"up1"),(2,"up2")]:
            np.testing.assert_allclose(1e4*(value(bump/100)-zero),a[name+"_pnl_bp"],atol=1e-8)

    def test_entry_controls(self):
        w=load("entry5")
        self.assertEqual(w.shape[0],134)
        self.assertEqual(w.loc[~w.valid,"date"].tolist(),["2026-01-09"])
        w=w[w.valid]
        self.assertEqual(w.groupby("iv_band").size().to_dict(),{"<15":77,"15-25":44,"25+":12})
        self.assertEqual((~w.flag&w.otm.between(4,6)).sum(),74)
        self.assertTrue(w.loc[w.E<.5,"flag"].all())
        for days in (27,34):
            z=w[w.dte==days]
            np.testing.assert_allclose(z.E,z["E"+str(days)],atol=1e-12)
            np.testing.assert_allclose(z.gamma_loss_bp,z["loss"+str(days)],atol=1e-12)
            d=0
            for i in ("1","2"):
                v=w["iv"+i]*np.sqrt(days/365)/100
                d+=w.z*norm.cdf(np.log(w.F/w["k"+i])/v+v/2)
            np.testing.assert_allclose(1-w.cover*d/2,w["E"+str(days)],atol=1e-12)
        self.assertTrue((w.dE_pp<0).all())
        self.assertAlmostEqual(w.dE_pp.mean(),-2.30209,places=4)
        self.assertAlmostEqual(w.iv_diff_pp.mean(),-14.09656,places=4)

    def test_paired_and_events(self):
        a=self.a
        s=a.pivot(index=["base","date"],columns="m",values="E").dropna()
        x=(s<.5).groupby(level=0).mean()*100
        diff=x[8]-x[5]
        self.assertEqual(len(diff),134)
        self.assertEqual(((diff<0).sum(),(diff==0).sum(),(diff>0).sum()),(28,106,0))
        b=load("comparisons").query("sample=='main' and u==8 and v==5 and block==6").iloc[0]
        self.assertAlmostEqual(diff.mean(),b.diff_pp,places=10)
        self.assertLess(b.hi,0)
        five=a.query("m==5")
        first=five[five.otm<=0].groupby("base").date.min()
        self.assertEqual(len(first),31)
        self.assertEqual(first.to_dict(),five[five.event_time==0].set_index("base").date.to_dict())
        events=a[a.event_time.between(-3,3)&a.common&a.common_valid]
        full=events[events.groupby("base").m.transform("size")==21]
        matched=load("matched_event").set_index(["m","event_time"])
        self.assertEqual(full.base.nunique(),14)
        np.testing.assert_allclose(full.groupby(["m","event_time"]).E.mean()*100,matched.avg_E)
        np.testing.assert_allclose(full.groupby(["m","event_time"]).G.mean(),matched.avg_G)


if __name__=="__main__":
    unittest.main()
