"""P006/R005. Reconcile historical results, execution branches, timing and resampling."""
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.r005 import load, panel, candidate
from src.r004_match import capture

D=Path("runs/R005")


def get(name):
    return pd.read_csv(D/(name+".csv"))


class Roll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=get("cycles")
        cls.data,_=load()
        cls.p=panel(cls.data,"base")

    def test_clock_and_population(self):
        for stage,k,n in [("E",1,23),("L",3,24)]:
            b=self.c[self.c.stage==stage]
            self.assertEqual(b.base.nunique(),134)
            self.assertEqual(len(b),134)
            self.assertEqual((b.scheduled.sum(),b.executed.sum()),(25,n))
            self.assertEqual(b.status.value_counts().to_dict(),{"no_hit":103,"scheduled":25,"late":4,"no_target":2})
            ix=self.data["calendar"].index
            for row in b[b.scheduled].itertuples():
                self.assertEqual(row.order_date,ix[ix.get_loc(row.signal)+k])
                self.assertLess(ix[ix.get_loc(row.signal)+3],row.expiry)
                self.assertTrue(row.new1>row.k1 and row.new2>row.k2)
        self.assertEqual(len(self.c.query('stage=="L" and executed and order_spot<barrier')),7)

    def test_no_fill_no_charge(self):
        for _,g in get("scenario_cycles").groupby(["scenario","stage"]):
            self.assertEqual(len(g),134)
            no=g[~g.executed]
            self.assertTrue(no[["roll_cost","debit","saved","fund_extra","net_add"]].eq(0).all().all())
            np.testing.assert_allclose(no.ret,no.full5,atol=1e-13,rtol=0)
            self.assertTrue(g.loc[~g.sold5,"ret"].eq(g.loc[~g.sold5,"stock"]).all())
        self.assertEqual(self.c.query("reason=='no_trade'").shape[0],3)
        self.assertEqual(self.c.query("outcome=='L_only' and executed").stage.tolist(),["L"])

    def test_fees_and_payout(self):
        b=self.c[self.c.executed]
        np.testing.assert_allclose(b.entry_cost*b.capital,2*b.units_leg*b.s1*1e-4,atol=1e-10)
        np.testing.assert_allclose(b.roll_cost*b.capital,4*b.units_leg*b.order_spot*1e-4,atol=1e-10)
        spread=np.zeros(len(b))
        for j in ("1","2"):
            width=b["new"+j]-b["k"+j]
            spread+=np.minimum((b.st-b["k"+j]).clip(lower=0),width)/(2*b.s0)
        np.testing.assert_allclose(spread,b.saved,rtol=0,atol=1e-12)
        np.testing.assert_allclose(b.ret-b.full5,spread-(b.net_debit_pt+.0002*b.order_spot)*b.roll_growth/b.s0,
                                   rtol=0,atol=1e-11)

    def test_execution_independence(self):
        # After the early order, deleting all later order quotes must not change the early policy.
        shorter=self.data.copy()
        shorter["orders"]=shorter["orders"].query("stage=='E'")
        y=candidate(shorter,self.p,"E")
        np.testing.assert_allclose(y.ret,self.c.query("stage=='E'").ret,atol=1e-12,rtol=0)
        # A missing L order quote affects L only, with no carry, fee or new strike assigned.
        change=self.data.copy()
        o=change["orders"].copy()
        mask=(o.stage=="L") & (o.base=="2026-04-09")
        o.loc[mask,"all_ok"]=False
        change["orders"]=o
        z=candidate(change,self.p,"L").query("base=='2026-04-09'").iloc[0]
        self.assertFalse(z.executed)
        self.assertEqual(z.ret,z.full5)

    def test_cost_slope(self):
        allc=get("scenario_cycles")
        for stage in ["E","L"]:
            b=allc[allc.stage==stage]
            z=b[b.scenario=="fee0"].reset_index(drop=True)
            for fee,name in [(1,"base"),(2,"fee2"),(5,"fee5")]:
                y=b[b.scenario==name].reset_index(drop=True)
                np.testing.assert_allclose(y.ret,z.ret-y.entry_cost*y.growth-y.roll_cost_fv,atol=1e-11,rtol=0)
            net=b[b.scenario=="base"].reset_index(drop=True)
            f=b[b.scenario=="fund100"].reset_index(drop=True)
            self.assertTrue((f.fund_extra>=0).all())
            np.testing.assert_allclose(f.ret,net.ret-f.fund_extra,atol=1e-12,rtol=0)
            for row in get("fees").query("stage==@stage").itertuples():
                h=z.full5+row.fee_bp*(net.full5-z.full5)
                r=z.ret+row.fee_bp*(net.ret-z.ret)
                if row.criterion.startswith("mean"):
                    self.assertAlmostEqual((r-h).mean(),0,places=11)
                else:
                    u,d=capture(z.stock.to_numpy(),h.to_numpy())
                    U,D=capture(z.stock.to_numpy(),r.to_numpy())
                    gap=U-100-(u-100)*(100-D)/(100-d)
                    self.assertAlmostEqual(float(gap),int(row.criterion[2]),places=9)

    def test_paired_accounting(self):
        b=get("attribution")
        z=b[b.group=="both"]
        self.assertEqual(len(z),23)
        np.testing.assert_allclose(z.EL_bp,z.LE_debit_bp,rtol=0,atol=1e-9)
        self.assertAlmostEqual(b.EL_bp.mean(),get("groups").query("group!='all'").contribution_EL_bp.sum(),places=10)
        for stage,g in self.c.groupby("stage"):
            self.assertAlmostEqual(g.net_add.mean(),g.executed.mean()*g[g.executed].net_add.mean(),places=12)
            self.assertEqual(g[g.executed & (g.stock<0)].expiry.tolist(),["2024-09-12"])
        self.assertEqual(get("sensitivity").query("scenario=='clean'").executed.tolist(),[23,22])
        self.assertEqual(get("sensitivity").query("scenario=='min100'").executed.tolist(),[21,19])

    def test_tail_and_mdd(self):
        a=get("tails")
        for stage in ["H","E","L","E_match","L_match"]:
            z=a[(a.policy==stage)&(a.weight>0)]
            self.assertAlmostEqual(z.weight.sum(),6.7)
            self.assertFalse(z.expiry.isin(self.c.query("executed").expiry).any())
            expected=-100*(z.weight*z.ret).sum()/6.7
            self.assertAlmostEqual(expected,get("summary").set_index("policy").at[stage,"es95"],places=10)
        nav=get("daily")
        self.assertEqual(nav.common.sum(),2681)
        self.assertEqual(len(nav),2734)
        self.assertTrue(nav.common.equals(nav[["H","E","L","E_match","L_match"]].notna().all(axis=1)))

    def test_bootstrap_rematch(self):
        # Separate iteration order and formula: on down months compare net option contributions.
        ix=np.random.default_rng(6004).integers(134,size=(5000,23))
        ix=np.concatenate([(ix[:,j,None]+np.arange(6))%134 for j in range(23)],axis=1)[:,:134]
        for stage,g in self.c.groupby("stage"):
            x=g.stock.to_numpy()[ix]
            h=g.full5.to_numpy()[ix]
            y=g.ret.to_numpy()[ix]
            q=np.where(x<0,y-x,0.).sum(axis=1)/np.where(x<0,h-x,0.).sum(axis=1)
            self.assertTrue((q>=0).all() and (q<=1+1e-12).all())
            z=x+q[:,None]*(h-x)
            gap=100*np.where(x>0,y-z,0.).sum(axis=1)/np.maximum(x,0.).sum(axis=1)
            def es(arr):
                ordered=np.sort(arr,axis=1)
                return -(ordered[:,:6].sum(axis=1)+.7*ordered[:,6])/6.7
            intervals=get("paired_intervals").query("block==6 and stage==@stage").set_index("metric")
            for key,sim in [("G_pp",gap),("q_pct",100*q),("extra_es_bp",1e4*(es(y)-es(z)))]:
                np.testing.assert_allclose(intervals.loc[key,["lo","hi"]].to_numpy(dtype=float),
                                           np.quantile(sim,[.025,.975]),atol=1e-8,rtol=0)
                self.assertEqual(intervals.at[key,"valid"],5000)


if __name__=="__main__":
    unittest.main()
