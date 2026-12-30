"""Boundary and empirical checks, for execution from P006."""
from pathlib import Path
import unittest
import pandas as pd
import numpy as np

from src.r001 import choose, signal, timing, valid


class Selection(unittest.TestCase):
    def test_tie_and_exact(self):
        self.assertEqual(choose(100,[99,100,102.5,105,107.5],5),([105,107.5],"selected"))

    def test_no_cap(self):
        self.assertEqual(choose(100,[102.5,105,107.5],8),([],"outside"))

    def test_first_example(self):
        self.assertEqual(choose(237.32,[245,247.5,250,252.5,255,257.5],5)[0],[247.5,250.0])

    def test_day_filter(self):
        self.assertEqual(valid(pd.Series([0,1.0,None,-1,np.inf])).tolist(),[False,True,False,False,False])

    def test_first_touch(self):
        self.assertEqual(signal([100,105,101,110],105),1)
        self.assertEqual(signal([105,103],105),0)
        self.assertIsNone(signal([104,104.99],105))

    def test_last_eligible(self):
        self.assertEqual(timing(0,4),"on_time")
        self.assertEqual(timing(0,3),"late")
        self.assertEqual(timing(None,3),"no_hit")


class Ledger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def load(file):
            return pd.read_csv(Path("runs/R001")/(file+".csv"))
        cls.e,cls.order,cls.ev,cls.day,cls.legs,cls.vol,cls.summary=map(
            load,["entries","orders","events","daily","legs","volume","summary"])

    def test_aggregate(self):
        for row in self.summary.itertuples():
            g=self.e[self.e.m==row.m]
            self.assertEqual(len(g),row.cycles)
            self.assertEqual(g.entered.sum(),row.entered)
            self.assertEqual(g.selected.sum(),row.selected)
            days=self.day[(self.day.m==row.m)&self.day.entered&(self.day.step>0)]
            self.assertEqual(len(days),row.path_days)
            self.assertEqual(days.trade_ok.sum(),row.path_trade)
            self.assertEqual(days.iv_valid.sum(),row.path_iv)
        for row in self.vol.itertuples():
            ok=self.order.query("all_ok and min_vol>=@row.min_volume")
            e,l=[set(ok[ok.stage==s].base) for s in ["E","L"]]
            self.assertEqual((len(e),len(l),len(e&l),len(e-l),len(l-e)),(row.E,row.L,row.both,row.E_only,row.L_only))
            self.assertEqual(row.neither,row.total-len(e|l))

    def test_causal_truncation(self):
        for event in self.ev.dropna(subset=["signal"]).itertuples():
            days=self.day.query("base==@event.base and m==5 and step>0 and date<=@event.signal")
            self.assertIsNone(signal(days.spot.to_list()[:-1],event.barrier))
            self.assertEqual(signal(days.spot.to_list(),event.barrier),len(days)-1)

    def test_four_contracts(self):
        self.assertTrue(self.order.distinct.eq(4).all())
        self.assertTrue(self.order.groupby("base").stage.nunique().eq(2).all())
        self.assertTrue((self.order.old_ok & self.order.new_ok).equals(self.order.all_ok))
        self.assertTrue(self.order.date.gt(self.order.signal).all())
        self.assertTrue(self.order.date.lt(self.order.expiry).all())
        self.assertFalse(self.legs.duplicated(["base","date","m","leg"]).any())

    def test_not_conditioned_on_initial_new_trades(self):
        self.assertFalse(self.e.query("base=='2026-06-11' and m==8").entered.item())
        self.assertEqual(len(self.order.query("base=='2026-06-11'")),2)

    def test_price_quality_separate(self):
        u=self.order.query("date=='2026-01-07'").iloc[0]
        self.assertTrue(u.all_ok)
        self.assertFalse(u.monotone)
        self.assertFalse(u.bounds)
        self.assertAlmostEqual(u.old2_close-u.new2_close,17.90)
        self.assertAlmostEqual(u.new2_k-u.old2_k,17.5)
