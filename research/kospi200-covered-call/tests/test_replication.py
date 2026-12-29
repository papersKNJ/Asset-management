import unittest
import numpy as np
from src.portfolio.krx import Book, Quote, select, six
from src.risk.lee import forecast, evaluate, volatilities, Z, call


class Replication(unittest.TestCase):
    def setUp(self):
        self.quotes = [Quote(3, turnover=40, volume=2, multiplier=10),
                       Quote(None, 1, volume=0)]
        self.book = Book.initial(100, self.quotes)

    def test_selection(self):
        chain = [(e,k) for e in (1,2,3) for k in (95,100,105)]
        self.assertEqual(select(100,chain,1), (2,(100,105)))
        self.assertEqual(select(110,chain,1), (2,(105,100)))
        self.assertEqual(six(.1234565), .123457)

    def test_roll(self):
        self.assertEqual(self.book, Book(1006,3,6))
        b = self.book.step(1.2,100,100,120,self.quotes,"roll",(20,15))
        self.assertEqual(b.n,2.5)
        self.assertAlmostEqual(b.idx,1207.2-52.5+3.75-5)
        self.assertAlmostEqual(b.step(1.1,120,120,132,self.quotes).eq,b.eq*1.1)
        self.assertRaises(ValueError, Quote(2).sale)

    def test_events(self):
        self.assertEqual(self.book.step(1,100,50,50,event="halt"),Book(1006,6,6))
        b = self.book.step(1,100,50,50,event="exit",settlements=(2,0))
        self.assertEqual(b,Book(1000,0,0))
        self.assertEqual(b.step(1,50,50,50,event="excluded"),b)
        self.assertEqual(b.step(1,50,50,50,self.quotes,"list"),Book(1009,6,12))

    def test_weights(self):
        x = np.zeros(250)
        x[-1] = .1
        v = volatilities(x)
        self.assertAlmostEqual(v["EW"]**2,.01/250)
        self.assertAlmostEqual(v["EWMA"]**2,.01*.06/(1-.94**250))
        self.assertRaises(ValueError,volatilities,x[:-1])

    def test_stock(self):
        row = forecast(Book(1000,0,0),100,[100,105],[.2,.2],30,1,0,0,
                       [.01,-.01]*125)["EW"]
        self.assertAlmostEqual(row["delta_gamma"],10*Z)
        self.assertAlmostEqual(row["delta_normal"],10*Z)
        self.assertAlmostEqual(row["full_mc"],10*Z,delta=.5)
        self.assertEqual(row["partial_mc"],row["full_mc"])

    def test_short_gamma(self):
        row = forecast(self.book,100,[100,105],[.2,.2],3,3,0,0,
                       [.01,-.01]*125,np.linspace(-1,1,250))["EWMA"]
        self.assertLess(row["gamma"],0)
        self.assertGreater(row["delta_gamma"],row["delta_normal"])
        self.assertTrue(np.isfinite(row["cornish_fisher"]))
        self.assertAlmostEqual(row["full_mc"],10.06*Z*.01*100 -
                               1.5*sum(call(100,k,3/365,.2,0,0)[0] for k in (100,105)),delta=.5)

    def test_breach(self):
        self.assertEqual(evaluate([100,98,94],[2,2]),
                         dict(n=2,breaches=1,PF=.5,AM=2,PV=0))

    def test_panel(self):
        from src.risk.lee import diagnostics
        panel = dict(delta_gamma=[1], cornish_fisher=[2], partial_mc=[2], full_mc=[3])
        result = diagnostics(panel,[100,100])["full_mc"]
        self.assertEqual(result["RMSRB"],50)
        self.assertAlmostEqual(result["LR"],-2*np.log(.99))
