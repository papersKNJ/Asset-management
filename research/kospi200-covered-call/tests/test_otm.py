from datetime import date
import unittest
from src.portfolio.kospi200_otm import Position, select, vwap
from src.risk.lee import forecast

D, E, F = (date(2025,m,d) for m,d in [(1,9),(2,13),(3,13)])
chain = [(e,k) for e in (D,E,F) for k in (325,330,332.5,335,337.5,355,357.5)]
marks = {key: 1.5 for key in chain}
sales = {key: (400,2,100) for key in chain}


def start(reinvest=False):
    return Position.open(D,317,chain,sales,marks,capital=317,coverage=1,reinvest=reinvest)


class OTM(unittest.TestCase):
    def test_prospectus(self):
        self.assertEqual(select(D,317,chain),(E,(332.5,335)))
        self.assertEqual(select(D,300,[(E,k) for k in (312.5,315,317.5)]),(E,(315,317.5)))

    def test_hold(self):
        b = start()
        self.assertEqual((b.cash,b.idx),(2,317.5))
        next_day = date(2025,1,10)
        self.assertEqual(b.step(next_day,340,marks).strikes,b.strikes)
        self.assertEqual(start(True).cash,0)
        self.assertAlmostEqual(start(True).step(next_day,340,marks).eq,319*340/317)

    def test_roll(self):
        b = start().step(E,340,marks,monthly=chain,sales=sales,settlement=340)
        self.assertEqual((b.expiry,b.strikes),(F,(355,357.5)))
        capital = 340+2-(7.5+5)/2
        self.assertAlmostEqual(b.idx,capital+capital/340*.5)

    def test_missing(self):
        self.assertRaises(ValueError,vwap,0,0,100)
        self.assertRaises(ValueError,select,D,317,[(E,330),(F,335),(F,340)])
        self.assertRaises(ValueError,start().step,E,340,marks)

    def test_risk(self):
        b = start()
        result = forecast(b,b.spot,b.strikes,[.2,.21],(E-D).days,1,.03,.01,
                          [.01,-.01]*125,[.012,-.01]*125)
        for row in result.values():
            self.assertLess(row["gamma"],0)
            self.assertGreater(row["delta_gamma"],row["delta_normal"])
            self.assertGreater(row["full_mc"],0)
