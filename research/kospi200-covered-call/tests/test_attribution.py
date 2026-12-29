import unittest
import numpy as np
from src.attribution import split,call
from src.risk.lee import call as original


class Attribution(unittest.TestCase):
    def test_price(self):
        for k in (80,100,120):
            np.testing.assert_allclose(call(100,k,.3,.25,.02),original(100,k,.3,.25,.02,0))

    def test_expiry(self):
        p = split(120,125,100,1/365,0,0,0,.2,.2,19,25,2)
        self.assertAlmostEqual(p['basis'],-2)
        self.assertAlmostEqual(p['end_gap'],0)
        self.assertEqual(p['vega'],0)

    def test_only_iv(self):
        a,b = [original(100,100,.1,v,0,0)[0] for v in (.2,.4)]
        p = split(100,100,100,.1,.1,0,0,.2,.4,a,b,1)
        self.assertAlmostEqual(p['vega']+p['iv_resid'],a-b)
        self.assertAlmostEqual(p['basis'],0)
        self.assertLess(p['vega'],0)
