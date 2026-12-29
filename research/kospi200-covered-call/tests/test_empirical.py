import unittest
import numpy as np
from src.empirical import greeks
from src.risk.lee import call

class Sensitivities(unittest.TestCase):
    def test_finite_differences(self):
        for s in [250,270,300]:
            def price(spot=s,t=.075,v=.24,r=.03):
                return call(spot,270,t,v,r,0.)[0]
            _,d,g,v,th,r = greeks(s,270,.075,.24,.03)
            h = .01
            z = 1e-5
            calc = [(price(s+h)-price(s-h))/(2*h),
                    (price(s+h)+price(s-h)-2*price())/h**2,
                    (price(v=.24+z)-price(v=.24-z))/(200*z),
                    (price(t=.075-z)-price(t=.075+z))/(730*z),
                    (price(r=.03+z)-price(r=.03-z))/(200*z)]
            np.testing.assert_allclose(calc,[d,g,v,th,r],atol=1e-7)
