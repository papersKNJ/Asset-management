import unittest
from types import SimpleNamespace
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtri
from src.risk.es import analytic,mc_tail,scenarios


class ExpectedShortfall(unittest.TestCase):
    def test_integrals(self):
        for p in (.975,.99):
            for i,(_,es,_) in enumerate(analytic(2,.25,-.8,4,p)):
                def integrand(z):
                    cf = z-.8*(z**2-1)/6+4*(z**3-3*z)/24-.64*(2*z**3-5*z)/36
                    return [2*z,2*z+.25*z*z,cf*np.sqrt(4.125)][i]*np.exp(-z*z/2)/np.sqrt(2*np.pi)
                self.assertAlmostEqual(quad(integrand,ndtri(p),np.inf)[0]/(1-p),es,places=9)

    def test_paths(self):
        z=np.random.default_rng(42).standard_normal(100000)
        ends=np.sort(z)
        for gap in (1,7):
            x=SimpleNamespace(spot=300.,n=1.1,k1=295,k2=300,iv1=.25,iv2=.26,
                              dte=7,rate=.025,delta=.05,gamma=-.04)
            sub=scenarios(x,8,gap,np.r_[ends[:2501],ends[-2501:]])
            all_losses=scenarios(x,8,gap,np.r_[z,z])
            for j,loss in enumerate(all_losses):
                vals=loss[:len(z)]
                for p,k in ((.99,1000),(.975,2500)):
                    v,e,_=mc_tail(sub[j],k,p,len(z))
                    self.assertAlmostEqual(v,np.quantile(vals,p))
                    self.assertAlmostEqual(e,np.sort(vals)[-k:].mean())
