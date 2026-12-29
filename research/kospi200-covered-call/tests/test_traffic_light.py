import unittest
import numpy as np
import pandas as pd
from src.traffic_light import zone, windows


class TrafficLight(unittest.TestCase):
    def test_limits(self):
        self.assertEqual(zone(np.array([0,4,5,9,10,250])).tolist(),
                         ['green','green','amber','amber','red','red'])

    def test_roll_and_missing(self):
        loss=pd.Series([2.]*8+[1.]*243)
        var=pd.Series([1.]*251)
        loss[22]=var[22]=np.nan
        var[23]=np.nan
        a,w=windows(loss,var,'EW','m')
        self.assertEqual(w.exception.tolist(),[10,9])
        self.assertEqual(w.zone.tolist(),['red','amber'])
        self.assertEqual(w.missing.tolist(),[2,2])
        self.assertFalse(a.hit[24])
        self.assertTrue(a.exception[22])
