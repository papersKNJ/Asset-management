"""Independent checks of the frozen R022 output and expanding-window signal."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/'.deps'), str(root/'src')]
import allocation as a
from allocation import pd, np


def read(name):
    return pd.read_csv(a.dest/(name+'.csv'))


@unittest.skipUnless((a.dest/'versions.json').exists(), 'Build allocation first')
class TestAllocation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = read('monthly')

    def test_manifest(self):
        for name in ['inputs', 'versions']:
            for key, value in json.loads((a.dest/(name+'.json')).read_text('utf8')).items():
                self.assertEqual(hashlib.sha256((root/key).read_bytes()).hexdigest(), value, key)

    def test_signal_dates_and_future_shock(self):
        g = self.g
        months = pd.PeriodIndex(g.month, freq='M')
        self.assertTrue((months-3 == pd.PeriodIndex(g.train_end, freq='M')).all())
        self.assertTrue((months-2 == pd.PeriodIndex(g.observed, freq='M')).all())
        m = pd.read_csv(root/'data/processed/macro.csv')
        m.loc[m.month >= '2020-04', 'aa'] += .02
        test = a.macro(m).set_index('month').loc[g.month]
        for c in ['score', 'rank1', 'H', 'threshold']:
            np.testing.assert_allclose(test.loc[:'2020-05', c], g.loc[g.month <= '2020-05', c], atol=1e-10)
        self.assertGreater(abs(test.loc['2020-06', 'score']-g.loc[g.month == '2020-06', 'score'].item()), .01)

    def test_portfolios(self):
        g = self.g
        self.assertEqual((len(g), g.valid.sum(), g.use.sum(), g.H[g.use].sum()), (115,109,103,9))
        self.assertTrue(g.P1_net.isna().equals(~g.use))
        for active, fixed in [('P1','M1'), ('smooth','smoothM')]:
            d = g[active+'_D']
            w = g[fixed+'_D']
            np.testing.assert_allclose(w, d[g.use].mean())
            np.testing.assert_allclose(g[active+'_gross']-g[fixed+'_gross'], (d-w)*g.DS, atol=1e-12)
        np.testing.assert_allclose(g.P3-g.P2, -.125*(1-g.H)*g.QD, atol=1e-12)
        for x in [g.P3-g.P4, g.P5-g.P0]:
            np.testing.assert_allclose(x, .125*g.H*g.DDD, atol=1e-12)
        expected = -.25*g.H*g.DS-.001*(g.P1_turnover-g.P0_turnover)
        np.testing.assert_allclose(g.P1_P0, expected.where(g.use), atol=1e-12)
        np.testing.assert_allclose(g.P1_P0, g.P1_M1+g.M1_P0, atol=1e-12)

    def test_calendar_covariance(self):
        v = self.g.P1_P0
        u = (v-v.mean()).fillna(0).to_numpy()
        dist = np.abs(np.subtract.outer(np.arange(len(u)), np.arange(len(u))))
        n = v.count()
        var = u@np.maximum(0, 1-dist/13)@u/(n*(n-1))
        row = read('comparisons').query("policy=='P1' and reference=='P0' and bp==10 and lag==12").iloc[0]
        self.assertAlmostEqual(row.hi, 12*(v.mean()+1.96*np.sqrt(var)), places=12)

    def test_factor_attribution(self):
        g = self.g[self.g.use]
        fits = read('regressions')
        f = fits.query("stage=='B' and lag==12 and target=='P1_P0' and model=='FF5M'")
        X = np.c_[np.ones(len(g)), g[a.F]]
        np.testing.assert_allclose(np.linalg.pinv(X)@g.P1_P0, f.coef, atol=1e-11)
        self.assertAlmostEqual(f.contribution.sum(), g.P1_P0.mean(), places=12)
        self.assertEqual(set(f.n), {103})

    def test_expanding_prediction(self):
        f = read('forecasts')
        self.assertTrue((f.through <= f.observed).all())
        self.assertTrue((f.n >= 36).all())
        for r in f.query("model=='rank1' and target=='DS'").itertuples():
            g = self.g[self.g.month <= r.observed].dropna(subset=['DS'])
            self.assertEqual(len(g), r.n)
            b = np.polyfit(g.rank1, g.DS, 1)
            self.assertAlmostEqual(np.polyval(b, self.g.loc[self.g.month == r.month, 'rank1'].item()), r.prediction)

    def test_contribution(self):
        s = read('stock_contribution')
        self.assertFalse(s.duplicated(['month','id']).any())
        np.testing.assert_allclose(s.groupby(['month','basket']).w.sum(), 1.)
        g = self.g[self.g.use]
        for d in [s,read('sector_month')]:
            sums = d.groupby('month').sum(numeric_only=True).loc[g.month]
            np.testing.assert_allclose(sums.ds_contrib, g.DS, atol=1e-12)
            np.testing.assert_allclose(sums.continuous, g.smooth_gross-g.smoothM_gross, atol=1e-12)
            np.testing.assert_allclose(sums.binary, g.P1_gross-g.P0_gross, atol=1e-12)

    def test_two_way_fixed_effects(self):
        cols = 'deep W DW size leverage momentum H_deep H_W H_DW'.split()
        v = read('firm_input').dropna(subset=cols+['event'])
        x = np.c_[v[cols], pd.get_dummies(v.id, dtype=float), pd.get_dummies(v.month, dtype=float)]
        b = np.linalg.lstsq(x, v.event, rcond=None)[0][:len(cols)]
        result = read('panel_fe').query("target=='event'").set_index('term')
        np.testing.assert_allclose(b, result.loc[cols, 'beta'], atol=1e-8)


if __name__ == '__main__':
    unittest.main()
