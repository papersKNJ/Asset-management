"""R023 ECOS, lag alignment, covariance, timing, and forecast checks."""
import sys, unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
import macro23 as m
from macro23 import pd,np,json
def read(k):return pd.read_csv(m.dest/(k+'.csv'))

@unittest.skipUnless((m.dest/'versions.json').exists(),'Build R023 first')
class TestMacro23(unittest.TestCase):
    def test_inputs(self):
        for file in ['inputs','versions']:
            for k,v in json.loads((m.dest/(file+'.json')).read_text('utf8')).items():
                self.assertEqual(m.digest(root/k),v,k)
        self.assertEqual(len(read('sources')),18)
        self.assertEqual(read('dictionary').groupby('block').size().tolist(),[3]*5)

    def test_dates_and_spreads(self):
        s=read('loadings')
        date=pd.PeriodIndex(s.month,freq='M')
        lag=s.key.map(m.meta.lag).to_numpy()
        self.assertTrue((date-lag==pd.PeriodIndex(s.observed,freq='M')).all())
        self.assertTrue((date-lag-1==pd.PeriodIndex(s.trained_through,freq='M')).all())
        d=read('raw_monthly').set_index('month')
        for k,x in [('term',d.ten-d.one),('credit',d.aa-d.three),('fund',d.cp-d.cd)]:
            v=s[s.key==k]
            np.testing.assert_allclose(x.loc[v.observed],v.value,atol=1e-12)

    def test_future_data(self):
        d=read('raw_monthly').set_index('month')
        d.index=pd.PeriodIndex(d.index,freq='M')
        base=m.transform(d)
        for k in m.meta.index:
            v=m.meta.loc[k]
            d.loc[pd.Period('2020-05')-int(v.lag)+1:,v.inputs.split()[0]]*=1.4
        alt=m.transform(d)
        pd.testing.assert_frame_equal(base.loc[:'2020-05'],alt.loc[:'2020-05'])
        self.assertGreater(abs(alt.loc['2020-06']-base.loc['2020-06']).max(),1)
        out,_=m.score(alt.loc['2008-09':],pd.period_range('2017-05','2020-05',freq='M'))
        ref=read('pca').iloc[:len(out)]
        for k in ['pc1_score','pc1_rank','pc1_H','pc123_rank','equal_rank']:
            np.testing.assert_allclose(out[k],ref[k],atol=1e-10)

    def test_eigensystem(self):
        x=read('features').set_index('holding_month')
        self.assertFalse(x.isna().any().any())
        L=read('loadings')
        for row in read('pca').iloc[::11].itertuples():
            train=x.loc[:row.train_end]
            self.assertEqual(len(train),row.n)
            w=L[L.month==row.month].set_index('key').loc[x.columns,['w1','w2','w3']].values
            B=train.corr().to_numpy()
            np.testing.assert_allclose(w.T@w,np.eye(3),atol=1e-12)
            np.testing.assert_allclose(B@w,w*(15*np.array([row.var1,row.var2,row.var3])),atol=1e-11)
            s=((x.loc[:row.month]-train.mean())/train.std()).to_numpy()@w[:,0]
            self.assertEqual(int(s[-1]>np.quantile(s[:-1],.75)),row.pc1_H)
            self.assertAlmostEqual((s[:-1]<s[-1]).mean(),row.pc1_rank)

    def test_policy(self):
        g=read('monthly');w=read('deep_weights');v=read('ledger_base')
        h=read('pca').pc1_H
        self.assertEqual((len(g),g.valid.sum(),g.use.sum()),(115,109,103))
        np.testing.assert_allclose(w.wide__binary,.5-.25*h)
        np.testing.assert_allclose(w.wide__binary_prior,.5-.25*h.expanding().mean().shift().fillna(0))
        self.assertAlmostEqual(w.wide__binary[g.use].mean(),w.wide__binary_mean[0])
        gap=-.25*h*g.DS-.001*(v.wide__binary_turn-v.fixed_turn)
        np.testing.assert_allclose(gap,g.wide_binary_fixed,atol=1e-12)
        ep=read('episodes').query("model=='wide'")
        self.assertEqual(ep['use'].sum(),h[g.use].sum())
        for row in ep.itertuples():
            self.assertAlmostEqual(gap[~g.month.between(row.start,row.end)].mean()*12,row.omit_annual)

    def test_prediction(self):
        pred=read('forecasts')
        self.assertTrue((pd.PeriodIndex(pred.through,freq='M')<=pd.PeriodIndex(pred.month,freq='M')-2).all())
        g=read('monthly')
        x=read('pca')
        for row in pred.query("model=='rank' and target=='DS'").itertuples():
            mask=g.valid & (g.month<=row.through)
            self.assertEqual(mask.sum(),row.n)
            fit=np.polyfit(x.pc1_rank[mask],g.DS[mask],1)
            self.assertAlmostEqual(np.polyval(fit,x.pc1_rank[g.month==row.month].item()),row.prediction)

if __name__=='__main__':unittest.main()
