"""Independent reproducibility checks for R024."""
from pathlib import Path
import sys,unittest
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
import pc24 as m
from pc24 import np,pd
def read(k):return pd.read_csv(m.dest/(k+'.csv'))

@unittest.skipUnless((m.dest/'versions.json').exists(),'Build R024 first')
class TestPC24(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=read('ledger_base')
        cls.k=read('key_slopes')
    def test_hashes(self):
        for stem in ['inputs','versions']:
            for p,digest in m.json.loads((m.dest/(stem+'.json')).read_text('utf8')).items():
                self.assertEqual(m.digest(root/p),digest,p)
    def test_four_regressions_and_hac(self):
        g=self.g[self.g.valid]
        y=g.DS.values
        self.assertEqual(len(y),109)
        calendar=np.abs(np.subtract.outer(g.index.to_numpy(),g.index.to_numpy()))
        kernel=np.maximum(0,1-calendar/13)
        for model,cols in [('pc1',['PC1']),('pc2',['PC2']),('pc3',['PC3']),('pc123',m.pcs)]:
            s=self.k.query("target=='DS' and model==@model")
            X=np.c_[np.ones(len(g)),g[cols]]
            coef=np.linalg.pinv(X)@y
            t=np.linalg.pinv(X)*(y-X@coef)
            cov=t@kernel@t.T*len(y)/(len(y)-len(coef))
            self.assertEqual(s.term.tolist(),cols)
            np.testing.assert_allclose(s.beta,coef[1:],atol=1e-11)
            np.testing.assert_allclose(s.se,np.sqrt(np.diag(cov)[1:]),atol=1e-11)
            if model=='pc123':
                r=read('joint').query("universe=='base' and sample=='all' and target=='DS' and not ff and lag==12").iloc[0]
                self.assertAlmostEqual(r.wald,coef[1:]@np.linalg.solve(cov[1:,1:],coef[1:]))
                for j in range(3):
                    reduced=np.delete(X,j+1,axis=1)
                    e=y-reduced@np.linalg.pinv(reduced)@y
                    self.assertAlmostEqual(s.partial_R2.iloc[j],1-np.sum((y-X@coef)**2)/(e@e))
    def test_decomposition(self):
        p=self.k.pivot(index=['term','model'],columns='target',values='beta')
        np.testing.assert_allclose(p.D-p.S,p.DS,atol=1e-11)
        np.testing.assert_allclose(p.robust-p.weak,p.DDD,atol=1e-11)
        np.testing.assert_allclose((p.robust+p.weak)/2,p.DS,atol=1e-11)
        for row in read('variable_parts').groupby(['pc','target']).slope_part.sum().reset_index().itertuples():
            self.assertAlmostEqual(row.slope_part,p.loc[(row.pc,row.pc.lower()),row.target])
    def test_forecasts(self):
        g=self.g
        f=read('forecasts').query("universe=='base'")
        self.assertEqual((len(f),f.actual.count(),g.use.sum()),(77,73,68))
        self.assertTrue((pd.PeriodIndex(f.through,freq='M')<=pd.PeriodIndex(f.month,freq='M')-2).all())
        for row in f.itertuples():
            train=g[g.valid & (g.month<=row.through)]
            self.assertEqual(len(train),row.n)
            self.assertGreaterEqual(row.n,36)
            for k in m.core:
                cols=m.models[k]
                x=train[cols].to_numpy()
                b=np.linalg.pinv(x-x.mean(0))@(train.DS.to_numpy()-train.DS.mean())
                y=(g.loc[g.month==row.month,cols].values[0]-x.mean(0))@b+train.DS.mean()
                self.assertAlmostEqual(getattr(row,'pc'+k),y)
    def test_no_return_leakage(self):
        g=self.g.copy()
        g['H23']=0
        a,_=m.forecast(g,'check')
        g.loc[g.month>='2024-09','DS']+=.15
        b,_=m.forecast(g,'check')
        for key in ['pc1','pc2','pc3','pc123','avg','history','vol']:
            np.testing.assert_allclose(a.loc[g.month<='2024-10',key],b.loc[g.month<='2024-10',key],equal_nan=True)
        self.assertNotEqual(a.loc[g.month=='2024-11','history'].item(),b.loc[g.month=='2024-11','history'].item())
    def test_policy_and_cost(self):
        for universe in ['base','ex_electronics','equal_sector','lag1']:
            g=read('ledger_'+universe).set_index('month')
            f=read('forecasts').query("universe==@universe").set_index('month')
            for k in ['pc1','pc2','pc3','pc123','avg']:
                D=.5+.25*((f[k]-f.history)/f.vol).clip(-1,1)
                np.testing.assert_allclose(D,g.loc[f.index,k+'_deep'],atol=1e-12)
                np.testing.assert_allclose(D.expanding().mean().shift().fillna(.5),g.loc[f.index,k+'_prior_deep'],atol=1e-12)
                np.testing.assert_allclose(D.loc[g.index[g.use]].mean(),g.loc[f.index,k+'_mean_deep'])
                net=((g[k+'_deep']-.5)*g.DS-.001*(g[k+'_trade']-g.fixed_trade))
                v=read('comparisons').query("universe==@universe and model==@k and ref=='fixed' and bp==10 and lag==12 and sample=='all'")
                self.assertAlmostEqual(v.annual.item(),net.mean()*12)
    def test_attribution(self):
        by=read('pc_attribution')
        for unit in ['sector','stock']:
            gross=read(unit+'_attribution').groupby('month').gross.sum()
            np.testing.assert_allclose(by.net-by.cost,gross.loc[by.month],atol=1e-11)
        np.testing.assert_allclose(by.net-by.cost,by[[c+'_gross' for c in m.pcs]].sum(axis=1),atol=1e-11)
        np.testing.assert_allclose(by.weight_D-.5,by[[c+'_tilt' for c in m.pcs]].sum(axis=1),atol=1e-11)
    def test_loss_scores(self):
        f=read('forecasts').query("universe=='base'").dropna(subset=['actual'])
        for r in read('scores').query("universe=='base' and sample=='all'").itertuples():
            self.assertAlmostEqual(r.oos_R2,1-((f.actual-f[r.model])**2).sum()/((f.actual-f[r.ref])**2).sum())
if __name__=='__main__':unittest.main()
