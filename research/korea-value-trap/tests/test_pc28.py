"""Validate R028/R029 with independent sums, weights and risk-adjusted fits."""
import sys,unittest
from pathlib import Path
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'.deps'),str(base/'src')]
from pc28 import *
def read(k,d=d28):return pd.read_csv(d/(k+'.csv'))
@unittest.skipUnless((d29/'versions.json').is_file(),'Build R028 and R029')
class TestPC28(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g,h=ff.load()
        cls.h=prev.stock_inputs(h)
    def test_hash(self):
        for folder in [d28,d29]:
            for name in ['versions','inputs']:
                for f,h in json.loads((folder/(name+'.json')).read_text('utf8')).items():
                    self.assertEqual(digest(root/f),h)
    def test_shrink(self):
        w=read('weights')
        for k in 'AB':
            for step in [25,50,75]:
                np.testing.assert_allclose(w[k+str(step)],.5+(w[k]-.5)*step/100)
    def test_attribution(self):
        z=read('attribution')
        np.testing.assert_allclose(z.net,(z.new-z.old)*z.DS+z.cost,atol=1e-12)
        np.testing.assert_allclose(z.net,z.reduce+z.expand+z.flip+z.cost,atol=1e-12)
        np.testing.assert_allclose(z.net,z.strong+z.weak+z.cost,atol=1e-12)
        for r in read('primary').itertuples():
            q=z[(z.model==r.model)&(z.ref==r.ref)]
            self.assertAlmostEqual(r.annual,12*q.net.mean())
            d=np.array([pd.Period(m,'M').ordinal for m in q.month])
            K=np.maximum(0,1-np.abs(np.subtract.outer(d,d))/13)
            e=q.net.values-q.net.mean()
            s=np.sqrt(e@K@e/len(e)/(len(e)-1))
            self.assertAlmostEqual(r.hi,12*(q.net.mean()+1.96*s))
        t=read('sensitivity')
        np.testing.assert_allclose(t.annual,t.mix+t.timing+t.cost,atol=1e-12)
    def test_caps(self):
        for c in [.05,.10,.15,.20]:
            g,h,diag=capped(self.g,self.h,c)
            p=h[h.month.isin(diag.month[diag.feasible])]
            self.assertLessEqual(p.weight.max()*.375,c+1e-10)
            x=p.groupby(['month','sector','basket']).weight.sum().unstack()
            self.assertLess(x.std(axis=1).max(),1e-9)
            np.testing.assert_allclose(x.groupby(level=0).sum(),1)
            b=(p.weight*p.book/p.cap).groupby([p.month,p.basket]).sum().unstack()
            np.testing.assert_allclose(10*np.log((b.DR+b.DW)/(b.SR+b.SW)),g.G.dropna())
            self.assertEqual(diag.feasible.sum(),97 if c==.05 else 115)
    def test_cap_regressions(self):
        for r in read('main',d29).query("model=='plus6' and term=='G' and universe!='base_on5'").itertuples():
            p=read('monthly',d29).query("universe==@r.universe").reset_index(drop=True)
            X=[];y=[]
            for i in range(len(p)-5):
                u=p.iloc[i:i+6]
                if not u.valid.all():continue
                y.append((1+u.D).prod()-(1+u.S).prod())
                X.append([1,*self.g.loc[i,pcs+av],p.G[i],*self.g.loc[i,terms],*self.g[F].iloc[i:i+6].sum()])
            self.assertEqual(len(y),r.n)
            self.assertAlmostEqual(r.coef,(np.linalg.pinv(np.array(X,float))@y)[7])
    def test_policy(self):
        v=read('policy').query("universe=='base'").set_index('model')
        for row in read('primary').itertuples():
            self.assertAlmostEqual(v.loc[row.model,'excess']-v.loc[row.ref,'excess'],row.annual)
        z=ff.read26('policies').query("h==6 and train==36 and bp==10 and sample=='all' and ref=='fixed' and universe=='base'")
        for key,k in zip('ABC',sigs):self.assertAlmostEqual(v.loc[key,'excess'],z.loc[z.model==k,'annual'].item())
