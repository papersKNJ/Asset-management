"""Independent checks for R026 inputs, estimates and allocations."""
import sys,unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
from pc26 import *
def read(k):return pd.read_csv(dest/(k+'.csv'))
@unittest.skipUnless((dest/'versions.json').exists(),'Build R026 first')
class TestPC26(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=read('features')
        cls.g=old.data()[0]
        cls.z=forward(cls.g,6)
        cls.f=read('forecasts').query("universe=='base' and h==6")
    def test_hashes(self):
        for file in ['versions','inputs']:
            for path,value in json.loads((dest/(file+'.json')).read_text('utf8')).items():
                self.assertEqual(digest(root/path),value,path)
    def test_book(self):
        d=read('stocks')
        self.assertEqual(len(d),5432)
        self.assertTrue(((d.available<=d.cutoff)&(d.date<=d.cutoff)&(d.cutoff<d['T'])).all())
        b=(d.weight*d.book/d.cap).groupby([d.month,d.basket]).sum().unstack()
        np.testing.assert_allclose(10*np.log((b.DR+b.DW)/(b.SR+b.SW)),self.x.G)
    def test_macro(self):
        f=old.read23('features').set_index('holding_month')
        for row in read('boundaries').query("key!='PC3'").itertuples():
            v=f.loc[f.index<row.month,row.key]
            self.assertEqual(len(v),row.n)
            self.assertAlmostEqual(row.current,f.at[row.month,row.key])
            np.testing.assert_allclose(v.quantile([1/3,2/3,.25,.75]),[row.lower,row.upper,row.q1,row.q3])
            self.assertEqual(row.side,int(row.current>row.upper)-int(row.current<row.lower))
        for k in pcs:
            for i,j in [(1,3),(4,6),(7,12)]:
                np.testing.assert_allclose(self.x[f'{k}_{i}_{j}'][j:],[self.g[k].iloc[t-j:t-i+1].mean() for t in range(j,len(self.g))])
            np.testing.assert_allclose(self.x['lag3_'+k][3:],self.g[k][:-3])
    def test_primary(self):
        p=read('primary').sort_values('p_wild')
        self.assertEqual(len(p),24)
        np.testing.assert_allclose(p.holm_wild,np.minimum(1,np.maximum.accumulate(p.p_wild.values*np.arange(24,0,-1))))
        for row in p.query('h==6').itertuples():
            a0,a1=tests[row.test]
            t=np.flatnonzero(self.z.DS.notna())
            y=self.z.DS.values[t]
            X=np.c_[np.ones(len(t)),self.x.loc[t,a0+a1]]
            q=len(a1)
            b=np.linalg.lstsq(X,y,rcond=None)[0]
            e=y-X@b
            Z=X[:,:-q]
            r=y-Z@np.linalg.pinv(Z)@y
            self.assertAlmostEqual(row.partial_R2,1-e@e/(r@r))
            U=np.linalg.pinv(X)*e
            K=np.maximum(0,1-np.abs(np.subtract.outer(t,t))/13)
            V=U@K@U.T*(len(t)/(len(t)-len(b)))
            self.assertAlmostEqual(b[-q:]@np.linalg.solve(V[-q:,-q:],b[-q:]),row.stat,places=6)
    def test_ridge(self):
        for t in self.f.iloc[::4].itertuples():
            ix=self.z.end.le(str(pd.Period(t.month,freq='M')-2))&self.z.DS.notna()
            self.assertEqual(t.n,ix.sum())
            self.assertEqual(t.through,self.z.end[ix].max())
            for name in ['level_interaction','level_add_term','level_add_delay']:
                u=self.x[design[name]].copy()
                if name=='level_interaction':
                    for k in pcs:u['gap_'+k]=(u.G-u.G[ix].mean())*(u[k]-u[k][ix].mean())
                A=(u-u[ix].mean())/u[ix].std(ddof=0).replace(0,1)
                m=u.shape[1]
                X=np.vstack([A[ix],np.eye(m)*np.sqrt(.25*t.n)])
                y=np.r_[self.z.DS[ix]-t.history,np.zeros(m)]
                b=np.linalg.lstsq(X,y,rcond=None)[0]
                self.assertAlmostEqual(getattr(t,name),t.history+A[self.x.month==t.month].values[0]@b)
    def test_maturity(self):
        z=self.z.copy()
        z.loc[z.end.ge('2025-05'),'DS']+=.52
        f=forecast(self.x.drop(columns='month'),z,6).dropna(subset=['n'])
        np.testing.assert_allclose(f.loc[f.month<='2025-06',list(design)],self.f.loc[self.f.month<='2025-06',list(design)])
        self.assertNotAlmostEqual(f.loc[f.month=='2025-07','level_add_term'].item(),self.f.loc[self.f.month=='2025-07','level_add_term'].item())
    def test_performance(self):
        f=self.f[self.f.n>=36]
        l=read('ledger').query('train==36 and h==6')
        a0=read('stock_parts6').groupby(['model','month']).part.sum()
        p=read('policies').query("universe=='base' and h==6 and train==36 and bp==10 and ref=='fixed' and sample=='all'")
        for k in design:
            b=l[l.model==k]
            w=.5+.25*np.clip((f[k]-f.history)/f.vol,-1,1)
            np.testing.assert_allclose(b.deep,np.convolve(np.r_[np.full(5,.5),w],np.ones(6)/6,mode='valid'))
            d=b[b.use]
            gross=d.gross-d.fixed_gross
            np.testing.assert_allclose(a0.loc[k],gross,atol=1e-12)
            net=gross-.001*(d.trade-d.fixed_trade)
            np.testing.assert_allclose(d.gap,net,atol=1e-12)
            self.assertAlmostEqual(12*net.mean(),p.loc[p.model==k,'annual'].item())
