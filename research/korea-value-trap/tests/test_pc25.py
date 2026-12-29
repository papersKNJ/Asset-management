"""Independent checks for the R025 predictive and allocation pipeline."""
import sys,unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
from pc25 import *
def read(k):return pd.read_csv(dest/(k+'.csv'))
@unittest.skipUnless((dest/'versions.json').exists(),'Run R025 first')
class TestPC25(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=read('design_matrix')
        cls.z=read('outcomes').query("universe=='base'")
        cls.f=read('forecasts').query("universe=='base'")
        cls.g=cls.z.query('h==1').reset_index(drop=True)
    def test_hashes(self):
        for file in ['versions','inputs']:
            for path,value in json.loads((dest/(file+'.json')).read_text('utf8')).items():
                self.assertEqual(digest(root/path),value,path)
    def test_contiguous_outcomes(self):
        for length,n in zip(H,[109,96,80,50]):
            v=self.z[self.z.h==length]
            self.assertEqual(v.DS.count(),n)
            np.testing.assert_allclose(v.r_part+v.w_part,v.DS,atol=1e-12,equal_nan=True)
            for i,r in enumerate(v.itertuples()):
                g=self.g.iloc[i:i+length]
                if len(g)<length or g.DS.isna().any():self.assertTrue(np.isnan(r.DS))
                else:
                    self.assertAlmostEqual(r.DS,np.prod(1+g.D)-np.prod(1+g.S))
                    self.assertEqual(r.end,g.month.iloc[-1])
    def test_models(self):
        for key in primary:
            base,extra=design[key]
            for h in H:
                v=self.z[self.z.h==h].reset_index(drop=True)
                idx=v.DS.notna()
                y=v.DS[idx].values;X=np.c_[np.ones(len(y)),self.x.loc[idx,base+extra]]
                b=np.linalg.pinv(X)@y
                e=y-X@b
                u=X[:,:-len(extra)]
                r=y-u@np.linalg.pinv(u)@y
                row=read('primary').query("model==@key and h==@h").iloc[0]
                self.assertAlmostEqual(row.partial_R2,1-e@e/(r@r))
                A=np.linalg.pinv(X)*e
                t=np.flatnonzero(idx)
                K=np.maximum(0,1-np.abs(np.subtract.outer(t,t))/13)
                V=A@K@A.T*(len(y)/(len(y)-len(b)))
                q=len(extra);self.assertAlmostEqual(row.stat,b[-q:]@np.linalg.solve(V[-q:,-q:],b[-q:]),places=6)
    def test_support_and_multiplicity(self):
        v=read('primary')
        self.assertEqual(len(v),20)
        p=v.sort_values('p_wild')
        for i,r in enumerate(p.itertuples()):
            self.assertAlmostEqual(r.holm_wild,min(1,max((20-j)*p.p_wild.iloc[j] for j in range(i+1))))
        self.assertEqual(read('support').groupby('h').n.sum().tolist(),[109,96,80,50])
        self.assertEqual(read('coverage').query("universe=='base' and train==36").nonoverlap.tolist(),[73,21,8,1])
    def test_expanding_ridge(self):
        for length in H:
            z=self.z[self.z.h==length].reset_index(drop=True)
            for t in self.f[self.f.h==length].iloc[::5].itertuples():
                cutoff=str(pd.Period(t.month,freq='M')-2)
                ix=z.end.le(cutoff)&z.DS.notna()
                self.assertEqual(t.n,ix.sum())
                self.assertEqual(t.through,z.end[ix].max())
                U=self.x[pcs+av]
                Z=(U-U[ix].mean())/U[ix].std(ddof=0)
                X=np.vstack([Z[ix].values,np.eye(6)*np.sqrt(.25*t.n)])
                y=np.r_[z.DS[ix]-t.history,np.zeros(6)]
                b=np.linalg.lstsq(X,y,rcond=None)[0]
                self.assertAlmostEqual(t.level,t.history+Z.loc[z.month.eq(t.month)].values[0]@b)
    def test_new_returns_invisible(self):
        g,_=old.data();x=features(g)
        shock=g.copy()
        shock.loc[g.month>='2025-05',['DR','DW','D']]+=.13
        shock['robust']=shock.DR-shock.SR;shock['weak']=shock.DW-shock.SW
        for length in H:
            p,q=[estimates(x,forward(v,length),length) for v in [g,shock]]
            mask=p.month<='2025-06'
            np.testing.assert_allclose(p.loc[mask,list(design)],q.loc[mask,list(design)],equal_nan=True)
            self.assertNotAlmostEqual(p.loc[p.month=='2025-07','level'].item(),q.loc[q.month=='2025-07','level'].item())
    def test_sleeves(self):
        book=read('ledger').query("kind=='cohorts' and train==36 and model=='level'")
        for h in H:
            v=book[book.h==h]
            preds=self.f[(self.f.h==h)&self.f.n.ge(36)]
            weights=.5+.25*np.clip((preds.level-preds.history)/preds.vol,-1,1)
            w=np.r_[np.full(h-1,.5),weights.values]
            np.testing.assert_allclose(v.deep,np.convolve(w,np.ones(h)/h,mode='valid'))
            np.testing.assert_allclose(v.gap,v.gross-v.fixed_gross-.001*(v.turn-v.fixed_turn),equal_nan=True,atol=1e-12)
            ref=read('policies').query("universe=='base' and h==@h and kind=='cohorts' and train==36 and model=='level' and sample=='all' and bp==10 and ref=='fixed'")
            self.assertAlmostEqual(v.gap.mean()*12,ref.annual.item())
    def test_stock_ledger(self):
        v=read('ledger').query("h==6 and model=='level' and kind=='cohorts' and train==36 and use")
        for k in ['stock_parts','sector_parts']:
            a0=read(k).groupby('month').gross_part.sum()
            np.testing.assert_allclose(a0.loc[v.month],v.gross-v.fixed_gross,atol=1.e-11)
if __name__=='__main__':unittest.main()
