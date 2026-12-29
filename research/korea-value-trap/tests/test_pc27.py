"""R027. Rebuild estimates independently from saved panels and upstream ledgers."""
import sys,unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
from pc27 import *
def read(k):return pd.read_csv(dest/(k+'.csv'),dtype={'id':str})
@unittest.skipUnless((dest/'versions.json').exists(),'Run R027 first')
class TestPC27(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v=read('monthly').query("universe=='base'")
        cls.p=read('firms')
        cls.s=read('slopes')
    def test_files(self):
        for k in ['inputs','versions']:
            for path,val in json.loads((dest/(k+'.json')).read_text('utf8')).items():
                self.assertEqual(digest(root/path),val,path)
    def test_spreads(self):
        for key in ['base','equal_sector','ex_electronics']:
            z=read('monthly').query('universe==@key')
            np.testing.assert_allclose(z.Dex-z.Sex,z.DS,atol=1e-13,equal_nan=True)
            np.testing.assert_allclose(z.dynamic_ex-z.fixed_ex,z.level_add_term,atol=1e-13,equal_nan=True)
            p=read26('policies').query("universe==@key and h==6 and train==36 and bp==10 and ref=='fixed' and sample=='all'")
            for y in sigs:self.assertAlmostEqual(z[y].mean()*12,p.loc[p.model==y,'annual'].item())
    def test_alpha(self):
        for name in ['level_add_term','level_add','DS','P3_P2']:
            d=self.v.dropna(subset=[name])
            x=np.c_[np.ones(len(d)),d[F]]
            y=d[name].values
            b=np.linalg.pinv(x)@y
            u=np.linalg.pinv(x)*(y-x@b)
            K=np.maximum(0,1-np.abs(np.subtract.outer(d.index.values,d.index.values))/13)
            cov=u@K@u.T*len(d)/(len(d)-7)
            t=read('timeseries').query("target==@name and model=='FF5M' and universe=='base' and sample=='all' and lag==12")
            np.testing.assert_allclose(b,t.coef,atol=1e-10)
            np.testing.assert_allclose(cov.diagonal(),t.se**2,atol=1e-12)
            self.assertAlmostEqual(t.contribution.sum(),y.mean())
    def test_betas_and_future(self):
        v=self.v.set_index('month')
        r=a.load(a.old/'tables/security.csv').pivot(index='month',columns='id',values='tr').reindex(v.index)
        h=old.data()[1].pivot(index='month',columns='id',values='tr')
        r=r.fillna(h)
        for t in self.p.dropna(subset=beta).iloc[::133].itertuples():
            i=v.index.get_loc(t.month)
            self.assertEqual(v.index[i-2],t.through)
            d=v.iloc[max(0,i-37):i-1].join(r[[t.id]]).dropna(subset=[t.id])
            self.assertEqual(len(d),t.n_beta)
            x=np.c_[np.ones(len(d)),d[F]]
            b=np.linalg.pinv(x)@(d[t.id]-d.RF).values
            np.testing.assert_allclose(b[1:],[getattr(t,k) for k in beta],atol=1e-10)
            y=r[t.id].iloc[i:i+6]
            if len(y)==6 and y.notna().all():self.assertAlmostEqual(t.tr6,(1+y).prod()-1)
            else:self.assertTrue(np.isnan(t.tr6))
    def test_cross_sections(self):
        for target in ['joint','tr6','tr_valid']:
            d=self.s.query("model=='held' and target==@target").pivot(index='month',columns='variable',values='slope')
            np.testing.assert_allclose(d.weak_DS-d.strong_DS,d.dw,atol=1e-10)
            for m in d.index[::5]:
                z=self.p.query("month==@m").dropna(subset=['basket',target,*ctrl])
                u=z[[target,*groups,*ctrl]]
                a0=(u-u.groupby(z.sector).transform('mean')).values
                b=np.linalg.pinv(a0[:,1:])@a0[:,0]
                np.testing.assert_allclose(b,d.loc[m,groups+ctrl].values,atol=1e-8)
            r=read('fmb').query("target==@target and model=='held' and lag==12")
            for row in r.itertuples():self.assertAlmostEqual(row.coef,d[row.variable].mean())
    def test_risk_prices(self):
        for m in self.s.query("model=='prices'").month.unique()[::6]:
            p=self.p.query('month==@m').dropna(subset=beta+['ex'])
            x=p[beta].values
            b=np.linalg.pinv(x-x.mean(0))@p.ex.values
            t=self.s.query("model=='prices' and month==@m")
            np.testing.assert_allclose(b,t.slope,atol=1e-10)
    def test_adjustment(self):
        q=read('primary').sort_values('p')
        self.assertEqual(len(q),11)
        np.testing.assert_allclose(q.holm,np.minimum(1,np.maximum.accumulate(q.p.values*np.arange(11,0,-1))))
        for name in ['G','term_mid']:
            z=self.v
            x=[];y=[]
            for i in range(len(z)-5):
                d=z.iloc[i:i+6]
                if d.DS.isna().any():continue
                y.append((1+d.Dex+d.RF).prod()-(1+d.Sex+d.RF).prod())
                x.append([1,*z.loc[i,pcs+av+['G']+terms],*d[F].sum().values])
            b=np.linalg.pinv(np.array(x,float))@np.array(y)
            self.assertAlmostEqual(b[7 if name=='G' else 9],q.loc[q.variable==name,'coef'].item())
    def test_fixed(self):
        z=self.p.dropna(subset=['basket','tr6',*ctrl])
        d=np.column_stack([pd.get_dummies(z.id),pd.get_dummies(z.month),z[groups+ctrl]]).astype(float)
        b=np.linalg.lstsq(d,z.tr6,rcond=None)[0]
        v=read('fixed').query("model=='constant' and target=='tr6'")
        np.testing.assert_allclose(b[-6:],v.coef,atol=1e-9)
