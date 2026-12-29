import unittest,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
import durability as d
from durability import pd,np,json,hashlib
def read(k):
    return pd.read_csv(d.dest/(k+'.csv'),dtype={'id':str})
@unittest.skipUnless((d.dest/'versions.json').exists(),'Build durability first')
class Durability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=read('panel')
        cls.z=read('predictions')
    def test_account_dates_and_sources(self):
        p=self.p
        self.assertEqual(len(p),7566)
        self.assertTrue(np.allclose(p.profit,p.lag0))
        self.assertTrue(np.allclose(p.f4,p.profit4,equal_nan=True))
        self.assertTrue((p.hist_kind0==p.kind).all())
        for i in range(9):
            s=p['hist_date'+str(i)]
            self.assertTrue((s.isna()|(s<p.cutoff)).all())
        f=pd.read_csv(d.old/'tables/versions_linked.csv').set_index('kind')
        for h in [4,8]:
            r=p[p['f'+str(h)].notna()]
            a=f.loc[r[f'f{h}_end']]
            b=f.loc[r[f'f{h}_start']]
            self.assertTrue((~a.revised& (a.date<=20261130)).all())
            self.assertTrue((~b.revised).all())
            self.assertTrue(np.array_equal(d.period(a.ym).to_numpy(),r.q+h))
            self.assertTrue(np.array_equal(d.period(b.ym).to_numpy(),r.q+h-4))
            self.assertTrue((r['published'+str(h)]>r.cutoff).all())
            self.assertTrue((r['ready'+str(h)]>=r['published'+str(h)]).all())
    def test_labels(self):
        p=self.p
        valid=p.lag4.sub(p.profit).ge(.01)&p.f4.notna()
        self.assertTrue(valid.equals(p.miss.notna()))
        self.assertTrue(np.array_equal(p.miss[valid],(2*p.f4<p.profit+p.lag4)[valid]))
        m=valid&p.f8.notna()
        self.assertTrue(m.equals(p.severe.notna()))
        self.assertTrue(np.array_equal(p.severe[m],((p.f4<0)&(p.f8<0)&(p.miss==1)&(p.later==1))[m]))
        self.assertTrue(p.joint.notna().equals(p.f4.notna()&p.f8.notna()))
        self.assertTrue((p.loc[p.value_trap==1,'miss']==1).all())
    def test_training(self):
        p=self.p
        for t in read('training').itertuples():
            a=p[p.complete&p[t.target].notna()&p['ready'+str(t.h)].lt(t.cutoff)]
            self.assertEqual((len(a),a.month.max(),a['ready'+str(t.h)].max()),(t.n,t.through,t.latest))
            self.assertLess(t.latest,t.cutoff)
            self.assertGreaterEqual(min(t.events,t.n-t.events),15)
    def test_scores_before_outcomes(self):
        p=self.p
        for y in ['miss','joint','pre_miss','severe']:
            z=self.z[self.z.target.eq(y)]
            m=z.month.min()
            u=z[z.month.eq(m)].sort_values('id')
            t=p[p.month.eq(m)&p.id.isin(u.id)].sort_values('id')
            a=p[p.complete&p[y].notna()&p['ready4' if y=='miss' else 'ready8'].lt(t.cutoff.iloc[0])]
            self.assertTrue(np.allclose(d.rs.fit(a,t[d.full],y,d.full),u.full,atol=1e-6))
            self.assertTrue(z.actual.isna().any())
        self.assertFalse(set(d.full)&{'miss','neg4','joint','f4','f8','stock12','trap'})
    def test_disjoint(self):
        z=read('unseen')
        group=z.id.map(lambda i:int(hashlib.sha256(i.encode()).hexdigest()[:8],16)%5)
        self.assertTrue(group.eq(z.fold).all() and (z.latest<z.cutoff).all())
        r=z[z.target.eq('miss')].iloc[0]
        p=self.p
        g=p.id.map(lambda i:int(hashlib.sha256(i.encode()).hexdigest()[:8],16)%5)
        train=p[p.complete&p.miss.notna()&p.ready4.lt(r.cutoff)&g.ne(r.fold)]
        self.assertFalse(train.id.eq(r.id).any())
        self.assertEqual(len(train),r.training_n)
        t=p[p.month.eq(r.month)&p.id.eq(r.id)]
        self.assertAlmostEqual(d.rs.fit(train,t,'miss',d.full)[0],r.full,places=5)
    def test_monthly_metrics(self):
        s=read('scores')
        for r in s.itertuples():
            u=self.z[self.z.target.eq(r.target)].dropna(subset=['actual'])
            err=((u.actual-u[r.model])**2).groupby(u.month).mean().mean()
            self.assertAlmostEqual(err,r.brier)
            self.assertEqual(len(u),r.n)
        a=read('close_pairs')
        self.assertTrue(((a.drop_1-a.drop_0).abs()<=.01).all() and ((a.profit_1-a.profit_0).abs()<=.01).all())
    def test_coverage(self):
        v=self.p[self.p.complete&self.p.deep.eq(1)]
        self.assertEqual((v.miss.count(),v.lasting.count(),v.severe.sum()),(844,586,86))
        self.assertEqual(v.uncovered[v.miss.notna()].count(),54)
        self.assertEqual(len(read('close_pairs')),7)
    def test_manifest(self):
        for n in ['inputs','versions']:
            for path,expected in json.loads((d.dest/(n+'.json')).read_text('utf8')).items():
                with open(root/path,'rb') as f:self.assertEqual(hashlib.file_digest(f,'sha256').hexdigest(),expected,path)
