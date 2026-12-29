import unittest,sys,hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
import drivers as d
from drivers import np,pd
def read(n):
    return pd.read_csv(d.dest/(n+'.csv'),dtype={'id':str})
@unittest.skipUnless((d.dest/'versions.json').is_file(),'Build drivers first')
class Drivers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=read('panel')
        cls.z=read('predictions')
    def test_asof(self):
        p=self.p
        f=pd.read_csv(root/'runs/execution/tables/rmw_accounts.csv',dtype={'id':str},low_memory=False).set_index('kind')
        for i in range(9):
            v=p[p['hist_kind'+str(i)].notna()]
            r=f.loc[v['hist_kind'+str(i)]]
            self.assertTrue((r.date.to_numpy()<v.cutoff).all())
            self.assertTrue(np.array_equal(r.id,v.id))
            self.assertTrue(np.array_equal(r.fs_div,v.fs_div))
            self.assertTrue(np.array_equal(r.ym//100*4+r.ym%100//3,v.q-i))
        for r in p[p.included].iloc[::37].itertuples():
            for j in [0,4]:
                item=lambda n:f.loc[getattr(r,'hist_kind'+str(n)),'sales']
                sales=item(j) if r.q%4==0 else item(j)+item(j+r.q%4)-item(j+4)
                self.assertAlmostEqual(sales/getattr(r,'sales'+str(j)),1.)
    def test_accounting(self):
        x=self.p[self.p.included]
        self.assertTrue(np.allclose(x.margin_component+x.turn_component,x['drop']))
        self.assertTrue(np.allclose(x.margin0*x.turn0,x.profit))
        self.assertTrue(np.allclose(x.margin4*x.turn4,x.lag4))
        self.assertTrue(np.allclose(x.tieup,(x.ca0-x.cash0-x.cl0-x.ca4+x.cash4+x.cl4)/x.avg0))
        self.assertTrue((x.expansion.gt(0)==(x.turn0.lt(x.turn4)&x.ppe0.gt(x.ppe4))).all())
        self.assertTrue((x.sales_loss.gt(0)==x.sales0.lt(x.sales4)).all())
        self.assertTrue((x.margin_loss.gt(0)==x.margin0.lt(x.margin4)).all())
        self.assertFalse(x.loc[x.capex_rate.isna(),'capex_slow'].notna().any())
    def test_event(self):
        p=self.p
        self.assertTrue(np.allclose(p.A*p.B,p.event,equal_nan=True))
        self.assertTrue(p.F.eq(0).all())
        a=p[p.included&p.deep.eq(1)&p.declining&p.event.notna()]
        self.assertEqual((len(a),a.id.nunique(),a.event.sum()),(128,43,25))
        self.assertEqual(a[a.sales_loss.gt(0)].event.sum(),19)
        self.assertTrue(a.loc[a.sales_loss.gt(0),'turn_loss'].gt(0).all())
    def test_chronology(self):
        p=self.p
        a=read('training')
        self.assertTrue(((a.latest<a.cutoff)&(a.through<a.month)&(a.n>=150)&(a.months>=18)&(a.events>=15)&(a.n-a.events>=15)).all())
        groups=p.id.map(lambda i:int(hashlib.sha256(i.encode()).hexdigest()[:8],16)%5)
        for t in a.iloc[::19].itertuples():
            old=p[d.eligible(p,d.specs[t.sample])&p[t.target].notna()&p.ready4.lt(t.cutoff)&groups.ne(t.fold)]
            self.assertEqual((len(old),old.ready4.max(),old[t.target].sum()),(t.n,t.latest,t.events))
            z=self.z
            u=z[z.month.eq(t.month)&z.target.eq(t.target)&z['sample'].eq(t.sample)&z.fold.eq(t.fold)].sort_values('id')
            self.assertTrue(np.allclose(u.frequency,old[t.target].mean()))
            if t.fold>=0:self.assertFalse(set(u.id)&set(old.id))
            test=p[p.month.eq(t.month)&p.id.isin(u.id)].sort_values('id')
            cols=d.base+d.specs[t.sample]
            self.assertTrue(np.allclose(d.rs.fit(old,test[cols],t.target,cols),u.combined,atol=1e-6))
    def test_metrics(self):
        z=self.z
        for r in read('scores').itertuples():
            a=z[z['sample'].eq(r.sample)&z.target.eq(r.target)&z.fold.ge(0).eq(r.held_out)&z.actual.notna()]
            if r.scope=='declining':a=a[a.declining]
            self.assertEqual((len(a),a.id.nunique(),a.actual.sum()),(r.n,r.firms,r.events))
            err=lambda k:((a[k]-a.actual)**2).groupby(a.month).mean().mean()
            self.assertAlmostEqual(r.brier,err(r.model))
            self.assertAlmostEqual(r.delta,r.brier-err('control'))
    def test_capex(self):
        x=read('capex_predictions')
        self.assertTrue((x.latest<x.cutoff).all())
        self.assertFalse((x.basis.eq('prior')&x.prior_rate.isna()).any())
        self.assertTrue(x.capex_rate.ge(0).all())
        a=x[x.basis.eq('current')].dropna(subset=['event'])
        self.assertEqual((len(a),a.event.sum()),(89,19))
        self.assertTrue((a.slower.eq(1)==a.turn_loss.gt(0)).all())
    def test_manifest(self):
        for n in ['inputs','versions']:
            for path,v in json.loads((d.dest/(n+'.json')).read_text('utf8')).items():
                with open(root/path,'rb') as f:self.assertEqual(hashlib.file_digest(f,'sha256').hexdigest(),v,path)
