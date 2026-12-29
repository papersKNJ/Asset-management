from pathlib import Path
import unittest,sys,hashlib,json
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
import investment_sequence as i
from investment_sequence import pd,np
def read(name):
    return pd.read_csv(i.dest/(name+'.csv'),dtype={'id':str})
@unittest.skipUnless((i.dest/'versions.json').exists(),'Build sequence first')
class Sequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=read('panel')
        cls.z=read('predictions')
    def test_first_window(self):
        p=self.p
        self.assertTrue((p.early_end<p.cutoff).all())
        self.assertTrue((p.early_end<pd.to_datetime(p.end).dt.strftime('%Y%m%d').astype(int)).all())
        k=pd.read_csv(root/'runs/extension/tables/kind.csv',dtype={'id':str})
        k['q']=k.ym//100*4+k.ym%100//3
        k=k[k.ym.mod(100).isin([3,6,9,12])].sort_values(['date','tm','kind'])
        for r in p[p.rule_valid].iloc[::103].itertuples():
            a=k[k.id.eq(r.id)&k.date.le(r.early_end)].drop_duplicates('q',keep='last').set_index('q')
            for j in [4,8]:
                self.assertEqual(a.loc[r.q-j,'kind'],getattr(r,'early_kind'+str(j)))
                if r.q%4:
                    self.assertEqual(a.loc[r.q-j-r.q%4,'kind'],getattr(r,'early_kind'+str(j)+'fy'))
                    self.assertEqual(a.loc[r.q-j-4,'kind'],getattr(r,'early_kind'+str(j+4)))
    def test_capex(self):
        p=self.p
        ex=pd.read_csv(root/'runs/execution/tables/rmw_accounts.csv',low_memory=False)
        ex['rcept_no']=ex.rcept_no.astype('Int64').astype('string')
        f=ex.merge(i.d.raw()[['rcept_no','fs_div','capex']],on=['rcept_no','fs_div'],how='left').set_index('kind')
        for j in [4,8]:
            r=p[p['spend'+str(j)].notna()]
            get=lambda tag:r['early_kind'+tag].map(f.capex)
            ar=get(str(j))
            value=ar.where(r.q.mod(4).eq(0),ar+get(str(j)+'fy')-get(str(j+4)))
            self.assertTrue(np.allclose(r['spend'+str(j)],value))
            self.assertTrue((value>=0).all())
    def test_rule(self):
        g=self.p[self.p.rule_valid]
        self.assertTrue((g.expansion_first.eq(1)==(g.spend4.gt(g.spend8)&g.sales0.lt(g.sales4)&g.turn0.lt(g.turn4))).all())
        self.assertTrue(self.p.loc[~self.p.rule_valid,'expansion_first'].isna().all())
        self.assertTrue(np.allclose(g.event,g.A*g.B,equal_nan=True))
        v=g[g.deep.eq(1)&g.weak.eq(1)].dropna(subset=['event'])
        self.assertEqual(v.groupby('increase').size().tolist(),[43,35])
        self.assertEqual(v.groupby('increase').event.sum().tolist(),[13,10])
        b=read('previous17')
        self.assertEqual(b.groupby('increase').event.sum().tolist(),[4,4])
    def test_peer_bound(self):
        p=self.p
        exact=p[p.peer12.notna()]
        self.assertTrue(np.allclose(exact.peer12,exact.peer_floor))
        extra=p[p.extra_trap]
        self.assertTrue((extra.A.eq(1)&extra.B.isna()&extra.unknown_weight.gt(0)&extra.stock12.lt(extra.peer_floor)).all())
        self.assertTrue(extra.event.isna().all())
        self.assertTrue(p.loc[p.trap.notna(),'bounded'].equals(p.trap.dropna()))
        g=read('flagged')
        self.assertEqual([len(g),g.extra_trap.sum(),g.bounded.eq(0).sum(),g.bounded.isna().sum()],[393,43,198,142])
    def test_training(self):
        a=read('training');p=self.p
        self.assertTrue((a.latest.lt(a.cutoff)&a.through.lt(a.month)&a.n.ge(150)&a.months.ge(18)&a.events.ge(15)&(a.n-a.events).ge(15)).all())
        fold=p.id.map(lambda x:int(hashlib.sha256(x.encode()).hexdigest()[:8],16)%5)
        z=self.z
        for r in a.iloc[::17].itertuples():
            train=p[p.model_valid&p.ready4.lt(r.cutoff)&p[r.outcome].notna()&fold.ne(r.fold)]
            test=z[z.month.eq(r.month)&z.outcome.eq(r.outcome)&z.fold.eq(r.fold)].sort_values('id')
            if r.fold!=-1:self.assertFalse(set(train.id)&set(test.id))
            self.assertEqual((len(train),train[r.outcome].sum(),train.ready4.max()),(r.n,r.events,r.latest))
            cols=i.features['sequence']
            t=p[p.month.eq(r.month)&p.id.isin(test.id)].sort_values('id')
            self.assertTrue(np.allclose(test.sequence,i.rs.fit(train,t[cols],r.outcome,cols),atol=1e-6))
    def test_scores(self):
        z=self.z
        u=z[z.outcome.eq('event')&z.fold.eq(-1)]
        v=u.dropna(subset=['actual'])
        self.assertEqual((len(u),len(v),v.actual.sum()),(826,48,17))
        for t in read('scores').query("target=='event' and not held and scope=='all'").itertuples():
            self.assertAlmostEqual(((v[t.model]-v.actual)**2).groupby(v.month).mean().mean(),t.brier)
        for t in read('loss_bounds').query("not held and scope=='all'").itertuples():
            for val in [0,1]:
                y=u.bounded.fillna(val)
                err=((u.sequence-y)**2-(u[t.comparator]-y)**2).groupby(u.month).mean().mean()
                self.assertTrue(t.lower-1e-10<=err<=t.upper+1e-10)
    def test_missing_history(self):
        x=read('history_selection')
        self.assertEqual(len(x),128)
        a=x[x.rule_valid];b=x[~x.rule_valid]
        self.assertEqual(a.groupby('weak').event.sum().tolist(),[0,16])
        self.assertEqual(b.groupby('weak').event.sum().tolist(),[6,3])
        self.assertTrue(b.increase.isna().all())
        self.assertEqual((len(a),len(b)),(65,63))
    def test_hashes(self):
        for m in ['inputs','versions']:
            for path,h in json.loads((i.dest/(m+'.json')).read_text('utf8')).items():
                with open(root/path,'rb') as f:self.assertEqual(hashlib.file_digest(f,'sha256').hexdigest(),h,path)
