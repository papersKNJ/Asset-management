import sys,unittest
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'.deps'))
import pandas as pd,numpy as np
dest=root/'runs/identification'
def table(k):return pd.read_csv(dest/(k+'.csv'),dtype={'id':str,'id_hi':str,'id_lo':str})
@unittest.skipUnless((dest/'complete.csv').exists(),'Build identification study first')
class Identification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=table('predictions')
        cls.c=table('complete')
    def test_time(self):
        a=table('accounts')
        self.assertTrue((a.available<a.cutoff).all())
        self.assertTrue((self.p.last_label<self.p.cutoff).all())
        self.assertTrue((self.p.through<self.p.month).all())
        self.assertFalse(self.p.duplicated(['target','month','id']).any())
        y=self.p.query("target=='joint'")
        for cut,t in y.groupby('cutoff'):
            train=a[a.complete & (a.ready<cut) & a.joint.notna()]
            self.assertEqual(len(train),t.training_n.iloc[0])
            self.assertAlmostEqual(train.joint.mean(),t.base.iloc[0])
    def test_joint(self):
        a=self.c
        self.assertEqual(len(a),290)
        self.assertTrue(np.array_equal(a.joint,((a.profit4<a.profit)&(a.stock12<a.peer12)).astype(int)))
        self.assertEqual(a.joint.sum(),84)
        self.assertEqual(a[a.joint==1].id.nunique(),26)
        self.assertEqual(a[a.joint==1].profit4.gt(0).sum(),48)
    def test_forecast_score(self):
        a=self.c
        r=table('scores').query("target=='joint' and band=='D'")
        for k in ['base','original','financial']:
            self.assertTrue(a[k].between(0,1).all())
            self.assertAlmostEqual(((a[k]-a.joint)**2).groupby(a.month).mean().mean(),r[r.model==k].monthly_brier.item())
    def test_high_low(self):
        p=self.p.query("target=='joint' and value_group=='D'")
        v=table('pairs').query("target=='joint' and band=='D' and model=='financial'")
        idx=['month','sector']
        chk=p.groupby(idx).financial.agg(['max','min']).reset_index()
        c=v.merge(chk,on=idx,validate='1:1')
        self.assertTrue(np.allclose(c.financial_hi,c['max']) and np.allclose(c.financial_lo,c['min']))
        self.assertEqual(len(c),len(chk[chk['max']>chk['min']]))
        self.assertEqual(len(c.dropna(subset=['joint_hi','joint_lo'])),37)
    def test_rank(self):
        from itertools import product
        data=[]
        for (month,sec),g in self.c.groupby(['month','sector']):
            a=g[g.joint==1].financial
            b=g[g.joint==0].financial
            if len(a)*len(b):
                data.append([month,np.mean([1. if x>y else .5 if x==y else 0 for x,y in product(a,b)])])
        value=pd.DataFrame(data).groupby(0)[1].mean().mean()
        r=table('ranking').query("scope=='complete' and score=='financial' and outcome=='joint'")
        self.assertAlmostEqual(value,r.concordance.item())
    def test_repeat(self):
        x=self.c.sort_values('month').drop_duplicates(['id','kind'])
        z=table('sensitivity').query("subset=='first_per_filing' and model=='financial'").iloc[0]
        self.assertEqual(len(x),z.n)
        self.assertAlmostEqual(x.joint.mean(),z.observed)
