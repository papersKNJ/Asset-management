from pathlib import Path
import unittest,sys
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'.deps'))
import pandas as pd,numpy as np
base=root/'runs/core'
def table(k):return pd.read_csv(base/(k+'.csv'),dtype={'id':str,'deep':str,'shallow':str})
@unittest.skipUnless((base/'matched.csv').exists(),'run core_study.py first')
class CoreStudy(unittest.TestCase):
    def test_primary(self):
        x=table('policy').query("bp==10 and lag==12 and policy=='P3' and ref=='P2'").iloc[0]
        y=pd.read_csv(root/'runs/continuation/long/hac.csv').query("spec=='strict' and bp==10 and lag==12 and policy=='P3' and reference=='P2'").iloc[0]
        self.assertEqual(x.n,103)
        self.assertTrue(np.allclose([x.annual,x.lo,x.hi],[y.scaled12,y.lo,y.hi]))
    def test_identity(self):
        a=table('monthly')
        self.assertTrue(np.allclose(a.timing+a.amount,a.net32,equal_nan=True))
        self.assertTrue(np.allclose(a.off_effect+a.cost_effect,a.net32,equal_nan=True))
        self.assertTrue(np.allclose(a.H.expanding().mean().shift().fillna(0),a.prior_intensity))
        self.assertEqual(len(a.query('use and H==1')),9)
    def test_windows(self):
        x=table('windows')
        self.assertEqual(len(x),105)
        self.assertEqual(x.actual.sum(),1)
        self.assertAlmostEqual(x[x.actual].annual.item(),table('monthly').net32.mean()*12)
        self.assertTrue((x[x.disjoint].end.lt('2020-05')|x[x.disjoint].start.gt('2021-03')).all())
    def test_pairing(self):
        a=table('pairs')
        src=pd.read_csv(root/'runs/continuation/tables/outcomes.csv',dtype={'id':str}).query("spec=='strict' and mature")
        self.assertTrue((a.distance<=a.cal+1e-12).all())
        for key,label in [('deep','D'),('shallow','S')]:
            b=a.merge(src[['month','sector','id','value_group']],left_on=['month','sector',key],right_on=['month','sector','id'],validate='m:1')
            self.assertEqual(len(b),len(a))
            self.assertTrue(b.value_group.eq(label).all())
            self.assertFalse(a.duplicated(['cal','month',key]).any())
        v=a[a.cal.eq(.01)]
        y=table('matched').query("cal==.01 and variable=='change'").iloc[0]
        self.assertAlmostEqual((v.profit4_d-v.profit4_s-v.profit_diff).groupby(v.month).mean().mean(),y['mean'])
    def test_contribution(self):
        a=table('monthly')
        c=table('contributions').groupby('month').gross_contribution.sum()
        self.assertTrue(np.allclose(c,a[a.use].off_effect))
        self.assertEqual(table('AB').n.sum(),7566)
