import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from portfolio import *
from signals import pca,OUT
class Tests(unittest.TestCase):
    def sample(self):
        return pd.DataFrame(dict(id=list(map(str,range(63))),sector=['A']*20+['B']*25+['C']*18,cap=np.arange(1,64),profit=np.arange(63),book=np.ones(63)))
    def test_weights(self):
        x=weights(self.sample(),0)
        self.assertEqual(len(x),45)
        self.assertEqual((x.w>0).sum(),12)
        self.assertTrue(np.allclose(x.groupby('sector').P2.sum(),[210/1035,825/1035]))
        self.assertTrue((x.P3==x.P0).all())
    def test_duplicate(self):
        a=self.sample()
        a.loc[1,'id']='0'
        with self.assertRaises(ValueError):weights(a,0)
    def test_ties(self):
        a=self.sample().assign(book=2,cap=1,profit=0.)
        pd.testing.assert_series_equal(weights(a,1).P3,weights(a.sample(frac=1,random_state=2),1).P2,check_names=False)
    def test_identity(self):
        for h in [0,1]:
            s,e=arithmetic(pd.Series([.08,-.04,.1,.01],index=B),h)
            self.assertAlmostEqual(s.P3-s.P2,-.015*(1-h))
            self.assertAlmostEqual(s.P5-s.P0,.00375*h)
    def test_correction(self):
        a=pd.DataFrame(dict(id=['01']*2,corp_code=['a']*2,end=pd.to_datetime(['2023-12-31']*2),available_after=['20240321','20240523'],book=[1,2]))
        self.assertEqual(point_in_time(a,'20240523').book.iloc[0],1)
        self.assertEqual(point_in_time(a,'20240524').book.iloc[0],2)
        self.assertTrue(point_in_time(a,'20240321').empty)
    def test_macro_future(self):
        m=pd.read_csv(OUT/'macro.csv').rename(columns={'short':'cd','long':'g10'})
        m.index=pd.PeriodIndex(m.pop('month'),freq='M')
        before=pca(m.iloc[:100])
        m.iloc[100:]*=2
        pd.testing.assert_frame_equal(pca(m).iloc[:len(before)],before)
        self.assertEqual(before.iloc[0]['n'],60)
    def test_returns_never_enter_targets(self):
        a=self.sample()
        pd.testing.assert_frame_equal(weights(a.assign(ret=1),0)[P],weights(a.assign(ret=-.5),0)[P])
    def test_ledger(self):
        p,c,pend,cost=fill_day(*map(np.array,[[30,20,0],0,[-30,-20,80],[100,100,100],[20000,1e6,1e6],[1,0,1]]),.001)
        self.assertEqual(list(p),[20,20,9])
        self.assertAlmostEqual(c,98.1)
        self.assertAlmostEqual(cost,1.9)
        self.assertEqual(list(pend),[-20,-20,71])
    def test_missing(self):
        self.assertIsNone(trap(True,None,False))
        self.assertTrue(trap(None,None,True))
        self.assertFalse(trap(False,None,False))
    def test_gaps(self):
        a=pd.DataFrame(np.ones((90,4)),columns=['aa','g3','g10','cd'],index=pd.period_range('2000-01',periods=90,freq='M'))
        with self.assertRaises(AssertionError):pca(a.drop(a.index[40]))
if __name__=='__main__':unittest.main()
