import unittest,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
import numpy as np,pandas as pd,duckdb
import rebound_study as rs
def read(k):
    return pd.read_csv(rs.dest/(k+'.csv'),dtype={'id':str,'id_1':str,'id_0':str})
@unittest.skipUnless((rs.dest/'versions.json').exists(),'Build rebound first')
class Rebound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=read('predictions')
    def test_label_time(self):
        p=self.p
        self.assertTrue((p.available<p.cutoff).all())
        self.assertTrue((p.ready>=p.date_target.fillna(0)).all())
        self.assertTrue((p.ready>=(pd.to_datetime(p.month+'-01')+pd.offsets.MonthEnd(18)).dt.strftime('%Y%m%d').astype(int)).all())
        for t in read('training').itertuples():
            a=p[(p.eligible)&(p.ready<t.cutoff)&p[t.outcome].notna()]
            self.assertEqual((len(a),a.ready.max(),a.month.max()),(t.n,t.latest,t.through))
            self.assertLess(t.latest,t.cutoff)
            s=p.loc[p.month.eq(t.month)&p.eligible,t.outcome+'_base']
            self.assertTrue(np.allclose(s,a[t.outcome].mean()))
    def test_history(self):
        f=(root/'data/processed/krx.parquet').as_posix()
        for r in read('primary').iloc[::9].itertuples():
            a=duckdb.sql(f"select d,price,diff from '{f}' where id='{r.id}' and d between '{r.lookback_start}' and '{r.cutoff}' order by d").df()
            self.assertEqual(len(a),126)
            self.assertAlmostEqual((a.price/(a.price-a['diff'])).prod()-1,r.r126)
            self.assertAlmostEqual((a.price/(a.price-a['diff'])).tail(21).prod()-1,r.r21)
    def test_forecast_excludes_future(self):
        p=self.p
        a=p[(p.eligible)&p.month.eq('2022-01')]
        train=p[p.eligible&p.cond.notna()&(p.ready<a.cutoff.iloc[0])]
        x=a.copy()
        x[['profit4','stock12','peer12','B','A','deterioration','cond']]=np.nan
        out=rs.fit(train,x,'cond',rs.features)
        self.assertTrue(np.allclose(out,a.cond_price,atol=1e-6))
        self.assertTrue(np.allclose(a.combined_price,a.cond_price*a.decline_price))
    def test_groups(self):
        p=self.p
        u=p[(p.deep==1)&p.cond_price.notna()&p.cond.notna()]
        self.assertEqual(len(u),153)
        self.assertEqual(u.fall.sum(),86)
        y=read('primary')
        self.assertTrue((y.r126<0).all() and (y.profit4<y.profit).all())
        self.assertTrue(y.cond.eq(y.stock12<y.peer12).all())
        self.assertTrue((y.loc[y.cond==0,'stock12']>0).all())
        self.assertEqual((len(y),int(y.cond.sum())),(72,50))
    def test_industry_pairs(self):
        pairs=read('sector_pairs')
        self.assertEqual(len(pairs),8)
        self.assertTrue(pairs.cond_1.eq(1).all() and pairs.cond_0.eq(0).all())
        self.assertEqual((abs(pairs.deterioration_1-pairs.deterioration_0)<=.01).sum(),3)
        w=read('absolute_pairs')
        self.assertTrue((abs(w.deterioration_1-w.deterioration_0)<=.01).all())
        self.assertTrue(((w.stock12_1>0)&(w.stock12_0<=0)).all())
        win=(w.r126_1<w.r126_0).groupby([w.month,w.sector]).mean().groupby(level=0).mean().mean()
        t=read('absolute_ranking').query("sample=='conditional' and similar and signal=='depth'").iloc[0]
        self.assertAlmostEqual(t.concordance,win)
    def test_prospective(self):
        a=self.p.query("deep==1 and fall and positive_price==positive_price and decline_price==decline_price and bounce==bounce")
        pairs=a[a.bounce==1].merge(a[a.bounce==0],on=['month','sector'])
        v=pairs[abs(pairs.decline_price_x-pairs.decline_price_y)<=.10]
        val=(v.r126_x<v.r126_y).groupby([v.month,v.sector]).mean().groupby(level=0).mean().mean()
        x=read('prospective').query("outcome=='bounce' and restriction=='near' and score=='depth'").iloc[0]
        self.assertEqual(len(v),x.pairs)
        self.assertAlmostEqual(val,x.concordance)
    def test_probabilities(self):
        a=self.p.query("deep==1 and fall and cond_price==cond_price and cond==cond")
        for col in ['cond_price','cond_fund','cond_base']:
            self.assertTrue(a[col].between(0,1).all())
            loss=((a[col]-a.cond)**2).groupby(a.month).mean().mean()
            x=read('scores').query("scope=='after_fall' and model==@col").iloc[0]
            self.assertAlmostEqual(loss,x.monthly_brier)
