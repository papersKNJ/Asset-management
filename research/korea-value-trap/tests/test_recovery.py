import unittest,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'.deps'),str(root/'src')]
from v2data import read,OUT,PRO,np,pd,db
from portfolio import P
def table(n):return read(OUT/f'{n}.csv')
@unittest.skipUnless((OUT/'sector_summary.csv').exists(),'Recovery inputs not built')
class Recovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=table('panel')
        cls.r=table('returns')
    def test_eligibility(self):
        p=self.p
        self.assertFalse(p.duplicated(['month','variant','spec','id']).any())
        self.assertTrue((p.available_after<p.cutoff).all())
        self.assertTrue((p.cutoff<p['T']).all())
        self.assertTrue(p.id.str.len().eq(6).all())
        a=p[p.variant.isin(['D','E','F'])]
        self.assertTrue((a.versions_ok&a.all_registry&~a.stale).all())
        self.assertTrue((a.vintage<a.cutoff.astype(int)).all())
        self.assertFalse(a[a.variant=='F'].bridge.any())
        self.assertFalse(a[a.variant=='E'].any_revision.any())
        self.assertLess((a.groupby(['month','variant'])[P].sum()-1).abs().max().max(),1e-10)
    def test_units(self):
        x=table('security_month')
        self.assertLess(x.unit_error.max(),1e-10)
        self.assertFalse(x.loc[x.unresolved.gt(0)|x.gap,'reconciled'].notna().any())
        s=table('r004_status')
        t=self.r.query("basis=='event_checked'").merge(s,on=['spec','variant','month'],validate='1:1')
        self.assertTrue((t.P3.isna()==t.invalid.gt(0)).all())
    def test_policy(self):
        r=self.r.dropna(subset=['P3'])
        self.assertLess((r.P3-r.P2+.125*(1-r.H)*r.qd).abs().max(),1e-10)
        self.assertLess(r.err.max(),1e-10)
        g=r[(r.variant=='D')&(r.basis=='event_checked')]
        self.assertEqual(len(g),4)
        self.assertTrue((g.P0==g.P3).all())
    def test_cash(self):
        q=table('ksd_events')
        x=q[q.ex_match&q.cash_ok&~q.blocked]
        z=table('payments_D')
        check=z.merge(x,on=['id','ex','paid'],how='left',validate='m:1')
        self.assertTrue(check.cash.eq(check.dps).all())
        self.assertTrue(check.ex.lt(check.record).all())
        self.assertTrue(check.record.le(check.paid).all())
    def test_limits(self):
        for v in ['D','F']:
            q=table('fills_'+v)
            self.assertTrue((q.filled.abs()*q.close<=.05*q.adv+.001).all())
            self.assertTrue((q.tradeable|q.filled.eq(0)).all())
            self.assertTrue((q.after>=0).all())
            self.assertTrue((q.before+q.filled==q.after).all())
            d=table('daily_'+v)
            self.assertTrue((d.cash>=0).all())
            self.assertLess((d.nav-d.cash-d.receivable-d.stocks).abs().max(),.01)
            x=table('execution_'+v)
            self.assertLess((x.fees-x.traded*x.bp/1e4).abs().max(),.01)
            self.assertLess((x.start-x.groupby(['policy','bp']).nav.shift().fillna(1e11)).abs().max(),.01)
            self.assertLess((x.groupby(['policy','bp']).fees.sum()-q.groupby(['policy','bp']).fees.sum()).abs().max(),.01)
    def test_corporate_actions(self):
        rev=table('reverse_D')
        self.assertLess((rev.old-5*(rev.new+rev.fractional)).abs().max(),1e-6)
        b=table('bonus_D')
        self.assertTrue((b.old==b.rights).all())
        book=table('positions_D')
        sub=book[book.id.eq('009140')]
        self.assertTrue((sub[sub.month.eq('2026-10')].rights>0).all())
        self.assertTrue(sub[sub.month.eq('2026-11')].rights.eq(0).all())
    def test_no_foreign_amounts(self):
        q=db.sql("""select distinct corp_code,rcept_no,fs_div from 'data/raw/dartlab/dart/scan/finance.parquet' where bsns_year>='2021' and coalesce(currency,'')<>'KRW' and replace(account_id,'ifrs-full_','ifrs_') in ('ifrs_Assets','ifrs_Equity','ifrs_EquityAttributableToOwnersOfParent','dart_OperatingIncomeLoss')""").df()
        for key in ['rcept_no','rcept_no_prev','rcept_no_annual']:
            a=self.p[['corp_code','fs_div',key]].copy()
            a[key]=a[key].astype(str)
            self.assertEqual(len(a.merge(q.rename(columns={'rcept_no':key}))),0)
    def test_residual(self):
        g=table('decomposition')
        self.assertLess((g.signal_off+g.target_cost+g.execution_gap-g.simulated).abs().max(),1e-10)
        self.assertEqual(table('maturity').mature.sum(),0)
        self.assertTrue((table('profit_labels').query("A==A").label_date.astype(int)>20240601).all())
if __name__=='__main__':unittest.main()
