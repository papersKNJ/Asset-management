"""Post-plan: test all sectors, including both concentration and rotation."""
from data23 import D,R,pd,base,read,same,deps
from models23 import lp_one,adjust
from panel23 import regress
def main():
    m=read(D/'monthly.csv')
    z=pd.read_csv(D/'factors.csv').set_index('ym')
    p=pd.read_csv(D/'panel.csv',dtype={'ticker':str,'sector':str})
    x=pd.read_csv(D/'sector_levels.csv',index_col=0).iloc[:,:11].pct_change(fill_method=None)
    x.index=x.index//100
    x=x.sub(x.mean(axis=1),axis=0)*110
    same(m.it,x.loc[m.ym,'코스피 200 정보기술'])
    out=[];panel=[]
    for dep in deps:
        for col in x.columns:
            v=m.copy()
            v['industry']=v.ym.map(x[col])
            for tag in ['joint','market']:
                a=lp_one(v,'month',tag,base+['industry'],dep,['industry','dhhi'],[0,3,6])
                out+= [[col]+row for row in a]
    for spec in ['main','common','industry','prior']:
        panel+=regress(p,z,spec,base+['it'],['it','dhhi'])
    table=pd.DataFrame(out,columns='sector freq spec dep h variable n unit effect se low high p r2 adj_r2'.split())
    adjust(table,['spec','h','variable']).to_csv(R/'sectors.csv',index=False,encoding='utf-8-sig')
    q=pd.DataFrame(panel,columns='spec dep variable n tickers months fe_rank df effect se low high p'.split())
    adjust(q,['spec']).to_csv(R/'it_panel.csv',index=False)
if __name__=='__main__':main()
