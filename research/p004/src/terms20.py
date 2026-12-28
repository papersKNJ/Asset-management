from fetch20 import *
import pandas as pd
sys.path.insert(0,str(ROOT/'runs/R004/lib'))
import duckdb
S=ROOT/'data/processed'
def queue():
    z=pd.read_csv(S/'R008/panel.csv',dtype={'ticker':str})
    u=z[z.locked|z.flagged]
    a=duckdb.sql(f"""select ticker,signal,observed,group_id,d::varchar d from u join '{S.as_posix()}/R005/daily.parquet' v using(ticker)
       where d>entry::date and d<=exit::date and review like 'other_adjustment%'""").df()
    n=pd.read_csv(out/'notices.csv',dtype=str)
    g=a.merge(n,on='ticker')
    g['lag']=(pd.to_datetime(g.d)-pd.to_datetime(g.announced.str[:10])).dt.days
    g['cat']=g.page.str.split('_').str[0]
    g=g[(g.lag>=0)&(~g.title.str.contains('자회사|우선주|우\\)|우B|대우증권우|우리투자증권우'))&(((g.cat=='free')&(g.lag<=65))|((g.cat=='ex')&(g.lag<=6)))].copy()
    g['tail']=g.group_id.isin([1,5])
    g=g.sort_values(['observed','tail','cat','lag'],ascending=[False,False,False,True]).drop_duplicates(['ticker','d'])
    g.to_csv(out/'queue.csv',index=False)
    # Always use the common security where the exchange posted multiple classes.
    return [x for x in g.sort_values('d',ascending=False).id if not (base/(x+'.html')).exists()]

if __name__=='__main__':
    for i,x in enumerate(queue()):
        try:print(i,x,filing(x),flush=True)
        except (TypeError,StopIteration) as e:print(x,str(e))
        except OSError as e:
            print(x,str(e),flush=True)
            if getattr(e,'code',0) in (403,429,401):raise SystemExit(1)

