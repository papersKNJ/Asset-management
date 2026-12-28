"""R012 regression checks and tables from P001."""
import numpy as np,pandas as pd
from pathlib import Path
d=Path('runs/R012')
def load(name):return pd.read_csv(d/(name+'.csv'))
p=pd.read_csv('runs/R009/paths.csv')
L=load('ledger')
entry=load('entry').set_index('roll')
book=L[L.case=='main']
assert len(L)==133*23*8 and not L.duplicated(['case','roll','plan']).any()
assert (entry.previous<entry.index).all()
assert np.isclose(book.iloc[0].gross-book.iloc[0].unit,(.25+.60-.02)*10000/227.5)
for roll,g in p.groupby('roll'):
    g=g.reset_index(drop=True)
    e=len(g)-1
    a=book[book.roll==roll]
    if entry.at[roll,'before']<=5:
        assert not a[['entered','held','unit','gross']].values.any()
        continue
    # Build the first admissible order and execution from a daily event loop.
    calendar=list(g.itertuples())
    for rec in a.itertuples():
        planned=0
        h=e
        for j in range(2,e):
            prev=calendar[j-1]
            if not planned:
                trigger=rec.plan[0]!='F' and prev.minvol>5 and prev.closeok and prev.gain>=prev.S1goal
                deadline=rec.plan!='S1' and int(rec.plan[1:])==j
                if trigger or deadline:planned=j
            if planned and prev.minvol>5 and calendar[j].Copen>0 and calendar[j].Popen>0:
                h=j
                break
        if rec.order==e:
            assert rec.plan=='S1' and calendar[e-1].S1pass and calendar[e-1].minvol>5
            planned=e
        assert (rec.order,rec.held,rec.end)==(planned,h,calendar[h].date)
        b=calendar[0]
        pay=b.pay if h==e else calendar[h].Copen+calendar[h].Popen
        amounts=[b.Copen,b.Popen]+([calendar[h].Copen,calendar[h].Popen] if h!=e else [])
        charge=sum(.05 if q>=10 else .01 for q in amounts)
        assert abs(rec.gross-rec.unit-10000*(b.Copen+b.Popen-pay-charge)/b.Kp)<1.e-7
print('PASS 3059 main rows: events, cash flow and unit charge')
sel=load('selection')
w=load('walk')
assert (sel.through<sel.start).all()
for row in sel.query("case=='main' and ticks==1").itertuples():
    train=book[(book.expiry<row.start)&(book.plan.str.startswith(row.family))]
    vals=[]
    for k in range(2,13):
        x=train[train.plan==row.family+str(k)]
        y=x.gross-x.unit
        assert len(x)==row.N
        vals.append(y.mean()/np.sqrt(y.clip(upper=0).pow(2).mean()))
    assert np.argmax(vals)+2==row.k
    assert w[(w.case=='main')&(w.ticks==1)&(w.rule==row.family+'W')&(w.year==row.year)].plan.eq(row.family+str(row.k)).all()
print('PASS selection using completed history, 12 main decisions')
a=load('intervals').query('day<=12 and legok')
obs=p.assign(op=p.Copen+p.Popen)
obs['pnl']=(obs.op-obs.groupby('roll').op.shift(-1))*1e4/obs.Kp
test=a.merge(obs[['roll','day','pnl']],on=['roll','day'],validate='1:1')
assert len(test)==1421 and np.allclose(test.net,test.pnl) and np.allclose(test.loss,(-test.G-test.D).clip(lower=0))
z=load('summary').query('case=="main" and ticks==1')
print('PASS marginal repricing and risk arithmetic')
for period in ['full','oos']:
    tab=z[z.period==period].set_index('plan')
    print(period)
    for k in range(2,13):
        print('|'+str(k)+'|'+'|'.join('%.2f'%tab.loc[family+str(k),col] for family in 'FH' for col in ['cagr','mdd','tail'])+'|')
