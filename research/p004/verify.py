"""Compare paper tables to archived aggregate CSVs. No third-party dependencies."""
import csv, re
from pathlib import Path
from functools import lru_cache
from urllib.parse import unquote
root=Path(__file__).resolve().parent
@lru_cache(None)
def read(key):
    with (root/'runs'/('R0'+key+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def rows(key,**q):
    return [r for r in read(key) if all(r[k]==str(v) for k,v in q.items())]
def get(key,**q):
    a=rows(key,**q)
    assert len(a)==1,(key,q,len(a))
    return a[0]
def num(row,*keys):
    return [float(row[k]) for k in keys]
paper=(root/'REPORT.md').read_text('utf-8-sig')
tables=re.findall(r'(?:^\|[^\n]+\n)+',paper,re.M)
assert len(tables)==5
expected=[[],[],[],[],[]]
for s in ['expanded','historical','confirmation']:
    h=get('21/holm',sample=s,block=6)
    x=[float(get('21/tests',sample=s,block=6,metric=m)['estimate']) for m in ('raw','hedged','delta')]
    expected[0].append([int(h['months']),*x,round(float(h['adj1']),3)])
    assert float(h['adj2'])==1
h=get('21/holm',sample='expanded',block=6)
assert (h['months'],h['days'],h['crash'])==('107','2186','109')
for method,scale in [('raw',0.0),('ols252',1.0),('direct252',1.0)]:
    q=dict(sample='expanded',method=method,scale=scale)
    g=get('22/grid',**q)
    t=get('22/tails',**q,frac=0.05)
    expected[1].append([round(float(g['beta']),3),*num(g,'mean_bp','mean_low','mean_high'),*num(t,'normal','win','crash','loss_share')])
for v in ['foreign','institution','individual','margin','credit']:
    expected[2].append([float(get('23/lp',freq='month',spec='main',variable=v,dep=d,h=h)['effect']) for h in [0,3] for d in ['raw','controlled']])
def pair(key,**kw):
    a,b=[get(key,dep=d,**kw) for d in ['raw','controlled']]
    return num(a,'effect')+num(b,'effect','low','high')
for u,p in [('all','all'),('ex_sa','ex_sa'),('ex_sk','ex_sk'),('all','both'),('both','all'),('both','both'),('both','common'),('both','neutral')]:
    expected[3].append(pair('24/lp',spec='base',metric='hhi',h=6,universe=u,portfolio=p))
expected[4]=[expected[3][-1],pair('24/dl',universe='both',portfolio='neutral',lags=6,current=False,metric='hhi')]
for state in ('down','up'):
    expected[4].append(pair('24/state',shock='both_hhi',portfolio='neutral',state=state,target='pnl',h=6))
for i,(tab,expect) in enumerate(zip(tables,expected),1):
    lines=tab.splitlines()[2:]
    assert len(lines)==len(expect)
    for line,values in zip(lines,expect):
        cells=line.split('|')[3 if i==4 else 2:-1]
        actual=list(map(float,re.findall(r'[+-]?\d+(?:\.\d+)?',' '.join(cells).replace('−','-'))))
        target=[v if (i==1 and j==4) or (i==2 and j==0) else round(v,2) for j,v in enumerate(values)]
        assert actual==target,(i,line,target)
    print(f'Table {i}: {len(lines)} rows OK')
for tag in ['observed','supplemental']:
    for k,n,flag,q in [('15/tests',48,'pass_both',dict(block=21,ref='hist')),('16/tests',16,'pass_rule',dict(block=21,case='net')),('19/tests',16,'passed',dict(block=6,metric='net_add'))]:
        a=rows(k,tag=tag,**q)
        assert len(a)==n and all(r[flag]=='False' for r in a),(k,tag)
q=rows('24/lp',universe='both',portfolio='neutral',spec='base')
a=[r for r in q if r['h'] in ('3','6') and r['dep'] in ('raw','controlled')]
assert len(a)==20 and min(float(r['adj']) for r in a)>.05
a=[r for r in rows('24/reallocation',universe='both') if r['h'] in ('3','6')]
assert len(a)==6 and min(float(r['adj']) for r in a)>.05
links=0
for f in root.rglob('*.md'):
    for target in re.findall(r'\[[^\]\n]*\]\(([^)\n]+)\)',f.read_text('utf-8-sig')):
        if target.startswith(('http://','https://','#')):continue
        p=(f.parent/unquote(target.split('#')[0])).resolve()
        assert p.is_relative_to(root) and p.exists(),(f,target)
        links+=1
assert len(list((root/'runs').glob('R*/RUN.md')))==24
print('Checks passed. Local paths:',links)

