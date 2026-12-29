# Post-hoc checks for extreme and negative forecasts.
import pandas as pd
from pathlib import Path
import sys

out=Path(sys.argv[1])
d=pd.read_csv(out/'daily_es.csv',parse_dates=['next_date'])
d=d[d.valid].copy()
d['es_pct']=100*d.es/d.nav
d['negative']=d.es<0
d['sample']=d.next_date.dt.year.eq(2026).map({True:'2026',False:'pre2026'})
d['es_floor_pct']=d.es_pct.clip(lower=0)
d.groupby(['confidence','method','model','sample']).agg(
    n=('date','size'),hits=('hit','sum'),mean=('es_pct','mean'),median=('es_pct','median'),
    maximum=('es_pct','max'),negative=('negative','sum'),mean_floored=('es_floor_pct','mean'),
    gap=('gap_pct','mean')).to_csv(out/'sensitivity.csv')
