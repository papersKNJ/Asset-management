"""Basel-style 99% one-day traffic lights on the R004 close-only series."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

MODELS = ['delta_normal','delta_gamma','cornish_fisher','partial_mc','full_mc']


def zone(n):
    return np.where(n < 5, 'green', np.where(n < 10, 'amber', 'red'))


def windows(loss, var, method, model):
    assert loss.index.equals(var.index) and loss.index.is_unique and loss.index.is_monotonic_increasing
    missing = ~np.isfinite(loss) | ~np.isfinite(var)
    hit = ~missing & (loss > var)
    a = pd.DataFrame(dict(loss=loss, var=var, missing=missing, hit=hit,
                          exception=hit | missing, method=method, model=model))
    w = a[['hit','missing','exception']].rolling(250).sum().dropna().astype(int)
    w['start'] = a.index[:-249]
    w['observed'] = 250-w.missing
    w['zone'] = zone(w.exception)
    w['method'],w['model'] = method,model
    return a,w


def main(src,out):
    f = pd.read_csv(src/'forecasts.csv',parse_dates=['date','next_date'])
    b = pd.read_csv(src/'daily.csv',parse_dates=['date']).set_index('date')
    summary = pd.read_csv(src/'summary.csv').set_index(['method','model'])
    panels,events,rows = [],[],[]
    for method,d in f.groupby('method'):
        d = d.set_index('next_date')
        assert d.index.equals(b.index[251:]) and d.date.tolist()==b.index[250:-1].tolist()
        np.testing.assert_allclose(d.loss,-b.nav.diff().reindex(d.index),atol=1e-9,equal_nan=True)
        d = d.loc[d[MODELS].dropna().index[0]:]
        for m in MODELS:
            a,w = windows(d.loss,d[m],method,m)
            events.append(a[a.exception])
            panels.append(w)
            valid = a[d.valid]
            old = summary.loc[method,m]
            assert not valid.missing.any() and len(valid)==old.n and valid.hit.sum()==old.breaches
            last = w.iloc[-1]
            recent = valid.tail(250)
            count = int(recent.hit.sum())
            equiv = 250*valid.hit.sum()/len(valid)
            rounded = int(np.floor(equiv+.5))
            rows.append(dict(method=method,model=m,start=last.start,end=w.index[-1],
                             hits=last.hit,missing=last.missing,exceptions=last.exception,zone=last.zone,
                             valid_start=recent.index[0],valid_end=recent.index[-1],
                             valid_hits=count,valid_zone=zone(count).item(),
                             lee_equiv=equiv,lee_rounded=rounded,lee_zone=zone(rounded).item(),
                             **{c:int((w.zone==c).sum()) for c in ('green','amber','red')}))
    all_w = pd.concat(panels)
    ends = b.index.to_series().groupby(b.index.to_period('Q')).max().iloc[:-1]
    all_w.loc[all_w.index.isin(ends)].to_csv(out/'quarterly.csv')
    all_w.to_csv(out/'rolling.csv')
    pd.concat(events).to_csv(out/'exceptions.csv')
    report = pd.DataFrame(rows)
    report.to_csv(out/'summary.csv',index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
