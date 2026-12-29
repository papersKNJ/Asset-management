"""Verify the published tables with the Python standard library."""
from collections import defaultdict
from pathlib import Path
from statistics import fmean
import csv
import math

root = Path(__file__).resolve().parent / 'runs'


def rows(name, **where):
    with (root / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if all(row[key] == str(value) for key, value in where.items()):
                yield row


def check(a, b):
    if not math.isclose(float(a), float(b), abs_tol=1e-10, rel_tol=1e-9):
        raise ValueError((a, b))


def month(s):
    year, num = map(int, s.split('-'))
    return 12 * year + num


def verify():
    model = 'level_add_term'
    net = []
    for r in rows('pc26/ledger', h=6, train=36, model=model, use='True'):
        gap = float(r['gross']) - float(r['fixed_gross']) - .001 * (float(r['trade']) - float(r['fixed_trade']))
        check(gap, r['gap'])
        net.append(gap)
    check(len(net), 51)
    policy, = rows('pc26/policies', h=6, train=36, model=model, universe='base', sample='all', ref='fixed', bp=10)
    check(fmean(net) * 12, policy['annual'])
    terms = list(rows('pc27/timeseries', universe='base', sample='all', target=model, model='FF5M', lag=12))
    check(len(terms), 7)
    check(sum(float(t['contribution']) for t in terms), fmean(net))
    alpha, = [float(t['coef']) for t in terms if t['term']=='const']
    primary = sorted(rows('pc27/primary'), key=lambda r: float(r['p']))
    check(len(primary), 11)
    adjusted = 0
    for j, row in enumerate(primary):
        adjusted = min(1, max(adjusted, (11-j) * float(row['p'])))
        check(adjusted, row['holm'])
        if row['target'] == model:
            check(alpha, row['coef'])
    print(f'51 months | annual excess {1200*fmean(net):+.2f} pp | six-factor alpha {1200*alpha:+.2f} pp')
    slopes = defaultdict(dict)
    for r in rows('pc27/slopes'):
        k = (r['model'], r['target'], r['variable'])
        slopes[k][month(r['month'])] = float(r['slope'])
    count = 0
    for r in rows('pc27/fmb', lag=12):
        k = (r['model'], r['target'], r['variable'])
        v = slopes[k]
        n = len(v)
        check(n, r['n'])
        avg = fmean(v.values())
        check(avg, r['coef'])
        errors = {t:y-avg for t,y in v.items()}
        var = sum(e*e for e in errors.values())
        for h in range(1, 13):
            var += 2*(1-h/13)*sum(e*errors.get(t-h,0) for t,e in errors.items())
        check(math.sqrt(max(var,0)/n/(n-1)), r['se'])
        count += 1
    check(count, len(slopes))
    print(f'OK | {count} Fama-MacBeth means and HAC standard errors | 11 Holm adjustments')


if __name__ == '__main__':
    verify()
