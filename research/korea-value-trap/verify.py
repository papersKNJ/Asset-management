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


def check_holm(table, p, adjusted):
    high = 0
    for i, r in enumerate(sorted(table, key=lambda x: float(x[p]))):
        high = min(1, max(high, (len(table) - i) * float(r[p])))
        check(high, r[adjusted])


def verify_paths():
    w = {r['month']: r for r in rows('pc28/weights', use='True')}
    check(len(w), 51)
    for r in w.values():
        for k in 'AB':
            for scale in (25, 50, 75):
                check(r[k + str(scale)], .5 + (float(r[k]) - .5) * scale / 100)
    net = defaultdict(list)
    for r in rows('pc28/attribution'):
        key = r['model'], r['ref']
        m = w[r['month']]
        check(r['old'], m[key[1]])
        check(r['new'], m[key[0]])
        check(r['DS'], float(m['D']) - float(m['S']))
        check(r['net'], (float(r['new']) - float(r['old'])) * float(r['DS']) + float(r['cost']))
        for fields in [('reduce', 'expand', 'flip', 'cost'), ('strong', 'weak', 'cost')]:
            check(r['net'], sum(float(r[f]) for f in fields))
        net[key].append(float(r['net']))
    primary = list(rows('pc28/primary'))
    check(len(primary), 8)
    check_holm(primary, 'p', 'holm')
    for r in primary:
        values = net[r['model'], r['ref']]
        check(len(values), 51)
        check(r['annual'], 12 * fmean(values))
    annual = 12 * fmean(net['C', 'A'])
    paths = rows('pc28/paths', universe='base', model='C', ref='A')
    years = rows('pc28/year_parts', model='C', ref='A')
    check(annual, sum(float(r['net']) for r in paths if r['state'] != 'all'))
    check(annual, sum(float(r['net']) for r in years))
    print(f'R028 OK | 8 comparisons | C minus A {annual*100:+.2f} pp/year')


def verify_caps():
    for cap in (.05, .10, .15, .20):
        tag = f'cap{round(100*cap)}'
        limits = {r['month']: r for r in rows('pc29/concentration', cap=cap)}
        monthly = list(rows('pc29/monthly', universe=tag))
        check(len(limits), 115)
        check(len(monthly), 115)
        for r in monthly:
            c = limits[r['month']]
            if c['feasible'] == 'True':
                if float(c['worst_max']) > cap + 1e-10:
                    raise ValueError((tag, r['month']))
            elif r['valid'] == 'True' or r['G']:
                raise ValueError(('infeasible', tag, r['month']))
            if r['valid'] == 'True':
                check(r['DS'], float(r['D']) - float(r['S']))
        n = sum(all(x['valid'] == 'True' for x in monthly[i:i+6]) for i in range(len(monthly)-5))
        result, = rows('pc29/main', universe=tag, model='plus6', term='G')
        check(result['n'], n)
        if cap > .05:
            policy = {r['model']: float(r['excess']) for r in rows('pc28/policy', universe=tag)}
            pair, = rows('pc28/pairs', universe=tag, model='C', ref='A', sample='all', lag=12, bp=10)
            check(policy['C'] - policy['A'], pair['annual'])
    main = [r for r in rows('pc29/main', model='plus6', term='G') if r['holm_p_wild']]
    check(len(main), 3)
    check_holm(main, 'p_wild', 'holm_p_wild')
    check_holm(main, 'p', 'holm_p')
    print('R029 OK | 4 cap scenarios | 3 full-sample comparisons')


if __name__ == '__main__':
    verify()
    verify_paths()
    verify_caps()
