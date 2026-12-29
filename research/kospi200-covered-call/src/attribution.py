"""R007. All additive P&Ls in bp of opening NAV, profit positive."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import ndtr


def call(s,k,t,v,r):
    width = v*np.sqrt(t)
    d = (np.log(s/k)+r*t)/width+width/2
    return (s*ndtr(d)-k*np.exp(-r*t)*ndtr(d-width),ndtr(d),
            np.exp(-d*d/2)/(s*width*np.sqrt(2*np.pi)))


def neighbors(legs, path):
    chain = pd.read_parquet(path, filters=[('kind','=','monthly'),('cp','=','C')],
                            columns='date expiry strike iv iv_ok'.split())
    keys = ['date','expiry','strike']
    c = chain.merge(legs[keys], on=keys, how='left', indicator=True, validate='1:1')
    c = c[c.iv_ok & (c.iv>0) & (c._merge=='left_only')].sort_values(keys)
    groups = {(t,e):(g.strike.to_numpy(), g.iv.to_numpy()/100)
              for (t,e),g in c.groupby(keys[:2])}
    rows = []
    for x in legs.itertuples():
        k,v = groups[x.date,x.expiry]
        rows.append((np.interp(x.strike,k,v), x.strike<k[0] or x.strike>k[-1]))
    return np.array(rows).T


def split(s,u,k,t,h,r,j,v,w,m,l,n):
    # Per contract arrays, n positive covered quantity. h is remaining time at close.
    a,d,g = call(s,k,t,v,r)
    b = call(u,k,t,v,r)[0]
    def end(rate,vol):
        return np.where(h==0,np.maximum(u-k,0),call(u,k,np.maximum(h,1e-12),vol,rate)[0])
    c,e,f = end(r,v),end(j,v),end(j,w)
    ds = u-s
    delta = n*(1-d)*ds
    gamma = -.5*n*g*ds**2
    vega = -n*s*s*g*v*t*(w-v)
    return dict(delta=delta,gamma=gamma,spot_resid=n*(ds+a-b)-delta-gamma,
                time=n*(b-c),rate_move=n*(c-e),vega=vega,iv_resid=n*(e-f)-vega,
                basis=n*((m-a)-(l-f)),open_gap=n*(m-a),end_gap=n*(l-f))


def run(root,out):
    sys.path.append(str(root/'.venv/Lib/site-packages'))
    src = Path('runs/R004')
    book = pd.read_csv(src/'daily.csv',parse_dates=['date','expiry'],index_col='date')
    legs = pd.read_csv(src/'legs.csv',parse_dates=['date','expiry']).sort_values(['date','strike'])
    chain = root/'data/interim/k200_options.parquet'
    legs['neighbor'],legs['edge'] = neighbors(legs,chain)
    f = pd.read_csv('runs/R006/daily_es.csv',parse_dates=['date','next_date'])
    f = f[f.valid & (f.method=='EWMA') & (f.model=='cornish_fisher') & (f.confidence==.99)].set_index('date')
    old = pd.read_csv(src/'forecasts.csv',parse_dates=['date'])
    old = old[old.valid & (old.method=='EWMA')].set_index('date')
    pd.testing.assert_index_equal(f.index,old.index)
    np.testing.assert_allclose(f['var'],old.cornish_fisher,atol=1e-9)
    x = book.loc[f.index]
    y = book.shift(-1).loc[f.index]
    assert (book.index.to_series().shift(-1).loc[f.index]==f.next_date).all()
    roll = y.roll.astype(bool)
    assert ((x.expiry==f.next_date)==roll).all()
    z = f[['next_date','nav']].copy()
    mult = 10000/x.nav
    for key in ['loss','var','es']:
        z[key] = f[key]*mult
    z['hit'] = z.loss>z['var']
    assert (z.hit==f.hit).all() and len(z)==2426 and z.hit.sum()==40
    z['excess'] = (z.loss-z['var']).clip(lower=0)
    z['proxy'],z['roll'],z['dte'] = x.iv_proxy,roll,x.dte
    z['spot_pct'] = 100*(y.spot/x.spot-1)
    z['shock'] = z.spot_pct/100/old.sigma
    z['moneyness'] = x.spot/((x.k1+x.k2)/2)-1
    z['net_delta'] = x.delta/x.n
    z['stock'] = x.n*(y.spot-x.spot)*mult
    z['calls'] = (x.op-y.op+y.premium-y.settlement)*mult
    z['cash'] = y.interest*mult
    z['theta_linear'] = x.theta*(f.next_date-f.index).dt.days*mult
    z['min_volume'] = legs.groupby('date').volume.min()
    z['neighbor_edge'] = legs.groupby('date').edge.max().astype(bool)
    z['end_proxy'] = (~roll)&y.iv_proxy.astype(bool)
    parts = ['delta','gamma','spot_resid','time','rate_move','vega','iv_resid','basis']
    detail = []
    for i in range(2):
        a = legs.iloc[i::2].set_index('date')
        b = a.shift(-1).loc[x.index]
        a = a.loc[x.index]
        assert (roll | (a.code==b.code)).all()
        end_mark = b.mark.where(~roll,(y.spot-a.strike).clip(lower=0))
        leg = a[['code','strike','volume','mark','iv_source','iv','neighbor']].copy()
        leg['end_mark'] = end_mark
        leg['end_iv'] = b.iv.where(~roll)
        for field,prefix in [('iv',''),('neighbor','alt_')]:
            args = [x.spot,y.spot,a.strike,x.dte/365,(x.expiry-f.next_date).dt.days/365,
                    x.rate,y.rate,a[field],b[field].where(~roll,a[field]),a.mark,end_mark,x.n/2]
            vals = split(*(v.to_numpy(float) for v in args))
            for key,val in vals.items():
                leg[prefix+key] = val*mult
                z[prefix+key] = z.get(prefix+key,0)+leg[prefix+key]
        detail.append(leg)
    for p in ['','alt_']:
        z[p+'error'] = z[[p+k for k in parts]].sum(axis=1,skipna=False)+z.cash+z.loss
        np.testing.assert_allclose(z[p+'error'],0,atol=1e-7)
        z[p+'model_hit'] = z.loss+z[p+'basis']>z['var']
        z[p+'removed'] = z.hit & ~z[p+'model_hit']
        z[p+'added'] = ~z.hit & z[p+'model_hit']
        z[p+'spot'] = z[p+'delta']+z[p+'gamma']+z[p+'spot_resid']
        z[p+'iv'] = z[p+'vega']+z[p+'iv_resid']
        z[p+'spot_hit'] = -z[p+'spot']>z['var']
    np.testing.assert_allclose(z.stock+z.calls+z.cash,-z.loss,atol=1e-7)
    np.testing.assert_allclose(z.delta,x.delta*(y.spot-x.spot)*mult,atol=1e-7)
    np.testing.assert_allclose(z.gamma,.5*x.gamma*(y.spot-x.spot)**2*mult,atol=1e-7)
    z['both_removed'] = z.removed & z.alt_removed
    z['class'] = np.select([z.both_removed,z.removed|z.alt_removed,z.spot_hit & z.alt_spot_hit],
                           ['basis_both','sensitive','spot_both'],default='other')
    z.loc[~z.hit,'class'] = 'no_hit'
    z['term'] = pd.cut(z.dte,[0,1,5,10,np.inf],labels=['1','2-5','6-10','11+'])
    z['money'] = pd.cut(z.moneyness,[-np.inf,-.05,-.01,.01,.05,np.inf],
                        labels=['deepOTM','OTM','ATM','ITM','deepITM'])
    z['volume'] = pd.cut(z.min_volume,[0,10,100,np.inf],labels=['1-10','11-100','101+'])
    z['direction'] = pd.cut(z.spot_pct,[-np.inf,-2,-.5,.5,2,np.inf])
    z['vol'] = pd.qcut(old.sigma,3,labels=['low','mid','high'])
    z['year'] = z.next_date.dt.year
    rows = []
    for col in ['proxy','roll','term','money','volume','direction','vol','year','class']:
        for name,q in z.groupby(col,observed=True):
            h = q[q.hit]
            rows.append(dict(group=col,value=name,n=len(q),hits=len(h),pf=100*q.hit.mean(),
                             removed=q.removed.sum(),added=q.added.sum(),alt_removed=q.alt_removed.sum(),
                             alt_added=q.alt_added.sum(),both=q.both_removed.sum(),excess_sum=h.excess.sum(),
                             **{k:h[k].mean() for k in ['loss','var','spot','iv','basis','alt_basis','time']}))
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    z.to_csv(out/'daily.csv')
    z[z.hit].sort_values('excess',ascending=False).to_csv(out/'events.csv')
    pd.concat(detail).join(z[['next_date','hit']]).query('hit').sort_index().to_csv(out/'legs.csv')
    events = z[z.hit].sort_values('excess',ascending=False)
    labels = dict(basis_both='괴리',spot_both='현물',sensitive='기준가 민감',other='복합')
    with (out/'cases.md').open('w',encoding='utf8') as fp:
        print('# R007 · CF 99% EWMA 초과 40일\n',file=fp)
        print('초과폭 내림차순. 지수 등락은 %, 나머지 금액은 예측일 NAV 대비 bp다. 손실과 VaR는 양수, 기여도는 이익이 양수다. 현물 효과는 매도 콜의 가격 반응을 포함한다. 시간 등은 시간·금리·현금 이자의 합이다. 반올림 전 기여도 합계는 손실의 음수와 같다.\n',file=fp)
        print('괴리는 두 기준가 모두 괴리 손익 제외 시 한도 이내, 기준가 민감은 한쪽만 한도 이내다. 나머지 중 두 기준 모두 현물 변화만으로 한도를 넘으면 현물, 그 외는 복합이다. 분류는 원인에 대한 확정 판정이 아니다.\n',file=fp)
        print('|실현일|분류|대체 IV|잔존일|지수 %|손실|VaR|초과폭|현물 효과|IV 효과|괴리|시간 등|',file=fp)
        print('|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',file=fp)
        for _,r in events.iterrows():
            values = [r.spot_pct,r.loss,r['var'],r.excess,r.spot,r.iv,r.basis,r.time+r.rate_move+r.cash]
            print('|'+ '|'.join([str(r.next_date.date()),labels[r['class']],'Y' if r.proxy else 'N',
                                 str(r.dte)]+[f'{v:.2f}' for v in values])+'|',file=fp)
    print(z.groupby('proxy')[['hit','removed','added','alt_removed','alt_added','both_removed']].sum())
    print(z[['error','alt_error']].abs().max())


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
