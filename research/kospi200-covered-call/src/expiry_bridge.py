"""H054 follow-up on R009 expiry events. All prices per underlying unit."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr


def put(A,K,D,w):
    d=np.log(A/(D*K))/w+w/2
    return D*K*ndtr(w-d)-A*ndtr(-d)


def run(root,out):
    sys.path.append(str(root/'.venv/Lib/site-packages'))
    data=root/'data/interim'
    events=pd.read_csv('runs/R009/tables/crosscheck_deep.csv',parse_dates=['date','next_date']).query('roll')
    book=pd.read_csv('runs/R004/daily.csv',parse_dates=['date','expiry'],index_col='date')
    legs=pd.read_csv('runs/R004/legs.csv',parse_dates=['date'])
    other=pd.read_csv('runs/R007/legs.csv',parse_dates=['date'])
    ref=pd.read_csv('runs/R009/chain/parity.csv',parse_dates=['date'],index_col='date')
    tr=pd.read_parquet(data/'aux_index.parquet')['코스피 200 TR']
    fut=pd.read_parquet(data/'k200_futures.parquet')
    chain=pd.read_parquet(data/'k200_options.parquet',filters=[('kind','=','monthly')],
                          columns='date expiry strike cp close volume'.split())
    chain=chain[chain.date.isin(events.date)&(chain.close>0)&(chain.volume>0)]
    cases,detail,anchors,checks=[],[],[],[]
    for row in events.itertuples():
        t,u=row.date,row.next_date
        b,y=book.loc[t],book.loc[u]
        assert b.expiry==u and y.roll and book.index[book.index.get_loc(t)+1]==u
        pair=legs[legs.date==t].sort_values('strike')
        K=pair.strike.to_numpy()
        S=b.spot
        payoff=np.maximum(y.spot-K,0)
        interest=y.interest/b.n
        base=S-y.spot+payoff.mean()-interest
        critical=base-row.v
        D=np.exp(-b.rate*b.dte/365)
        w=pair.iv.to_numpy()*np.sqrt(b.dte/365)
        q=chain[(chain.date==t)&(chain.expiry==u)].pivot(index='strike',columns='cp',values=['close','volume'])
        P=q['close'].loc[K,'P'].to_numpy()
        assert np.isfinite(P).all()
        np.testing.assert_allclose(q['close'].loc[K,'C'],pair.mark)
        pool=q.drop(index=K).dropna()
        near=sorted((abs(j/S-1),-min(pool['volume'].loc[j]),j) for j in pool.index if abs(j/S-1)<=.03)
        idx=[j for _,_,j in near]
        Avals=(pool['close'].C-pool['close'].P+D*pool.index).loc[idx].to_numpy()
        assert len(Avals)>=5
        A=np.median(Avals[:5])
        implied_put=put(S,K,D,w)
        forward_put=put(A,K,D,w)
        iv=S-D*K+implied_put
        black=A-D*K+forward_put
        parity=A-D*K+P
        np.testing.assert_allclose(iv,pair.theory,atol=1e-10)
        losses=[base-c.mean() for c in (pair.mark,iv,black,parity)]
        np.testing.assert_allclose([*losses,A,payoff.mean(),y.premium],
            [row.loss_pt,row.ref_loss,row.black_loss,row.parity_loss,ref.at[t,'A_t'],y.settlement/b.n,y.op],
            atol=1e-9,rtol=1e-10)
        np.testing.assert_allclose(losses[3]-losses[1],S-A+implied_put.mean()-P.mean(),atol=1e-10)
        selected=row.both_removed and row.hit
        if selected:
            assert (y.spot>K).all() and losses[1]<=row.v<losses[3]
            np.testing.assert_allclose(base,S-K.mean()-interest,atol=1e-10)
            alt=other[other.date==t].sort_values('strike').neighbor.to_numpy()
            np.testing.assert_allclose(alt,pair.iv,atol=1e-12)
        acrit=critical+D*K.mean()-P.mean()
        def pl(a):
            return base-a+D*K.mean()-P.mean()
        for i,j in enumerate(idx):
            anchors.append(dict(date=t,rank=i+1,strike=j,call=pool.at[j,('close','C')],
                put=pool.at[j,('close','P')],call_volume=pool.at[j,('volume','C')],
                put_volume=pool.at[j,('volume','P')],A=Avals[i],loss=pl(Avals[i]),
                hit=pl(Avals[i])>row.v,omit_loss=pl(np.median(np.delete(Avals[:5],i))) if i<5 else np.nan))
        for i,k in enumerate(K):
            detail.append(dict(date=t,expiry=u,strike=k,call=pair.mark.iloc[i],iv=pair.iv.iloc[i],
                source=pair.iv_source.iloc[i],call_volume=pair.volume.iloc[i],put=P[i],
                put_volume=q.at[k,('volume','P')],iv_put=implied_put[i],iv_call=iv[i],
                black_call=black[i],parity_call=parity[i],settlement=payoff[i]))
        sens={'top3':np.median(Avals[:3]),'top5':A,'top7':np.median(Avals[:7]),
              'all3pct':np.median(Avals),'spot':S}
        ft=fut[(fut.date==t)&fut.expiry_code.astype(str).eq(u.strftime('%Y%m'))]
        if len(ft)==1:
            sens['same_month_future']=ft.close.iloc[0]*D
        for method,val in sens.items():
            checks.append(dict(date=t,expiry=u,method=method,A=val,loss=pl(val),var=row.v,hit=pl(val)>row.v))
        cases.append(dict(date=t,expiry=u,selected=selected,spot=S,final=y.spot,mean_k=K.mean(),
            payoff=payoff.mean(),interest=interest,base=base,var=row.v,threshold=critical,
            close=pair.mark.mean(),iv=iv.mean(),black=black.mean(),parity=parity.mean(),
            close_loss=losses[0],iv_loss=losses[1],black_loss=losses[2],parity_loss=losses[3],
            iv_margin=losses[1]-row.v,parity_margin=losses[3]-row.v,
            A=A,F=A/D,A_critical=acrit,spot_minus_A=S-A,discount=K.mean()*(1-D),
            iv_put=implied_put.mean(),actual_put=P.mean(),put_effect=implied_put.mean()-P.mean(),
            forward_step=losses[2]-losses[1],put_step=losses[3]-losses[2],
            mad=abs(Avals[:5]-A).median() if isinstance(Avals,pd.Series) else np.median(abs(Avals[:5]-A)),
            n_pairs=len(idx),single_hits=sum(pl(Avals[:5])>row.v),
            omit_hits=sum(pl(np.median(np.delete(Avals[:5],i)))>row.v for i in range(5)),
            tr_gap=S*(tr.loc[u]/tr.loc[t]-y.spot/S),delta=row.net_delta,gamma=row.gamma_unit,
            h=row.h,sd=row.sd,q=row.q))
    a=pd.DataFrame(cases)
    assert len(a)==10 and a.selected.sum()==5
    out.mkdir(exist_ok=False,parents=True)
    for key,x in [('cases',a[a.selected]),('controls',a),('legs',detail),('anchors',anchors),('sensitivity',checks)]:
        pd.DataFrame(x).to_csv(out/(key+'.csv'),index=False)
    print(a[a.selected].T.to_string(index=True))


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
