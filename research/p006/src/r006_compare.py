"""R006 paired monthly, matched event and sensitivity estimates."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .r002 import save, es
from .r004 import summary, tail_weights
from .r004_match import interval, capture
from .r006 import POLICIES

SEED,N=6006,5000


def aggregate(z):
    rows=[]
    for (stage,when),d in z[z.valid].groupby(["stage","when"]):
        err=d.prior_error_pp.abs()
        a=dict(stage=stage,when=when,n=len(d),roll_more_negative=(d.gamma_diff<0).sum(),
               mean_buy_pct=100*(1-d.keep.mean()),min_buy_pct=100*(1-d.keep.max()),
               max_buy_pct=100*(1-d.keep.min()),match_err=(d.roll_E-d.buy_E).abs().max(),
               prior_n=err.count(),prior_mae=err.mean(),prior_max=err.max())
        a.update(d.select_dtypes("number").mean().to_dict())
        rows.append(a)
    return pd.DataFrame(rows)


def scenario_summary(data):
    rows=[]
    for (stage,fee,screen,carry),g in data.groupby(["stage","fee_bp","screen","carry"]):
        t=g[g.matched]
        u=t[t.end_move_pct>0]
        v=t[t.end_move_pct<0]
        pop=g.stock.to_numpy()
        rows.append(dict(stage=stage,fee_bp=fee,screen=screen,carry=carry,n=len(g),active=len(t),
            buy_pct=100*t.buy_frac.mean(),gamma_diff=t.gamma_diff.mean(),gamma_negative=(t.gamma_diff<0).sum(),
            gap_bp=g.gap_bp.mean(),gap_active_bp=t.gap_bp.mean(),up_n=len(u),gap_up_bp=u.gap_bp.mean(),
            down_n=len(v),gap_down_bp=v.gap_bp.mean(),
            gap_U_pp=capture(pop,g.roll.to_numpy())[0]-capture(pop,g.buy.to_numpy())[0],
            gap_D_pp=capture(pop,g.roll.to_numpy())[1]-capture(pop,g.buy.to_numpy())[1],
            extra_es_bp=1e4*(es(g.roll.to_numpy())-es(g.buy.to_numpy()))))
    return pd.DataFrame(rows)


def paired(d,j):
    def take(name):
        return d[name].to_numpy()[j]
    def avg(v,mask):
        n=mask.sum(axis=-1)
        return np.divide(np.where(mask,v,0.).sum(axis=-1),n,out=np.full(n.shape,np.nan),where=n>0)
    x,r,b=map(take,["stock","roll","buy"])
    done=take("matched")
    up=done & (take("end_move_pct")>0)
    down=done & (take("end_move_pct")<0)
    post=avg(take("tr_post_pct"),up)
    return dict(gap_bp=take("gap_bp").mean(axis=-1),prior_gap_bp=take("prior_gap_bp").mean(axis=-1),
                U_pp=capture(x,r-b)[0],D_pp=capture(x,r-b)[1],ES_bp=1e4*(es(r)-es(b)),
                gap_active_bp=avg(take("gap_bp"),done),gamma=avg(take("gamma_diff"),done),
                gap_up_bp=avg(take("gap_bp"),up),gap_down_bp=avg(take("gap_bp"),down),
                post_up_pp=100*avg(take("diff_tr_pct"),up)/post,
                down_loss_pp=avg(take("diff_maxloss"),down),
                dip_loss_pp=avg(take("diff_maxloss"),done & (take("index_low_pct")<0)))


def bootstrap(d,stage):
    n=len(d)
    stats=paired(d,np.arange(n)[None,:])
    rows=[]
    for block in [3,6,12]:
        starts=np.random.default_rng(SEED).integers(n,size=(N,(n+block-1)//block))
        idx=((starts[:,:,None]+np.arange(block))%n).reshape(N,-1)[:,:n]
        for k,v in paired(d,idx).items():
            rows.append(dict(stage=stage,block=block,metric=k,estimate=stats[k][0],**interval(v)))
    return rows


def influence(d,stage):
    yr=d.expiry.str[:4]
    skip=[("all","none",d.base.notna())]
    skip.extend(("expiry",date,d.expiry!=date) for date in d.loc[d.matched,"expiry"])
    skip.extend(("year",y,yr!=y) for y in sorted(yr.unique()))
    rows=[]
    for name,key,mask in skip:
        x=d[mask]
        res=paired(x,np.arange(len(x))[None,:])
        rows.append(dict(stage=stage,exclude=name,key=key,n=len(x),active=x.matched.sum(),
                         **{k:v[0] for k,v in res.items()}))
    return rows


def terminal(a):
    """Piecewise-linear net advantage. Interpolate roots at exact strike knots."""
    roots=[]
    curves=[]
    for x in a[a.matched].itertuples():
        assert x.k1<x.k2<x.new1<x.new2 and 0<x.keep<1
        def gap(s):
            def pay(k):
                return np.maximum(s-k,0.)
            return x.cash_adv_bp+5000/x.s0*(x.keep*(pay(x.k1)+pay(x.k2))-pay(x.new1)-pay(x.new2))
        far=x.new2+max(0.,gap(x.new2))*x.s0/(10000*(1-x.keep))+1.
        k=np.array([x.k1,x.k2,x.new1,x.new2,far])
        y=gap(k)
        assert y[0]<0<y[2] and y[-1]<0 and abs(gap(x.st)-x.gap_bp)<1e-8
        i=int(y[1]<0)
        j=2+int(y[3]>0)
        def root(n):
            return k[n]-y[n]*(k[n+1]-k[n])/(y[n+1]-y[n])
        low,high=root(i),root(j)
        assert max(abs(gap(low)),abs(gap(high)))<1e-8
        assert (low<x.st<high)==(x.gap_bp>0)
        roots.append(dict(stage=x.stage,base=x.base,expiry=x.expiry,order_spot=x.order_spot,
                          lower=low,upper=high,lower_pct=100*(low/x.order_spot-1),
                          upper_pct=100*(high/x.order_spot-1),move=x.end_move_pct,
                          actual_gap_bp=x.gap_bp,inside=low<x.st<high))
        h=np.arange(-40,81)/10
        curves.append(pd.DataFrame(dict(stage=x.stage,base=x.base,move_pct=h,
                                gap_bp=gap(x.order_spot*(1+h/100)))))
    return pd.DataFrame(roots),pd.concat(curves,ignore_index=True)


def main(out):
    def read(f):
        return pd.read_csv(out/(f+".csv"))
    cycles=read("cycles")
    z=read("exposures")
    events=read("events")
    results,tail,rep,leave=[],[],[],[]
    for stage,g in cycles.groupby("stage"):
        g=g.sort_values("base").reset_index(drop=True)
        assert g.base.nunique()==len(g)==134
        assert list(g.base[1:])==list(g.expiry[:-1])
        days=(pd.to_datetime(g.expiry)-pd.to_datetime(g.base)).dt.days.to_numpy()
        for arm in POLICIES:
            v=g[arm].to_numpy()
            w=tail_weights(v)
            stats=summary(g.stock.to_numpy(),v,days)
            results.append(dict(stage=stage,arm=arm,active=(g[arm]!=g.H).sum(),
                                extra_bp=1e4*(g[arm]-g.H).mean(),**stats))
            for i in np.flatnonzero(w):
                tail.append(dict(stage=stage,arm=arm,expiry=g.expiry.iloc[i],weight=w[i],r=v[i],
                                 scheduled=g.scheduled.iloc[i],matched=g.matched.iloc[i]))
        ev=events[events.stage==stage].set_index("base")
        risk=z[(z.stage==stage)&(z.when=="order_date")&z.valid].set_index("base")
        g["gamma_diff"]=g.base.map(risk.gamma_diff)
        for field in ["diff_tr_pct","tr_post_pct","diff_maxloss","index_low_pct"]:
            g[field]=g.base.map(ev[field])
            assert g[field].notna().equals(g.matched)
        rep.extend(bootstrap(g,stage))
        leave.extend(influence(g,stage))
    roots,curves=terminal(cycles)
    for name,df in dict(crossings=roots,terminal=curves,policy=pd.DataFrame(results),tail=pd.DataFrame(tail),exposure_summary=aggregate(z),
                        sensitivity=scenario_summary(read("scenario_cycles")),
                        bootstrap=pd.DataFrame(rep),influence=pd.DataFrame(leave)).items():
        save(df,out,name)
    print(pd.DataFrame(results)[["stage","arm","active","extra_bp","up","down","es95","cycle_mdd","cagr"]].round(5).to_string(index=False))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    main(ap.parse_args().out)
