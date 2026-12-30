"""Separate price sensitivity from trade selection and sample-date changes."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from .r002 import load, panels, settle, save, summary, make_daily, mark_stats, metrics, bridge
from .r001 import sha


def neighboring(g,path):
    # Exclude both target calls. A turnover threshold is a diagnostic only.
    candidates=g.loc[g.flag]
    c=pd.read_parquet(path,filters=[("kind","=","monthly"),("cp","=","C"),
                                   ("date","in",list(candidates.entry.unique())),
                                   ("volume",">=",100.),("close",">",0.)])
    check=[]
    new=g.copy()
    for i,z in candidates.iterrows():
        a=c[(c.date==z.entry)&(c.expiry==z.expiry)].sort_values("strike")
        lo=a.loc[a.strike<z.k1].iloc[-1]
        hi=a.loc[a.strike>z.k2].iloc[0]
        assert 0<=lo.close-hi.close<=hi.strike-lo.strike
        # Mean of two linearly interpolated values equals interpolation at their midpoint.
        k=(z.k1+z.k2)/2
        price=np.interp(k,[lo.strike,hi.strike],[lo.close,hi.close])
        new.loc[i,"mid"]=price
        check.append(dict(entry=z.entry,m=z.m,k1=z.k1,k2=z.k2,klo=lo.strike,khi=hi.strike,
                          vlo=lo.volume,vhi=hi.volume,plo=lo.close,phi=hi.close,observed=z.mid,
                          proxy=price,impact_bp=1e4*(price-z.mid)*z.growth/z.s0))
    return pd.DataFrame(check),new


def supplemental(data,g,q,chain):
    stock=settle(g)
    diag,replaced=neighboring(g,chain)
    # Extra annual 100bp only on negative cash balances.
    neg=g.copy()
    rates=data.rf+.01*data.index.to_series().diff().dt.days/365
    debt=(1+rates.fillna(0)).cumprod()
    j=stock.premium.lt(stock.cost)
    neg.loc[j,"growth"]=g.expiry.map(debt)/g.entry.map(debt)
    # 100% relative price haircut diagnostic at unchanged payoff is not a trading rule.
    zero=g.copy()
    zero.loc[g.flag,"mid"]=0.
    scenarios=[summary(settle(replaced),"neighbor"), summary(settle(neg),"debt100"),
               summary(settle(zero),"no_flag_premium")]
    marks=[]
    for sign,mode in [(-1,"lower_mark"),(1,"higher_mark")]:
        stress=q.copy()
        hit=stress.bad&(stress.step>1)
        stress.loc[hit,"mid"]+=sign*stress.loc[hit,"violation"]/2
        daily=make_daily(data,stock,stress)
        m,_=mark_stats(data,daily)
        a=m.loc[m["mode"].eq("common")].copy()
        a["mode"]=mode
        marks.append(a)
    return diag,pd.concat(scenarios),pd.concat(marks)


def gain_loss(x):
    out=[]
    for m,r in x[x.sold].groupby("m"):
        win=r.loc[r.overlay>0,"overlay"]
        loss=r.loc[r.overlay<0,"overlay"]
        out.append(dict(m=m,n=len(r),wins=len(win),losses=len(loss),win_rate=len(win)*100/len(r),
                        win_bp=1e4*win.mean(),loss_bp=1e4*loss.mean(),fee_loss=(r.cost>r.premium).sum(),
                        worst3_share=loss.nsmallest(3).sum()/loss.sum()*100,
                        worst3_mean_bp=loss.nsmallest(3).sum()*1e4/134))
    return pd.DataFrame(out)


def crossover(x):
    """Fractional haircut applied to every flagged sale price, same quantities."""
    def terminal(m,h):
        v=x[x.m.eq(m)]
        return np.log1p(v.ret-h*v.flag*v.premium*v.growth).sum()
    roots=[]
    for adjust8 in (False,True):
        def diff(h):
            return terminal(5,h)-terminal(8,h if adjust8 else 0)
        left,right=0.,1.
        assert diff(left)>0>diff(right)
        for _ in range(55):
            middle=(left+right)/2
            if diff(middle)>0:
                left=middle
            else:
                right=middle
        roots.append(dict(adjust8=adjust8,discount_pct=100*middle,log_diff=diff(middle)))
    return pd.DataFrame(roots)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    data,ent,q,_=load(args.root)
    g=panels(data,ent,q)
    chain=args.root/"data/interim/k200_options.parquet"
    assert sha(chain)==Path("runs/R001/inputs.sha256").read_text().splitlines()[1].split()[0]
    diag,scen,marks=supplemental(data,g,q,chain)
    save(diag,args.out,"neighbors")
    save(scen,args.out,"extra_scenarios")
    save(marks,args.out,"mark_only")
    x=settle(g)
    save(gain_loss(x),args.out,"win_loss")
    save(crossover(x),args.out,"crossover")
    b=bridge(data,x,q)
    rows=[]
    for name in ("p002","old","day1_zero","day1_net"):
        r=b.stock+b[name]
        rows.append(dict(scenario=name,**metrics(r.values,b.stock.values,x[x.m.eq(5)].days.values)))
    save(pd.DataFrame(rows),args.out,"bridge_metrics")
    print(scen[["scenario","m","cagr","up","down","es95"]].round(5).to_string(index=False))
    print(marks.to_string(index=False))


if __name__=="__main__":
    main()
