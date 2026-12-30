"""P006/R004. Static same-downside comparator. Inputs are net simple returns, not percents."""
import numpy as np
import pandas as pd
from .r002 import es

B, SEED = 5000, 6004


def capture(x, r):
    """TR sign determines the conditioning set for every policy."""
    def side(mask):
        num = np.where(mask, r, 0.).sum(axis=-1)
        den = np.where(mask, x, 0.).sum(axis=-1)
        return np.divide(num*100, den, out=np.full_like(num, np.nan, dtype=float), where=den!=0)
    return side(x>0), side(x<0)


def ratio(d, target):
    """Return a fraction. Do not project an infeasible target onto the nearest endpoint."""
    d, target = np.broadcast_arrays(np.asarray(d,float), np.asarray(target,float))
    ok = np.isfinite(d) & np.isfinite(target) & (np.abs(100-d)>1e-10)
    q = np.divide(100-target, 100-d, out=np.full_like(d,np.nan), where=ok)
    # Absorb floating point noise only at the exact boundaries.
    return np.where((q>=-1e-12)&(q<=1+1e-12),np.clip(q,0,1),np.nan)


def cycle_mdd(r):
    nav = (1+r).cumprod(axis=-1)
    return 100*(nav/np.maximum(np.maximum.accumulate(nav,axis=-1),1.)-1).min(axis=-1)


def risk(x, r):
    u, d = capture(x, r)
    return dict(up=u,down=d,es95=100*es(r),cycle_mdd=cycle_mdd(r))


def mix(x, h, q):
    return x + np.asarray(q)[...,None]*(h-x)


def match(x, h, target):
    """Accept vectorized resamples. Recompute ES and compounded drawdowns at q*."""
    _, d = capture(x,h)
    q = ratio(d,target)
    ret = mix(x,h,q)
    ans = dict(q_pct=q*100, **risk(x,ret))
    return {key:np.where(np.isfinite(q),value,np.nan) for key,value in ans.items()}


def ceiling(x, policies, target):
    """Max U subject to D<=target, one fixed strike policy at a time."""
    candidates=[]
    for m, h in policies.items():
        u, d = map(float,capture(x,h))
        if not np.isfinite(u+d+target):
            continue
        options=[0.,1.,float(ratio(d,target))]
        for q in options:
            if np.isfinite(q) and 100+q*(d-100)<=target+1e-10:
                candidates.append((100+q*(u-100),100+q*(d-100),m,q*100))
    if not candidates:
        return dict(best_up=np.nan,best_down=np.nan,best_m=np.nan,best_q_pct=np.nan)
    u,d,m,q=max(candidates,key=lambda a:(a[0],-a[1],-a[3]))
    return dict(best_up=u,best_down=d,best_m=m if q>0 else 0,best_q_pct=q)


def draws(n, block=6):
    starts=np.random.default_rng(SEED).integers(n,size=(B,(n+block-1)//block))
    return ((starts[:,:,None]+np.arange(block))%n).reshape(B,-1)[:,:n]


def interval(v):
    ok=np.isfinite(v)
    lo,hi=np.quantile(v[ok],[.025,.975]) if ok.any() else (np.nan,np.nan)
    return dict(lo=lo,hi=hi,valid=int(ok.sum()),invalid_pct=100*(1-ok.mean()))


def compare(x,h,policy):
    """Gap in percentage points. Positive excess ES in bp means a worse loss tail."""
    p=risk(x,policy)
    a=match(x,h,p["down"])
    return dict(policy_up=p["up"],policy_down=p["down"],policy_es95=p["es95"],
                policy_cycle_mdd=p["cycle_mdd"],**a,G_pp=p["up"]-a["up"],
                extra_es_bp=100*(p["es95"]-a["es95"]))


def trailing(x,h,policy,window=36):
    """At month i, all fit inputs stop at i-1. Keep one row even during warmup."""
    q=np.full(len(x),.5)
    why=np.full(len(x),"warmup",dtype=object)
    for i in range(window,len(x)):
        period=slice(i-window,i)
        _,d=capture(x[period],h[period])
        _,t=capture(x[period],policy[period])
        z=ratio(d,t)
        if np.isfinite(z):
            q[i]=float(z)
            why[i]="fit"
        else:
            why[i]="fallback"
    return pd.DataFrame(dict(q36_pct=100*q,source=why,ret36=x+q*(h-x)))


def evaluate(panel, candidate):
    """Pair a future roll policy with all 134 months of the same cost scenario."""
    cols=["base","expiry"]
    if len(panel)!=134 or len(candidate)!=134 or panel.base.duplicated().any():
        raise ValueError("Expected 134 complete months")
    df=panel.sort_values("base").merge(candidate[cols+["ret"]],on=cols,how="left",validate="1:1")
    if not np.array_equal(df.base.to_numpy()[1:],df.expiry.to_numpy()[:-1]):
        raise ValueError("Monthly endpoints do not line up")
    vals=df[["stock","full2","full5","full8","ret"]].to_numpy(float)
    if not np.isfinite(vals).all() or np.any(vals<=-1):
        raise ValueError("Invalid or missing returns")
    x,r2,h,r8,r=vals.T
    point=compare(x,h,r)
    point.update(ceiling(x,{2:r2,5:h,8:r8},float(point["policy_down"])))
    for m,v in [(2,r2),(8,r8)]:
        z=match(x,v,point["policy_down"])
        point.update({f"m{m}_{k}":value for k,value in z.items()})
        point[f"m{m}_G_pp"]=point["policy_up"]-z["up"]
    cb=trailing(x,h,r)
    q=float(point["q_pct"])/100
    cb["matched_ret"]=mix(x,h,q)
    cb["policy_ret"]=r
    cb["half_ret"]=mix(x,h,.5)
    cb["base"]=df.base
    cb["expiry"]=df.expiry
    for kind in ["fit","warmup","fallback"]:
        point[kind+"_count"]=int((cb.source==kind).sum())
    for label,begin in [("all",0),("post36",36)]:
        for name in ["policy_ret","ret36","half_ret"]:
            stats=risk(x[begin:],cb[name].to_numpy()[begin:])
            point.update({f"{label}_{name}_{k}":v for k,v in stats.items()})
    rows=[]
    for block in (6,3,12):
        ix=draws(len(x),block)
        sims=compare(x[ix],h[ix],r[ix])
        for key,sample in sims.items():
            rows.append(dict(metric=key,point=float(point[key]),block=block,**interval(sample)))
    return pd.DataFrame([{k:float(v) for k,v in point.items()}]),pd.DataFrame(rows),cb
