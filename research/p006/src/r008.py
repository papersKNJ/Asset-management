"""P006/R008. Incremental gamma forecasts with train-only nuisance projections."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit,ndtr,ndtri
from .r001 import sha
from .r002 import save
from .r007 import ridge,standard

TOP=("2022-08-11","2025-10-02")
MODELS=("B","G","R","P","N")
PAIRS=(("B","G"),("B","R"),("B","P"),("P","N"),("P","G"))
GATES=("raw","proxy","linear","nonlinear")
COLS="stage base entry expiry status scheduled signal order_date stock H days keep ready asof iv dte delta gamma move_iv can_score fill_r fill_b paired roll buy y r_cost b_cost cash_bp settle_bp".split()


def inputs(out):
    root=Path("runs/R007")
    known={k:h for h,k in (s.split(maxsplit=1) for s in (root/"manifest.sha256").read_text().splitlines())}
    names=[root/"cycles.csv",root/"scenario_cycles.csv",root/"gamma_sensitivity.csv",Path("src/r007.py")]
    for f in names:
        assert known[f.as_posix()]==sha(f)
    (out/"inputs.sha256").write_text("".join(sha(f)+"  "+f.as_posix()+"\n" for f in names),encoding="utf8")
    a=pd.read_csv(names[0],usecols=COLS).sort_values(["stage","base"])[COLS]
    np.testing.assert_allclose(a.move_iv,a.iv*np.sqrt(a.dte/365),atol=1e-12,rtol=0,equal_nan=True)
    np.testing.assert_allclose(a.y,1e4*(a.roll-a.buy),atol=1e-8,rtol=0)
    np.testing.assert_allclose(a.y,a.cash_bp+a.settle_bp,atol=1e-8,rtol=0)
    assert a.can_score.equals(a.ready)
    assert a.loc[a.ready,"delta"].between(0,100,inclusive="neither").all()
    assert a.loc[a.ready,"move_iv"].gt(0).all()
    assert (a.loc[a.ready,"signal"]==a.loc[a.ready,"asof"]).all()
    assert (a.loc[a.ready,"asof"]<a.loc[a.ready,"order_date"]).all()
    # One stock, one call, z=1. Deterministic basis from the two controls only.
    k=ndtri(1-a.delta.to_numpy()/100)
    a["proxy"]=-np.exp(-.5*k*k)/np.sqrt(2*np.pi)/(a.move_iv/100)
    a["top"]=a.expiry.isin(TOP)
    a["fee_bp"]=1
    assert a.groupby("stage").size().tolist()==[134,134]
    return a.reset_index(drop=True)


def project(x,g,t,gt):
    """OLS projection on past controls; same projection, without re-fitting, for new signal."""
    a=np.column_stack([np.ones(len(g)),x])
    w,_,rank,_=np.linalg.lstsq(a,g,rcond=None)
    err=g-a@w
    pred=np.r_[1.,t]@w
    sd=err.std()
    return err,gt-pred,dict(pred=pred,sd=sd,r2=1-err@err/np.sum((g-g.mean())**2),
                            z=(gt-pred)/sd if sd>1e-12 else 0.,rank=rank)


def prob_fit(x,y,t,lam):
    s,b,_,_=standard(x,t)
    n,k=x.shape
    design=np.zeros((n+2,k+1))
    design[:,0]=1
    design[:n,1:]=s
    v=np.r_[y>0,0.,1.]
    a=np.zeros(k+1)
    pen=np.diag(np.r_[0.,np.full(k,n*lam/4.)])
    for _ in range(70):
        p=expit(design@a)
        grad=design.T@(p-v)+pen@a
        if abs(grad).max()<1e-9:
            return expit(a[0]+b@a[1:]),a
        step=np.linalg.solve(design.T@((p*(1-p))[:,None]*design)+pen,grad)
        a-=step
    raise ArithmeticError("Logit fit failed")


def predict(x,y,t,lam=1.):
    """Columns are v, D, G and P. No access to order quotes or to the current label."""
    n=len(y)
    ans=dict(n_train=n,p_hist=(1+(y>0).sum())/(2+n),y_hist=y.mean())
    a=x[:,:2]
    b=t[:2]
    g=x[:,2]
    u=np.c_[a,x[:,3]]
    v=np.r_[b,t[3]]
    l,lt,lin=project(a,g,b,t[2])
    r,rt,non=project(u,g,v,t[2])
    for key,proj in [("linear",lin),("nonlinear",non)]:
        ans.update({key+"_"+k:value for k,value in proj.items()})
    for key,v0,vt in [("raw",g,t[2]),("proxy",x[:,3],t[3]),("linear",l,lt),("nonlinear",r,rt)]:
        ans[key+"_median"]=np.median(v0)
        ans[key+"_value"]=vt
        ans[key+"_gate"]=bool(vt<=np.median(v0))
    for key,col,obs in zip(["v","D","G"],x.T,t):
        ans[key+"_out"]=bool(obs<col.min() or obs>col.max())
    for m,s,b0 in [("B",a,b),("G",x[:,:3],t[:3]),("R",np.c_[a,l],np.r_[b,lt]),
                   ("P",u,v),("N",np.c_[u,r],np.r_[v,rt])]:
        p,coef=prob_fit(s,y,b0,lam)
        val,slopes,_,_=ridge(s,y,b0,lam)
        ans["p_"+m]=p
        ans["y_"+m]=val
        ans["logit_last_"+m]=coef[-1]
        ans["ridge_last_"+m]=slopes[-1]
    return ans


def walk(frame,warm=8,lam=1.,omit=(),refit=True):
    """Retain every row. Omitted diagnostic dates revert to buy for both policies."""
    g=frame.copy().reset_index(drop=True)
    n=len(g)
    excluded=g.expiry.isin(omit).to_numpy()
    last=g.expiry.to_numpy()
    y=g.y.to_numpy()
    paired=(g.paired&g.ready&g.y.ne(0)).to_numpy()
    history=paired & ~excluded if refit else paired
    X=g[["move_iv","delta","gamma","proxy"]].to_numpy()
    records=[]
    for i in np.flatnonzero(g.ready):
        clock=g.at[i,"asof"]
        ix=np.flatnonzero(history[:i] & (last[:i]<clock))
        rec=dict(pos=i,n_train=len(ix),last_expiry=last[ix[-1]] if len(ix) else None)
        if len(ix)>=warm:
            rec.update(predict(X[ix],y[ix],X[i],lam))
        records.append(rec)
    out=g.join(pd.DataFrame(records).set_index("pos"))
    out["omitted"]=excluded
    out["forecast"]=out.n_train.ge(warm)&~excluded
    out["test"]=out.forecast & paired
    out["phase"]=np.select([~out.scheduled,~out.ready,out.omitted,~out.forecast,~out.paired],
         ["no_order","no_size","omit","training","unfilled"],default="scored")
    for name in MODELS:
        for k,cut in [("p",.5),("y",0)]:
            fld=k+"_"+name
            if fld not in out:
                out[fld]=np.nan
            out["roll_"+fld]=out.forecast & out[fld].gt(cut)
    for name in GATES:
        key=name+"_gate"
        out[key]=out.forecast & out[key].eq(True) if key in out else False
    for name in ["G","R","P","N"]:
        base="P" if name=="N" else "B"
        out["brier_gain_"+name]=((out["p_"+base]-out.y.gt(0))**2-(out["p_"+name]-out.y.gt(0))**2).where(out.test)
        for kind in ["p","y"]:
            stat=out["roll_"+kind+"_"+name].astype(int)-out["roll_"+kind+"_"+base].astype(int)
            out["gain_"+kind+"_"+name+"_bp"]=stat*out.y
    return out


def main(out,small=False):
    data=inputs(out)
    if small:
        g=data[data.stage=="E"].reset_index(drop=True)
        part=walk(g[g.expiry<=TOP[0]])
        e=part.iloc[-1]
        assert e.test and e.n_train==8 and e.last_expiry=="2022-06-09"
        assert abs(e.move_iv-17.4*np.sqrt(14/365))<1e-10
        assert abs(e.y-70.0197)<1e-4
        assert abs(ndtr(ndtri(1-e.delta/100))-(1-e.delta/100))<1e-12
        print(e[["expiry","asof","move_iv","delta","gamma","proxy","n_train","p_B","p_G","y"]])
        return
    c=pd.concat([walk(g) for _,g in data.groupby("stage")],ignore_index=True)
    save(c,out,"cycles")
    save(c[c.scheduled],out,"decisions")
    print(c.groupby(["stage","phase"]).size())
    print(c[c.test].groupby("stage")[["brier_gain_"+m for m in MODELS[1:]]].mean())


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out",type=Path)
    ap.add_argument("--small",action="store_true")
    args=ap.parse_args()
    main(args.out,args.small)
