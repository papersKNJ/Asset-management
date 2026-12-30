"""R017 separate audit from spot and settlement history with quadrature and score roots."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import expit,logit,ndtr
from scipy.optimize import least_squares,brentq
from scipy.integrate import quad
from .verify_r012 import recompute_prior
from .verify_r016 import estimate as upper_model
from .r001 import sha


def prior(u,errors,moves):
    raw,U,p0,H,A=recompute_prior(u,errors,moves)
    cash=raw+u.unit*sum(errors)/(8+len(errors))
    def gap(s):
        return cash+5000/u.B*(u.f*(max(s-u.k1,0.)+max(s-u.k2,0.))
                                -max(s-u.k3,0.)-max(s-u.k4,0.))
    D=brentq(gap,0.,u.k3)
    z=lambda b:np.log(b/u.S)/u.v+u.v/2
    cutoff=z(D)
    def fn(x):
        level=u.S*np.exp(x*u.v-.5*u.v**2)
        return gap(level)*np.exp(-.5*x*x)/np.sqrt(2*np.pi)
    bp=quad(fn,-11.,cutoff,epsabs=1e-11,points=[z(k) for k in [u.k1,u.k2] if k<D])[0]
    old=[gap(u.S*(1+m*u.v)) for m in moves if u.S*(1+m*u.v)<D]
    mass=8*ndtr(cutoff)+len(old)
    prob=mass/(8+len(moves))
    Q=prob/(1-p0)
    L=-(8*bp+sum(old))/mass
    G=(A+Q*L)/(1-Q)
    return raw,D,U,p0,H,Q,L,G


def update(past,now,base,is_loss):
    n=len(past)
    if not n:
        return base
    f=np.array(past)
    mu=f[:,:2].mean(0)
    sd=f[:,:2].std(0)
    z=(np.vstack((f[:,:2],now))-mu)/np.where(sd>1e-10,sd,np.inf)
    X=np.c_[np.ones(n+1),np.clip(z,-3,3)]
    def score(b):
        v=X[:-1]@b
        y=np.exp(v) if is_loss else expit(v+logit(f[:,2]))
        return X[:-1].T@(y-f[:,3])+np.array([4.,n,n])*b
    sol=least_squares(score,np.zeros(3),gtol=1e-13,xtol=1e-13,ftol=1e-13)
    assert np.linalg.norm(score(sol.x))<1e-8
    eta=X[-1]@sol.x
    return base*np.exp(eta) if is_loss else expit(logit(base)+eta)


def main(root,out):
    inputs=Path("runs/R016/verification_inputs.sha256").read_text()
    for line in inputs.splitlines():
        expected,key=line.split(maxsplit=1)
        assert sha(root/key[2:] if key.startswith("V/") else Path(key))==expected
    (out/"verification_inputs.sha256").write_text(inputs,encoding="utf8",newline="\n")
    spot=pd.read_parquet(root/"data/interim/k200_ohlc.parquet").close
    t=pd.read_csv("runs/R010/signals.csv").set_index("base")
    r=pd.read_csv("runs/R007/cycles.csv").set_index(["stage","base"])
    a=pd.read_csv(out/"predictions.csv")
    look={(u.scenario,u.stage,u.expiry,u.model):u for u in a.itertuples()}
    summary=pd.read_csv(out/"performance.csv").set_index(["scenario","stage","model"])
    err={k:[] for k in ("baseline","prob","severity","ev","pnl","brier","mae","policy")}
    sep,dec="2024-09-12","2024-12-12"
    for sc,omit in dict(base=[],sep=[sep],dec=[dec],both=[sep,dec]).items():
        for st in ("E","L"):
            hist,events,priors,errors,moves,above=[],[],[],[],[],[]
            loc,scale,book=[],[],{}
            for base,u in t.iterrows():
                if not u.ready or u.expiry in omit:
                    continue
                z=r.loc[(st,base)]
                assert u.signal==z.signal and z.signal<z.order_date<u.expiry
                k=spot.index.get_loc(u.signal)
                assert spot.index[k+(1 if st=="E" else 3)].strftime("%Y-%m-%d")==z.order_date
                prices=spot.loc[:u.signal].iloc[-61:].to_numpy()
                ret=100*np.log(prices[1:]/prices[:-1])
                x=[100*np.log(prices[-1]/prices[-21]),np.log(ret.std(ddof=1)*np.sqrt(252))]
                v=ret[-15:].std(ddof=1)*np.sqrt(252)
                raw,D,U,p0,H,Q,L,G=prior(u,errors,moves)
                priors.append(p0)
                cold=len(above)<2
                hist.append(x+[int(cold),int(not cold and v<min(above))])
                pending=[]
                if len(events)>=8:
                    h=upper_model(hist,np.array(events,float),np.array(priors))["plus"]
                    q=update(loc,x,Q,False)
                    l=update(scale,x,L,True)
                    for name,(ph,ql,ls) in dict(r010=(p0,Q,L),upper=(h,Q,L),prob=(h,q,L),loss=(h,Q,l),
                                                  joint=(h,q,l),orig_upper=(p0,q,l)).items():
                        row=look[sc,st,u.expiry,name]
                        assert row.n_cond==len(loc) and row.n_loss==len(scale)
                        err["baseline"].extend(abs(np.array([D-row.lower,U-row.upper,L-row.lo0,G-row.G,H-row.l0])))
                        pl=(1-ph)*ql
                        err["prob"].extend(abs(np.array([ph-row.p_high,pl-row.p_low,ql-row.q])))
                        err["severity"].append(abs(row.L-ls))
                        ev=(1-ph)*(G-ql*(G+ls))-ph*H
                        err["ev"].append(abs(row.ev-ev))
                        action=ev>0
                        assert row.call==action and row.filled==(action and z.paired)
                        pending.append((row,action,pl,ls))
                term=spot.at[u.expiry]
                low,high=term<D,term>U
                Y=z.cash_bp+z.settle_bp
                assert abs(Y-1e4*(z.roll-z.buy))<1e-8
                for row,action,pl,ls in pending:
                    assert row.under==low and row.high==high
                    b,m,y=book.setdefault(row.model,([],[],[]))
                    b.append((pl-float(low))**2)
                    if low and z.paired:
                        m.append(abs(ls-max(-Y,0)))
                    y.append(Y if action else 0.)
                    err["pnl"].append(abs(y[-1]-row.gain_bp))
                events.append(high)
                moves.append((term/prices[-1]-1)/u.v)
                if not high:
                    loc.append(x+[Q,float(low)])
                if z.paired:
                    errors.append((z.cash_bp-raw)/u.unit)
                    if low:
                        scale.append(x+[1.,max(-Y,0)/L])
                    if high:
                        above.append(v)
            for name,(b,m,y) in book.items():
                s=summary.loc[(sc,st,name)]
                assert s.n==len(y)==16-len(omit) and s.n_loss==len(m) and s.calendar==134
                err["brier"].append(abs(np.mean(b)-s.brier))
                err["mae"].append(abs(np.mean(m)-s.mae))
                err["policy"].append(abs(sum(y)/134-s.vs_buy_bp))
            print(sc,st,len(events),"eligible",len(book),"policies")
    assert len(err["ev"])==720
    for key,values in err.items():
        print(key,len(values),"max abs difference",max(values))
        tol=1e-5 if key in ("severity","ev","mae") else 1e-8
        assert np.isfinite(values).all() and max(values)<tol
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    main(args.root,args.out)
