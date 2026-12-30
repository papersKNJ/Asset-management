"""Alternative R012 implementation: K200 log returns, numerical roots and L2 score equations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares,brentq
from scipy.special import logit,expit,ndtr
from .r001 import sha


def recompute_prior(t,errors,moves):
    # Independent R010 cash and two moments for the upper tail. No lower boundary is needed.
    st=t.S
    k=np.asarray([t.k1,t.k2,t.k3,t.k4])
    qty=np.array([t.f,t.f,-1.,-1.])*5000/t.B
    raw=(t.P8-t.f*t.P5-(1+t.f)*st/1e4)*np.exp(t.r*t["T"])*1e4/t.B
    cost=raw+t.unit*sum(errors)/(len(errors)+8)
    def y(x):
        return cost+np.maximum(np.atleast_1d(x)[:,None]-k,0.)@qty
    upper=brentq(lambda x: y(x)[0],k[2] if t.f<=.5 else k[3],100*st)
    def tail(x):
        z=np.log(st/x)/t.v-t.v/2
        return ndtr(z),st*ndtr(z+t.v)
    def payoff(x):
        p=tail(x)[0] if x else 1.
        G,H=tail(np.maximum(k,x))
        return p*cost+qty@(H-G*k)
    prior=st*(1+t.v*np.asarray(moves))
    total=8*payoff(0.)+sum(y(prior))
    risk=8*payoff(upper)+sum(y(prior[prior>upper]))
    count=8*tail(upper)[0]+(prior>upper).sum()
    return raw,upper,count/(len(moves)+8),-risk/count,(total-risk)/(8+len(moves)-count)


def fit_independent(X,event,loss,probs,expected):
    def design(idx):
        a=X[idx]
        b=(np.vstack([a,X[-1]])-a.mean(axis=0))/a.std(axis=0)
        return np.c_[np.ones(len(b)),np.maximum(-3.,np.minimum(3.,b))]
    def solve(a,fn):
        n=len(a)-1
        def score(b):
            return a[:-1].T@fn(a[:-1]@b)+np.array([4,n,n,n])*b
        opt=least_squares(score,np.zeros(4),gtol=1e-13,ftol=1e-13,xtol=1e-13)
        assert np.linalg.norm(score(opt.x))<1e-8
        return a[-1]@opt.x
    v=design(np.arange(len(event)))
    p=expit(logit(probs[-1])+solve(v,lambda x: expit(logit(probs[:-1])+x)-event))
    ix=np.flatnonzero(np.isfinite(loss))
    a=design(ix)
    target=loss[ix]/expected[ix]
    linear=solve(a,lambda x:x+1-target)
    logmean=solve(a,lambda x:np.exp(x)-target)
    return p,expected[-1]*(1+linear),expected[-1]*np.exp(logmean)


def main(root,out):
    sources=[]
    h,path=next(line.split(maxsplit=1) for line in Path("runs/R011/verification_inputs.sha256").read_text().splitlines()
                if "k200_ohlc" in line)
    assert sha(root/path[2:])==h
    sources.append(h+"  "+path)
    for n,k in [(10,"signals"),(7,"cycles")]:
        f=Path("runs")/f"R{n:03d}"/(k+".csv")
        checks={path:h for h,path in (s.split(maxsplit=1) for s in (f.parent/"manifest.sha256").read_text().splitlines())}
        assert sha(f)==checks[f.as_posix()]
        sources.append(sha(f)+"  "+f.as_posix())
    (out/"verification_inputs.sha256").write_text("\n".join(sources)+"\n",encoding="utf8")
    S=pd.read_parquet(root/"data/interim/k200_ohlc.parquet").close
    q=pd.read_csv("runs/R010/signals.csv").set_index("base")
    past=pd.read_csv("runs/R007/cycles.csv").set_index(["stage","base"])
    err={k:[] for k in ["x","R010","p","raw","positive","ev","gain"]}
    for mode in ("cycles","refit"):
        ref=pd.read_csv(out/(mode+".csv")).set_index(["stage","base","horizon"])
        for st in ("E","L"):
            X,P,L,H,D=[],[],[],[],[]
            moves,errors=[],[]
            count=0
            for base,t in q.iterrows():
                v=ref.loc[(st,base,10)]
                if not t.ready or (mode=="refit" and t.expiry=="2022-08-11"):
                    assert not v.forecast and not v.call_positive
                    continue
                r=past.loc[(st,base)]
                s=S.loc[:t.signal].tail(21).to_numpy()
                ret=np.log(s[1:]/s[:-1])
                a=((t.k4_iv+t.k3_iv)-(t.k1_iv+t.k2_iv))/(200*np.log((t.k4+t.k3)/(t.k2+t.k1)))
                z=[a,100*np.log(s[-1]/s[-6])]
                z.extend(ret[-n:].std(ddof=1)*np.sqrt(252)*100 for n in [5,10,15,20])
                X.append(z)
                raw,upper,p0,l0,other=recompute_prior(t,errors,moves)
                err["R010"].extend(np.abs([upper-v.upper,p0-v.p0,l0-v.l0,other-v.other]))
                P.append(p0)
                L.append(l0)
                assert v.forecast==(len(moves)>=8)
                if v.forecast:
                    for col,n in enumerate([5,10,15,20],2):
                        u=ref.loc[(st,base,n)]
                        err["x"].extend(np.abs([z[0]-u["skew"],z[1]-u.mom,z[col]-u.rv_input]))
                        p,lin,pos=fit_independent(np.asarray(X)[:,[0,1,col]],np.asarray(H,float),
                                                   np.asarray(D),np.asarray(P),np.asarray(L))
                        err["p"].append(abs(p-u.p))
                        err["raw"].append(abs(lin-u.raw))
                        err["positive"].append(abs(pos-u.L_positive))
                        for k,loss in [("linear",max(lin,0)),("positive",pos)]:
                            ev=other-p*(other+loss)
                            err["ev"].append(abs(ev-u["ev_"+k]))
                            assert (ev>0)==u["call_"+k]
                            err["gain"].append(abs(1e4*(r.roll-r.buy)*(ev>0)-u["gain_"+k]))
                        count+=1
                # Actual outcomes become available after the order and the final settlement.
                term=S.at[t.expiry]
                H.append(term>upper)
                D.append(max(0.,(r.buy-r.roll)*1e4) if H[-1] and r.paired else np.nan)
                moves.append((term/s[-1]-1)/t.v)
                if r.paired:
                    errors.append((r.cash_bp-raw)/t.unit)
            print(mode,st,len(q),len(X),count)
            assert (len(q),len(X),count)==((134,24,64) if mode=="cycles" else (134,23,60))
    for k,e in err.items():
        print(k,len(e),"max abs difference",max(e))
        assert np.isfinite(e).all() and max(e)<(1e-8 if k in ("x","p") else 1e-6)
    print("PASS")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    main(args.root,args.out)
