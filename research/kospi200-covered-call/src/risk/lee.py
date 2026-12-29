"""One underlying, two equally weighted short calls. Losses in index points."""
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import skew, kurtosis

Z = ndtri(.99)


def window(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (250,) or not np.isfinite(x).all():
        raise ValueError("expected 250 finite observations, oldest first")
    return x


def volatilities(returns):
    sq = window(returns)**2
    return dict(EW=np.sqrt(sq.mean()),
                EWMA=np.sqrt(np.average(sq, weights=.94**np.arange(249,-1,-1))))


def call(s, k, t, iv, r, q):
    if t <= 0:
        return np.maximum(s-k, 0.), None, None
    v = iv*np.sqrt(t)
    d = (np.log(s/k)+(r-q)*t)/v + v/2
    delta = np.exp(-q*t)*ndtr(d)
    gamma = np.exp(-q*t-d*d/2)/(s*v*np.sqrt(2*np.pi))
    return s*delta-k*np.exp(-r*t)*ndtr(d-v), delta, gamma


def forecast(book, spot, strikes, ivs, days, gap, r, q, returns,
             loss_rates=None, paths=100_000, seed=42):
    """gap is the known calendar gap to the next session. Rates in decimals."""
    if len(strikes) != 2 or len(ivs) != 2 or not 0 < gap <= days:
        raise ValueError("check call pair and expiry calendar")
    if not all(np.isfinite(x) and x > 0 for x in (spot, *strikes, *ivs)):
        raise ValueError("invalid spot, strike or IV")
    if not np.isfinite([r,q,book.eq,book.n]).all() or book.n < 0:
        raise ValueError("invalid book or rates")
    legs = list(zip(strikes, ivs))
    prices, deltas, gammas = zip(*(call(spot,k,days/365,v,r,q) for k,v in legs))
    shares = book.eq/spot
    delta = shares - book.n*np.mean(deltas)
    gamma = -book.n*np.mean(gammas)
    shocks = np.random.default_rng(seed).standard_normal(paths)
    out = {}
    for method, sigma in volatilities(returns).items():
        h = spot*sigma
        ds = h*shocks
        if np.min(spot+ds) <= 0:
            raise ValueError("nonpositive simulated stock under arithmetic shock")
        dn = abs(delta)*Z*h
        partial = -delta*ds - .5*gamma*ds**2
        full = -shares*ds
        for (k,v), price in zip(legs,prices):
            future = call(spot+ds,k,(days-gap)/365,v,r,q)[0]
            full += book.n/2*(future-price)
        sd = np.hypot(delta*h, gamma*h*h/np.sqrt(2))
        row = dict(sigma=sigma, delta=delta, gamma=gamma, delta_normal=dn,
                   delta_gamma=dn-.5*gamma*(Z*h)**2, partial_symmetric=Z*sd,
                   partial_mc=np.quantile(partial,.99), full_mc=np.quantile(full,.99))
        if loss_rates is not None:
            x = window(loss_rates)
            if not np.ptp(x):
                raise ValueError("undefined standardized moments")
            a, b = skew(x), kurtosis(x)
            cv = Z+(Z**2-1)*a/6+(Z**3-3*Z)*b/24-(2*Z**3-5*Z)*a*a/36
            row["cornish_fisher"] = cv*sd
        out[method] = row
    return out


def evaluate(indices, forecasts):
    """T+1 chronological closes and T forecasts made at the first T closes."""
    idx, var = map(lambda a: np.asarray(a, float), (indices, forecasts))
    if var.ndim != 1 or not len(var) or idx.shape != (len(var)+1,):
        raise ValueError("unaligned forecasts")
    if not np.isfinite(idx).all() or not np.isfinite(var).all():
        raise ValueError("missing observations")
    loss = -np.diff(idx)
    hit = loss > var
    return dict(n=len(var), breaches=int(hit.sum()), PF=hit.mean(),
                AM=np.mean(loss[hit]/var[hit]) if hit.any() and var[hit].all() else None,
                PV=np.std(100*np.diff(var)/var[:-1]) if len(var)>1 and var[:-1].all() else None)


def diagnostics(panel, indices):
    """Common dates, four nonlinear models only, one volatility estimator."""
    from scipy.special import xlogy
    from scipy.stats import chi2

    names = ("delta_gamma", "cornish_fisher", "partial_mc", "full_mc")
    values = np.column_stack([panel[name] for name in names])
    center = values.mean(axis=1)
    results = {}
    for name, var in zip(names, values.T):
        result = evaluate(indices, var)
        n, x, p = result["n"], result["breaches"], result["PF"]
        lr = 2*(xlogy(x, p/.01)+xlogy(n-x, (1-p)/.99))
        result.update(LR=lr, p_value=chi2.sf(lr,1),
                      RMSRB=100*np.sqrt(np.mean((var/center-1)**2)) if center.all() else None)
        results[name] = result
    return results
