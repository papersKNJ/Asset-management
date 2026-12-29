"""Research ledger for KOSPI 200 monthly 5% OTM calls, in index points."""
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from math import isfinite
from statistics import mean


def select(today, spot, monthly):
    """Monthly calls listed at today's close, keyed by (expiry, strike)."""
    if not isfinite(spot) or spot <= 0:
        raise ValueError("invalid close")
    live = [(e,k) for e,k in monthly if e > today]
    expiry = min(e for e,_ in live)
    strikes = {k for e,k in live if e == expiry and isfinite(k) and k > spot}
    if len(strikes) < 2:
        raise ValueError("incomplete front month OTM chain")
    target = Decimal(str(spot))*Decimal("1.05")
    ranked = sorted(strikes, key=lambda k: (abs(Decimal(str(k))-target), -k))
    return expiry, tuple(sorted(ranked[:2]))


def vwap(turnover, volume, multiplier):
    if not all(isfinite(x) and x > 0 for x in (turnover, volume, multiplier)):
        raise ValueError("missing sale window or no trades")
    return turnover/(volume*multiplier)


def price(expiry, strikes, quotes):
    values = [quotes[expiry,k] for k in strikes]
    if not all(isfinite(x) and x >= 0 for x in values):
        raise ValueError("invalid quote")
    return mean(values)


@dataclass(frozen=True)
class Position:
    day: date
    spot: float
    expiry: date
    strikes: tuple
    eq: float
    n: float
    cash: float
    op: float
    reinvest: bool
    coverage: float

    @property
    def idx(self):
        return self.eq + self.cash - self.op

    @classmethod
    def open(cls, day, spot, monthly, sales, marks, *, capital, coverage, reinvest):
        """Explicit scenario settings, not verified KRX allocation rules."""
        if not isfinite(capital) or capital <= 0 or not 0 < coverage <= 1 or type(reinvest) is not bool:
            raise ValueError("invalid scenario")
        expiry, strikes = select(day, spot, monthly)
        n = capital/spot*coverage
        premium = n*mean(vwap(*sales[expiry,k]) for k in strikes)
        op = n*price(expiry, strikes, marks)
        return cls(day,spot,expiry,strikes,capital+premium if reinvest else capital,
                   n,0. if reinvest else premium,op,reinvest,coverage)

    def step(self, day, spot, marks, *, settlement=None, monthly=None, sales=None):
        if not self.day < day <= self.expiry or not isfinite(spot) or spot <= 0:
            raise ValueError("invalid date or spot")
        eq = self.eq*spot/self.spot
        if day < self.expiry:
            if any(x is not None for x in (settlement, monthly, sales)):
                raise ValueError("early roll")
            return replace(self,day=day,spot=spot,eq=eq,
                           op=self.n*price(self.expiry,self.strikes,marks))
        if settlement is None or not isfinite(settlement) or settlement < 0 or monthly is None or sales is None:
            raise ValueError("missing settlement or next contracts")
        payout = self.n*mean(max(settlement-k,0.) for k in self.strikes)
        return self.open(day,spot,monthly,sales,marks,capital=eq+self.cash-payout,
                         coverage=self.coverage,reinvest=self.reinvest)
