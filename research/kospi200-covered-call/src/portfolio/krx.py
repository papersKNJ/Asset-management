"""KRX single-stock fixed 30% index, end-of-day accounting."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite
from statistics import mean


def six(x):
    return float(Decimal(str(x)).quantize(Decimal(".000001"), rounding=ROUND_HALF_UP))


def select(close, monthly, today):
    """monthly is an iterable of (expiry, strike) listed at the stock close."""
    live = [(e, k) for e, k in monthly if e > today]
    expiry = min(e for e, _ in live)
    strikes = {k for e, k in live if e == expiry}
    if len(strikes) < 2:
        raise ValueError("incomplete monthly chain")
    return expiry, tuple(sorted(strikes, key=lambda k: (k < close, abs(k-close)))[:2])


@dataclass(frozen=True)
class Quote:
    last: float | None
    reference: float | None = None
    turnover: float | None = None
    volume: float | None = None
    multiplier: float | None = None

    def mark(self):
        price = self.reference if self.last is None else self.last
        if price is None or not isfinite(price) or price < 0:
            raise ValueError("missing/invalid option price")
        return price

    def sale(self):
        if self.volume == 0 and self.turnover in (None, 0):
            return self.mark()
        if any(x is None or not isfinite(x) or x <= 0
               for x in (self.volume, self.multiplier, self.turnover)):
            raise ValueError("invalid sale window")
        return self.turnover / (self.volume * self.multiplier)


def pair(values):
    if len(values) != 2 or not all(isfinite(v) and v >= 0 for v in values):
        raise ValueError("two nonnegative prices required")
    return mean(values)


@dataclass(frozen=True)
class Book:
    eq: float
    n: float
    op: float

    @property
    def idx(self):
        return max(0., self.eq - self.op)

    @classmethod
    def initial(cls, close, quotes):
        n = six(300 / close)
        op = n * pair([q.mark() for q in quotes])
        return cls(1000 + op, n, op)

    def step(self, index_ratio, prev_close, base, close, quotes=(),
             event="hold", settlements=()):
        if not all(isfinite(x) and x > 0 for x in (index_ratio, prev_close, base, close)):
            raise ValueError("invalid underlying")
        eq = self.eq * index_ratio
        adjusted = self.n * prev_close / base
        if event in ("roll", "exit"):
            eq -= adjusted * pair(settlements)
            if event == "exit":
                return Book(eq, 0., 0.)
        elif settlements:
            raise ValueError("unexpected settlement")
        if event == "halt":
            return Book(eq, six(adjusted), self.op)
        if event == "excluded" and self.n == 0:
            return Book(eq, 0., 0.)
        if event == "roll" or (event == "list" and self.n == 0):
            n = six(.3 * self.idx / close)
            eq += n * six(pair([q.sale() for q in quotes]))
        elif event == "hold" and self.n:
            n = six(adjusted)
        else:
            raise ValueError("invalid event or position")
        return Book(eq, n, n * pair([q.mark() for q in quotes]))
