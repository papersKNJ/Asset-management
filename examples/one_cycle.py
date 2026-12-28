"""A five-day synthetic option cycle. No files or precomputed research data required."""

import numpy as np
import pandas as pd

from strangle.portfolio import leg_panel
from strangle.regime import execution
from strangle.regime.costs import cost_cycles, leg_ticks
from strangle.regime.theta import theta_exit
from strangle.vkospi import preopen
from strangle.vkospi.selection import build_portfolio
from strangle.vkospi.signals import diff_rest, fire_days


def market():
    cal = pd.bdate_range("2024-01-02", periods=10)
    close = np.array([100, 100, 100, 100, 100, 100, 101, 102, 105, 110], float)
    px = pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close}, index=cal
    )
    cycles = pd.DataFrame(
        [
            {
                "code": "DEMO",
                "roll": cal[5],
                "expiry": cal[9],
                "i_roll": 5,
                "i_exp": 9,
                "h": 5,
                "complete": True,
            }
        ]
    )
    quotes = []
    for side, strike, opens in [
        ("C", 105, [1, 0.8, 0.6, 2.8, 5]),
        ("P", 95, [1, 0.7, 0.3, 0.2, 0]),
    ]:
        for date, price in zip(cal[5:], opens, strict=True):
            quotes.append(
                {
                    "date": date,
                    "cp": side,
                    "strike": strike,
                    "expiry_code": "DEMO",
                    "open": price,
                    "close": price,
                    "next_base": price,
                    "volume": 20,
                    "iv": 25,
                }
            )
    return pd.DataFrame(quotes), px, pd.Series(0.0, index=cal), cycles


def simulate():
    quotes, px, cash, cycles = market()
    months, _, _, _ = build_portfolio(quotes, px, cash, cycles, {"strike_step": 2.5}, 0.05)
    panel = leg_panel(quotes, px, months, cycles)
    paths = execution.prep_cycles(months, panel, px.index)
    # A 0 -> 1 transition at the second close permits trading at the third open.
    flag = np.zeros(len(px))
    flag[6:] = 1
    unwind = execution.cell_detail(paths, flag, execution.span(paths)[0], True, True)
    # Fixed illustrative target in index points per calendar day.
    target = pd.Series([0.10], index=months.index)
    theta = theta_exit(paths, target)
    ticks = leg_ticks(
        months,
        panel,
        paths,
        [{"start": "2000-01-01", "threshold": 10, "below": 0.01, "above": 0.05}],
    )
    net = theta_exit(cost_cycles(paths, ticks, 1), target)
    # Predictions are indexed by origin. A spike at index 6 acts at index 7.
    changes = pd.Series([0, 0.01, 0.02, 0.01, 0, -0.01, 0.10, -0.01, -0.02, 0], index=px.index)
    fire = fire_days(changes, q=0.95, min_obs=3)["fire"].to_numpy(bool)
    pre = preopen.prep_cycles(months, panel)
    exit_only = preopen.apply_preopen(pre, fire, reenter=False)
    reenter = preopen.apply_preopen(pre, fire, reenter=True)
    rest = diff_rest(pd.Series(0.01, index=px.index), months).at[0, "rest"]
    return pd.Series(
        {
            "hold": months.at[0, "pnl"],
            "regime exit": unwind.at[0, "pnl"],
            "theta exit": theta.at[0, "pnl"],
            "theta exit with one tick": net.at[0, "pnl"],
            "VK monthly filter": 0 if rest else months.at[0, "pnl"],
            "VK exit": exit_only.at[0, "pnl"],
            "VK exit and re-entry": reenter.at[0, "pnl"],
        },
        name="PnL (index points)",
    )


if __name__ == "__main__":
    print(simulate().round(4).to_string())
