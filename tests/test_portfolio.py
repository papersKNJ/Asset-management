import numpy as np
import pandas as pd
import pytest

from examples.one_cycle import market, simulate
from strangle.portfolio import build_b0, pick_strike, strangle_pnl
from strangle.vkospi.selection import build_portfolio


def test_end_to_end_pnl_in_points():
    # Premium 2, expiry liability 5. Exit at .9. Re-entry collects 3.
    expected = {
        "hold": -3,
        "regime exit": 1.1,
        "theta exit": 1.1,
        "theta exit with one tick": 1.06,
        "VK monthly filter": 0,
        "VK exit": 1.1,
        "VK exit and re-entry": -0.9,
    }
    assert simulate().to_dict() == pytest.approx(expected)


@pytest.mark.parametrize(("side", "expected"), [("C", 102.5), ("P", 100.0)])
def test_equidistant_strikes_break_outward(side, expected):
    assert pick_strike([100, 102.5], 101.25, side)["strike"] == expected


@pytest.mark.parametrize(("spot", "pnl"), [(90, -3), (95, 2), (100, 2), (105, 2), (110, -3)])
def test_both_tails_are_short(spot, pnl):
    assert strangle_pnl(1, 1, spot, 105, 95) == pnl


def test_untraded_strike_excluded_or_moved():
    opt, px, cash, cyc = market()
    alt = opt.loc[opt.cp == "C"].assign(strike=107.5)
    opt.loc[(opt.date == cyc.at[0, "roll"]) & (opt.cp == "C"), ["open", "close"]] = np.nan
    opt = pd.concat([opt, alt], ignore_index=True)
    cfg = {"otm_pct": 0.05, "strike_step": 2.5}
    strict, _ = build_b0(opt, px, cash, cyc, cfg)
    nearest, _, picks, _ = build_portfolio(opt, px, cash, cyc, cfg, 0.05)
    assert strict.at[0, "status"] == "no_trade"
    assert nearest.at[0, "K_c"] == 107.5
    assert picks.at[0, "moved_C"] == "바깥쪽"


def test_close_fallback_and_daily_nav_identity():
    opt, px, cash, cyc = market()
    opt.loc[0, "open"] = np.nan
    cash[:] = 0.0001
    t, d = build_b0(opt, px, cash, cyc, {"otm_pct": 0.05, "strike_step": 2.5})
    assert t.at[0, "src_c"] == "close"
    assert t.at[0, "ret"] == pytest.approx(-3 / 95 + 1.0001**5 - 1)
    assert (1 + d.r_kp.dropna()).prod() - 1 == pytest.approx(t.at[0, "ret"], abs=1e-12)
