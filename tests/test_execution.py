import numpy as np
import pandas as pd
import pytest

from examples.one_cycle import market
from strangle.portfolio import leg_panel
from strangle.regime import execution
from strangle.regime.costs import cost_cycles, cost_of, leg_ticks
from strangle.regime.reference import exit_fill
from strangle.regime.theta import theta_exit, with_entry
from strangle.vkospi import preopen
from strangle.vkospi.selection import build_portfolio


@pytest.fixture
def sample():
    opt, px, cash, cycles = market()
    months, _, _, _ = build_portfolio(opt, px, cash, cycles, {"strike_step": 2.5}, 0.05)
    panel = leg_panel(opt, px, months, cycles)
    return months, panel, execution.prep_cycles(months, panel, px.index)


def test_signal_at_close_requires_next_open(sample):
    _, _, paths = sample
    flag = np.zeros(10)
    flag[6:] = 1
    trade = execution.cell_detail(paths, flag, 4, True, True).loc[0]
    assert (trade.i_check, trade.i_exit) == (1, 2)
    assert trade.pnl == pytest.approx(2 - 0.9)


def test_bad_on_entry_is_not_a_new_transition(sample):
    _, _, paths = sample
    z = np.ones(10)
    sell = execution.cell_detail(paths, z, 4, False, True)
    rest = execution.cell_detail(paths, z, 4, True, True)
    assert sell.at[0, "ret"] == pytest.approx(-3 / 95)
    assert rest.at[0, "ret"] == 0
    assert not sell.at[0, "exit"] and not rest.at[0, "exit"]


def test_theta_skips_untraded_signal_day(sample):
    _, _, paths = sample
    paths[0]["vol0"][1] = True
    trade = theta_exit(paths, pd.Series([0.1])).loc[0]
    assert (trade.skipped, trade.i_check, trade.i_exit) == (1, 2, 3)


def test_costs_change_cashflow_only(sample):
    months, panel, paths = sample
    spread = leg_ticks(
        months,
        panel,
        paths,
        [{"start": "2000-01-01", "threshold": 10, "below": 0.01, "above": 0.05}],
    )
    target = pd.Series([0.1])
    gross = theta_exit(paths, target)
    net = theta_exit(cost_cycles(paths, spread, 3), target)
    assert gross.i_exit.equals(net.i_exit)
    expected = gross.ret - 3 * cost_of(gross, paths, spread).sum(axis=1)
    np.testing.assert_allclose(net.ret, expected, rtol=0, atol=1e-15)
    skipped = with_entry(net, [1], [0.005])
    assert skipped.at[0, "ret"] == 0.005
    assert cost_of(skipped, paths, spread).sum().sum() == 0


def test_execution_fallback_is_per_leg(sample):
    _, panel, _ = sample
    d = panel[0].copy()
    d.loc[d.index[2], ["Co", "Po", "Pc"]] = np.nan
    assert exit_fill(d, 2) == pytest.approx((0.9, 2))


@pytest.mark.parametrize("reenter", [True, False])
def test_pending_exit_persists_after_signal_clears(sample, reenter):
    months, panel, _ = sample
    path = preopen.prep_cycles(months, panel)[0]
    path["can"][1] = False
    out = preopen.sim_cycle(path, np.array([0, 1, 0, 0, 0], bool), reenter)
    pnl, exits, returns, _, _, delayed, first = out
    assert (exits, returns, delayed, first) == (1, int(reenter), 1, 2)
    assert pnl == pytest.approx(-0.9 if reenter else 1.1)


def test_no_reentry_at_expiry(sample):
    months, panel, _ = sample
    path = preopen.prep_cycles(months, panel)[0]
    pnl, _, returns, *_ = preopen.sim_cycle(path, np.array([1, 1, 1, 1, 0], bool), True)
    assert returns == 0 and pnl == 0


def test_signal_matrix_requires_previous_close(sample):
    _, _, paths = sample
    with pytest.raises(ValueError, match="previous close"):
        execution.cell_matrix(paths, np.zeros(5), 5, True, False)
