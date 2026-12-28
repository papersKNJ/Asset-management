import numpy as np
import pytest

from strangle.inference import boot_diff, boot_index, upper_tail_p
from strangle.metrics import mdd_path, metric_matrix
from strangle.pricing import bs_price, implied_vol, leg_theta
from strangle.regime.regression import factorial_reg


def test_peak_includes_starting_wealth():
    assert mdd_path([-0.2, 0.05, -0.05]) == pytest.approx(-0.202)
    assert metric_matrix([-0.2, 0.05, -0.05], [0] * 3)["mdd"][0] == pytest.approx(-0.202)


def test_sortino_uses_cash_and_all_periods_for_downside():
    excess = np.array([0.02, 0, -0.03, 0.05])
    result = metric_matrix(excess + 0.001, np.full(4, 0.001))
    assert result["sortino"][0] == pytest.approx(0.01 / 0.015 * np.sqrt(12))
    assert np.isposinf(metric_matrix([0.02, 0.01], [0.01, 0.01])["sortino"][0])


def test_paired_bootstrap_has_zero_width_for_identical_series():
    x = np.array([0.05, -0.03, 0.02, -0.01, 0.01, -0.09])
    idx = boot_index(len(x), 3, 100, 1)
    np.testing.assert_array_equal(idx, boot_index(len(x), 3, 100, 1))
    stats = boot_diff(x, x, np.zeros_like(x), idx)
    np.testing.assert_allclose(stats[["차이", "하한", "상한"]], 0, rtol=0, atol=0)


def test_randomization_includes_observation():
    assert upper_tail_p([0, 0.1, 0.2, np.nan], 0.2) == 0.5


@pytest.mark.parametrize("cp", [1, -1])
def test_iv_round_trip_and_theta_sign(cp):
    price = bs_price(100, 100, 0.3, 0.02, 0, 0.24, cp)
    assert implied_vol(price, 100, 100, 0.3, 0.02, 0, cp) == pytest.approx(0.24, abs=1e-10)
    assert leg_theta(100, 100, 0.3, 0.02, 0.24, cp) > 0


@pytest.mark.parametrize("downside", [False, True])
def test_factorial_effects_equal_paired_differences(downside):
    rng = np.random.default_rng(123)
    base, exit_only, entry_only, both = rng.normal(0, 0.03, (4, 24))
    cash = np.full(24, 0.002)
    result = factorial_reg(base, exit_only, entry_only, both, cash, downside=downside)
    np.testing.assert_allclose(result["계수"], result["짝 차이 평균"], atol=1e-12)

    def y(r):
        return np.minimum(r - cash, 0) if downside else r - cash

    assert result["계수"].sum() == pytest.approx(100 * (y(both) - y(base)).mean())


def test_public_summary_separates_downside_and_excess():
    import pandas as pd

    from examples.review_tables import summarize

    cash = pd.Series([0.001] * 4)
    summary = summarize(cash + [-0.02, 0, 0.03, 0.01], cash)
    assert summary["현금 하회"] == 1
    assert summary["평균 초과수익(연)"] == pytest.approx(0.06)
    assert summary["하방편차(연)"] == pytest.approx(0.01 * np.sqrt(12))
