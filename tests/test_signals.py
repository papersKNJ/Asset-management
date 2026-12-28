import numpy as np
import pandas as pd
import pytest

from strangle.regime.execution import first_trigger
from strangle.regime.markov import hamilton_step
from strangle.regime.signals import rv_regime, variance_ratio
from strangle.vkospi.signals import diff_rest, fire_days


def test_threshold_excludes_both_decision_and_latest_forecast():
    pred = pd.Series([1.0, 2.0, 4.0, 10.0, -9.0])
    result = fire_days(pred, 0.5, min_obs=3)
    assert result.loc[4, ["pred", "thr", "fire"]].tolist() == [10, 2, True]
    assert not result.at[3, "valid"]


def test_entry_is_strict_and_cannot_see_roll_day():
    cal = pd.bdate_range("2024-01-02", periods=4)
    sample = pd.DataFrame({"i_roll": [1, 2, 3], "roll": cal[1:]})
    signal = diff_rest(pd.Series([0, 0.1, -0.1, 9], index=cal), sample)
    assert signal.rest.tolist() == [0.0, 1.0, 0.0]
    assert signal.origin.tolist() == cal[:3].tolist()


def test_no_negative_index_wraparound():
    cal = pd.bdate_range("2024-01-02", periods=4)
    with pytest.raises(ValueError, match="previous"):
        diff_rest(pd.Series(1.0, index=cal), pd.DataFrame({"i_roll": [0], "roll": [cal[0]]}))


def test_transition_confirmation_resets_and_stops_before_expiry():
    bad = [[1, 1, 0, 1, 1, 0], [1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1]]
    np.testing.assert_array_equal(first_trigger([1, 1, 0], bad, 5, 2), [4, -1, -1])


def test_rv_threshold_ends_yesterday():
    x = pd.Series([0.01, 0.02, -0.01, 0.01, 0.5])
    actual = rv_regime(x, window=2, q=0.5, min_obs=3)
    assert actual.thr.iloc[-1] == pytest.approx(x.iloc[:-1].rolling(2).std().median())
    assert actual.bad.iloc[-1] == 1


def test_variance_ratio_uses_only_past_and_current():
    x = pd.Series(np.sin(np.arange(30)))
    new = x.copy()
    new.iloc[20:] += 10
    pd.testing.assert_series_equal(variance_ratio(x, 3, 10)[:20], variance_ratio(new, 3, 10)[:20])
    with pytest.raises(ValueError):
        variance_ratio(x, 10, 10)


def test_equal_likelihoods_leave_predicted_probability_unchanged():
    assert hamilton_step(0.5, 0.02, 0.0, 1.0, 1.0, 0.98, 0.94) == pytest.approx(0.48)
