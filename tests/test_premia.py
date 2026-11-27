import numpy as np
import pandas as pd
import pytest

from education_wage_signaling.data import to_long, validate_wages
from education_wage_signaling.model import fit_trends, predict_log_wage
from education_wage_signaling.premia import (
    log_premium_over_hs,
    newey_west_mean_test,
    sheepskin_gap,
)


def test_sheepskin_gap_matches_closed_form(wage_table):
    # Bachelor's step over 2 assumed years minus HS->some-college step over 2 years.
    wide = validate_wages(wage_table)
    gap = sheepskin_gap(wide)
    t = wide["year"].to_numpy() - 1973
    credential = ((3.4 + 0.006 * t) - (3.1 + 0.002 * t)) / 2
    non_credential = ((3.1 + 0.002 * t) - (3.0 + 0.002 * t)) / 2
    np.testing.assert_allclose(gap.to_numpy(), credential - non_credential, rtol=1e-10)
    assert (gap > 0).all()


def test_log_premium_over_hs_matches_log_ratio(wage_table):
    wide = validate_wages(wage_table)
    prem = log_premium_over_hs(wide)
    assert "high_school" not in prem.columns
    expected = 0.4 + 0.004 * (wide["year"].to_numpy() - 1973)  # (3.4+0.006t) - (3.0+0.002t)
    np.testing.assert_allclose(prem["bachelors_degree"].to_numpy(), expected, rtol=1e-10)


def test_newey_west_test_covers_true_mean():
    rng = np.random.default_rng(0)
    series = pd.Series(0.5 + rng.normal(0, 1, 200))
    test = newey_west_mean_test(series)
    assert test.mean == pytest.approx(series.mean())
    assert test.ci_low < 0.5 < test.ci_high


def test_fit_trends_recovers_known_slope(wage_table):
    trends = fit_trends(to_long(validate_wages(wage_table)))
    row = trends[(trends["group"] == "all") & (trends["level"] == "bachelors_degree")].iloc[0]
    assert row["slope"] == pytest.approx(0.006, abs=1e-9)
    assert row["r2"] == pytest.approx(1.0, abs=1e-9)
    expected = 3.4 + 0.006 * (2000 - 1973)
    assert predict_log_wage(trends, "all", "bachelors_degree", 2000) == pytest.approx(expected)


def test_predict_log_wage_rejects_unknown_level(wage_table):
    trends = fit_trends(to_long(validate_wages(wage_table)))
    with pytest.raises(KeyError):
        predict_log_wage(trends, "all", "phd", 2000)
