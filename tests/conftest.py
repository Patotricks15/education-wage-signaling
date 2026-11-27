"""Shared synthetic wage table with known trends, so tests need no network or raw data."""

import numpy as np
import pandas as pd
import pytest

from education_wage_signaling.data import EDU_LEVELS, GROUPS, expected_columns

# log-wage intercept (at 1973) and slope per year, by level, for every group.
LEVEL_PARAMS = {
    "less_than_hs": (2.8, 0.000),
    "high_school": (3.0, 0.002),
    "some_college": (3.1, 0.002),
    "bachelors_degree": (3.4, 0.006),
    "advanced_degree": (3.6, 0.008),
}


def make_wage_table() -> pd.DataFrame:
    years = np.arange(1973, 2023)
    data = {"year": years}
    for prefix in GROUPS.values():
        for level in EDU_LEVELS:
            a, b = LEVEL_PARAMS[level]
            data[f"{prefix}{level}"] = np.exp(a + b * (years - 1973))
    df = pd.DataFrame(data)
    assert list(df.columns) == expected_columns()
    return df


@pytest.fixture
def wage_table() -> pd.DataFrame:
    return make_wage_table()
