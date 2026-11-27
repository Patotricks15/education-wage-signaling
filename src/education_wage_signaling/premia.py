"""Schooling-step returns and sheepskin (credential) gap, plus HAC inference.

Years of schooling are approximate assumptions, not data: each level is mapped
to a typical number of completed years. Results should be checked against the
alternative mappings reported in the README.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from education_wage_signaling.data import EDU_LEVELS

YEARS_OF_SCHOOLING: dict[str, float] = {
    "less_than_hs": 11,
    "high_school": 12,
    "some_college": 14,
    "bachelors_degree": 16,
    "advanced_degree": 18,
}

# Non-credential step: 2 extra years of schooling, no degree conferred.
NON_CREDENTIAL_STEP = ("high_school", "some_college")
# Credential step: 2 years of schooling ending in a bachelor's degree.
CREDENTIAL_STEP = ("some_college", "bachelors_degree")


def step_return(
    wide: pd.DataFrame,
    lower: str,
    upper: str,
    prefix: str = "",
    years: dict[str, float] = YEARS_OF_SCHOOLING,
) -> pd.Series:
    """Log-wage increase per year of schooling between two adjacent levels, indexed by year."""
    span = years[upper] - years[lower]
    log_diff = np.log(wide[f"{prefix}{upper}"]) - np.log(wide[f"{prefix}{lower}"])
    return pd.Series((log_diff / span).to_numpy(), index=wide["year"].to_numpy())


def sheepskin_gap(
    wide: pd.DataFrame,
    prefix: str = "",
    years: dict[str, float] = YEARS_OF_SCHOOLING,
) -> pd.Series:
    """Per-year credential step return minus non-credential step return.

    Positive values are consistent with a sheepskin (credential) effect; they do
    not identify signalling, since the credential step also adds schooling content.
    """
    credential = step_return(wide, *CREDENTIAL_STEP, prefix=prefix, years=years)
    non_credential = step_return(wide, *NON_CREDENTIAL_STEP, prefix=prefix, years=years)
    return (credential - non_credential).rename("sheepskin_gap")


def log_premium_over_hs(wide: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    """ln(wage_level / wage_high_school) for every education level, indexed by year."""
    base = np.log(wide[f"{prefix}high_school"].to_numpy())
    out = {
        level: np.log(wide[f"{prefix}{level}"].to_numpy()) - base
        for level in EDU_LEVELS
        if level != "high_school"
    }
    return pd.DataFrame(out, index=wide["year"].to_numpy())


@dataclass(frozen=True)
class MeanTest:
    mean: float
    se: float
    t: float
    p_value: float
    ci_low: float
    ci_high: float
    n: int


def newey_west_mean_test(series: pd.Series, maxlags: int = 4) -> MeanTest:
    """Test whether the mean of a time series is zero, with Newey-West (HAC) standard errors."""
    values = series.dropna().to_numpy(dtype=float)
    fit = sm.OLS(values, np.ones_like(values)).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    ci_low, ci_high = fit.conf_int(alpha=0.05)[0]
    return MeanTest(
        mean=float(fit.params[0]),
        se=float(fit.bse[0]),
        t=float(fit.tvalues[0]),
        p_value=float(fit.pvalues[0]),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        n=int(values.size),
    )
