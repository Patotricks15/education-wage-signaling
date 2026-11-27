"""Log-linear wage trends per group and education level, used for prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd

from education_wage_signaling.data import EDU_LEVELS, FIRST_YEAR, GROUPS


def fit_trends(long: pd.DataFrame) -> pd.DataFrame:
    """OLS of log wage on (year - FIRST_YEAR) for each group and level.

    Returns one row per (group, level) with intercept, slope (log points per year),
    and in-sample R^2. The fit describes a trend only; it has no experience term.
    """
    rows = []
    for (group, level), sub in long.groupby(["group", "level"], sort=False):
        x = (sub["year"] - FIRST_YEAR).to_numpy(dtype=float)
        y = sub["log_wage"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        fitted = intercept + slope * x
        ss_res = float(np.sum((y - fitted) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        rows.append(
            {
                "group": group,
                "level": level,
                "intercept": float(intercept),
                "slope": float(slope),
                "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
                "n_years": int(len(sub)),
            }
        )
    return pd.DataFrame(rows)


def predict_log_wage(trends: pd.DataFrame, group: str, level: str, year: int) -> float:
    """Predicted log hourly wage from the fitted trend for one group, level and year."""
    if group not in GROUPS:
        raise KeyError(f"unknown group: {group}")
    if level not in EDU_LEVELS:
        raise KeyError(f"unknown education level: {level}")
    row = trends[(trends["group"] == group) & (trends["level"] == level)]
    if row.empty:
        raise KeyError(f"no trend fitted for {group}/{level}")
    r = row.iloc[0]
    return float(r["intercept"] + r["slope"] * (year - FIRST_YEAR))
