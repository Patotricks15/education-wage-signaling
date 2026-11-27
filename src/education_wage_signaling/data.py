"""Load and reshape the EPI-derived wages-by-education table (wide -> long)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EDU_LEVELS: tuple[str, ...] = (
    "less_than_hs",
    "high_school",
    "some_college",
    "bachelors_degree",
    "advanced_degree",
)

# Column prefix per population group; "" means the all-workers columns.
GROUPS: dict[str, str] = {
    "all": "",
    "men": "men_",
    "women": "women_",
    "white": "white_",
    "black": "black_",
    "hispanic": "hispanic_",
}

FIRST_YEAR = 1973
LAST_YEAR = 2022


def expected_columns() -> list[str]:
    """Return the year column followed by every wage column the analysis uses."""
    return ["year", *[f"{prefix}{level}" for prefix in GROUPS.values() for level in EDU_LEVELS]]


def validate_wages(df: pd.DataFrame) -> pd.DataFrame:
    """Check the wide table and return it sorted by year with the expected columns only."""
    missing = [c for c in expected_columns() if c not in df.columns]
    if missing:
        raise ValueError(f"wage table is missing {len(missing)} column(s), e.g. {missing[:3]}")

    out = df[expected_columns()].copy()
    out["year"] = out["year"].astype(int)
    wage_cols = [c for c in out.columns if c != "year"]
    out[wage_cols] = out[wage_cols].astype(float)

    if out["year"].duplicated().any():
        raise ValueError("wage table has duplicate years")
    if out["year"].min() < FIRST_YEAR or out["year"].max() > LAST_YEAR:
        raise ValueError(f"years must lie in [{FIRST_YEAR}, {LAST_YEAR}]")
    if out[wage_cols].isna().any().any():
        raise ValueError("wage table has missing values")
    if (out[wage_cols] <= 0).any().any():
        raise ValueError("wages must be strictly positive")

    return out.sort_values("year").reset_index(drop=True)


def load_wages(path: Path | str) -> pd.DataFrame:
    """Read the raw CSV from disk and validate it."""
    return validate_wages(pd.read_csv(path))


def to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Stack the wide table into one row per (year, group, level) with log wages."""
    frames = []
    for group, prefix in GROUPS.items():
        for level in EDU_LEVELS:
            col = f"{prefix}{level}"
            frame = wide[["year", col]].rename(columns={col: "wage"})
            frames.append(frame.assign(group=group, level=level))
    long = pd.concat(frames, ignore_index=True)
    long["log_wage"] = np.log(long["wage"])
    return long[["year", "group", "level", "wage", "log_wage"]]
