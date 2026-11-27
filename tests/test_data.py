import pytest

from education_wage_signaling.data import to_long, validate_wages


def test_validate_rejects_missing_column(wage_table):
    with pytest.raises(ValueError, match="missing"):
        validate_wages(wage_table.drop(columns=["men_advanced_degree"]))


def test_validate_rejects_non_positive_wage(wage_table):
    bad = wage_table.copy()
    bad.loc[3, "bachelors_degree"] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        validate_wages(bad)


def test_to_long_has_one_row_per_group_level_year(wage_table):
    long = to_long(validate_wages(wage_table))
    assert len(long) == 50 * 6 * 5
    assert {"group", "level", "wage", "log_wage"} <= set(long.columns)
