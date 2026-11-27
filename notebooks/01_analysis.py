# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Education as a signal: descriptive analysis of wage premia
#
# **Question.** Are the wage premia by education level consistent with signalling (Spence)
# or with pure human capital?
#
# **Data limits (read first).** The source table is aggregated: one row per year (1973–2022),
# with mean hourly wages by education level and by group. It has **no experience variable**,
# so the experience-profile test in the project plan cannot be run. The analysis below uses
# only the time and group dimensions. Results are descriptive and are not a causal test of signalling.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from education_wage_signaling.data import EDU_LEVELS, GROUPS, load_wages, to_long
from education_wage_signaling.model import fit_trends
from education_wage_signaling.premia import (
    YEARS_OF_SCHOOLING,
    log_premium_over_hs,
    newey_west_mean_test,
    sheepskin_gap,
    step_return,
)

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RAW = ROOT / "data" / "raw" / "wages_by_education.csv"
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

wide = load_wages(RAW)
long = to_long(wide)
print(f"years: {wide['year'].min()}–{wide['year'].max()} (n={len(wide)})")
print(f"groups: {list(GROUPS)}  levels: {list(EDU_LEVELS)}")
print(f"missing values: {int(long['wage'].isna().sum())}")

# %% [markdown]
# ## 1. Wages by education level over time

# %%
labels = {
    "less_than_hs": "< high school",
    "high_school": "High school",
    "some_college": "Some college",
    "bachelors_degree": "Bachelor's",
    "advanced_degree": "Advanced",
}
fig, ax = plt.subplots(figsize=(8, 4.5))
for level in EDU_LEVELS:
    ax.plot(wide["year"], wide[level], label=labels[level], lw=2)
ax.set_xlabel("Year")
ax.set_ylabel("Mean hourly wage (source units)")
ax.set_title("Mean hourly wage by education level, all workers")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "fig01_wages_by_level.png")
plt.show()

# %% [markdown]
# ## 2. Log wage premium over high school
#
# Premia are log differences `ln(w_level / w_HS)`, so a gap of 0.5 means roughly a 65% higher wage.

# %%
prem_all = log_premium_over_hs(wide)
fig, ax = plt.subplots(figsize=(8, 4.5))
for level in prem_all.columns:
    ax.plot(prem_all.index, prem_all[level], label=labels[level], lw=2)
ax.axhline(0, color="grey", lw=0.8)
ax.set_xlabel("Year")
ax.set_ylabel("ln(wage / wage of high-school workers)")
ax.set_title("Education premia over high school, all workers")
ax.legend(frameon=False, ncol=2)
fig.tight_layout()
fig.savefig(FIG / "fig02_log_premium_over_hs.png")
plt.show()

# %% [markdown]
# ## 3. Trends in premia (log-linear fits)
#
# Each level gets an OLS fit of log wage on year. The R² shows how well a smooth time trend
# describes each series. A high R² describes smooth trends; it does not discriminate between
# signalling and human capital.

# %%
trends = fit_trends(long)
trend_all = trends[trends["group"] == "all"].set_index("level")
trend_all = trend_all.assign(slope_pct_per_year=100 * (np.exp(trend_all["slope"]) - 1))
display_cols = ["slope", "slope_pct_per_year", "r2", "n_years"]
print(trend_all.loc[list(EDU_LEVELS), display_cols].round(4).to_string())

# %% [markdown]
# ## 4. Sheepskin gap: credential step versus non-credential step
#
# Signalling models predict a wage jump at completion of a credential that is larger than
# the return to schooling years without one. The comparison uses two steps with the same
# assumed length (2 years):
#
# * **credential step:** some college → bachelor's degree
# * **non-credential step:** high school → some college (no degree)
#
# The sheepskin gap is the credential step return per year minus the non-credential step
# return per year. Both steps depend on the assumed years of schooling, so Section 5 tests
# sensitivity to that mapping.

# %%
gap_all = sheepskin_gap(wide)
test_all = newey_west_mean_test(gap_all, maxlags=4)
print(
    f"mean gap = {test_all.mean:.4f} log points/yr, HAC SE = {test_all.se:.4f}, "
    f"95% CI [{test_all.ci_low:.4f}, {test_all.ci_high:.4f}], p = {test_all.p_value:.2g}, "
    f"share of years > 0 = {(gap_all > 0).mean():.0%}"
)

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(gap_all.index, gap_all.values, marker="o", ms=3, lw=1.5, label="Annual sheepskin gap")
ax.axhspan(test_all.ci_low, test_all.ci_high, color="tab:orange", alpha=0.2, label="95% HAC CI of mean")
ax.axhline(test_all.mean, color="tab:orange", lw=2, label=f"Mean = {test_all.mean:.3f}")
ax.axhline(0, color="grey", lw=0.8)
ax.set_xlabel("Year")
ax.set_ylabel("Credential minus non-credential return\n(log points per year)")
ax.set_title("Sheepskin gap, all workers")
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "fig03_sheepskin_gap.png")
plt.show()

# %%
t_years = gap_all.index.to_numpy(dtype=float)
trend_fit = sm.OLS(gap_all.values, sm.add_constant(t_years - 1973)).fit(
    cov_type="HAC", cov_kwds={"maxlags": 4}
)
print(
    f"gap trend: {trend_fit.params[1] * 10:+.4f} log points per decade "
    f"(HAC p = {trend_fit.pvalues[1]:.2g})"
)

# %% [markdown]
# ### Era averages of the two steps (per year of schooling)

# %%
eras = {"1973–1989": (1973, 1989), "1990–2005": (1990, 2005), "2006–2022": (2006, 2022)}
rows = []
cred = step_return(wide, "some_college", "bachelors_degree")
noncred = step_return(wide, "high_school", "some_college")
for name, (a, b) in eras.items():
    sel = (cred.index >= a) & (cred.index <= b)
    rows.append(
        {
            "era": name,
            "credential (SC→BA)": cred[sel].mean(),
            "non-credential (HS→SC)": noncred[sel].mean(),
            "gap": cred[sel].mean() - noncred[sel].mean(),
        }
    )
era_table = pd.DataFrame(rows).set_index("era")
print(era_table.round(4).to_string())

# %% [markdown]
# ## 5. Sensitivity to the years-of-schooling mapping
#
# Years per level are approximations. Only `some_college` changes the sheepskin gap
# (the other mapping values are held fixed). The tested values are 13, 14 and 15 years.

# %%
sens_rows = []
for sc_years in (13, 14, 15):
    years_map = {**YEARS_OF_SCHOOLING, "some_college": sc_years}
    g = sheepskin_gap(wide, years=years_map)
    t = newey_west_mean_test(g)
    sens_rows.append(
        {
            "some_college_years": sc_years,
            "credential_span": years_map["bachelors_degree"] - sc_years,
            "non_credential_span": sc_years - years_map["high_school"],
            "mean_gap": t.mean,
            "ci_low": t.ci_low,
            "ci_high": t.ci_high,
            "share_years_positive": float((g > 0).mean()),
        }
    )
sens = pd.DataFrame(sens_rows).set_index("some_college_years")
print(sens.round(4).to_string())

# %% [markdown]
# ## 6. Does the gap hold across groups?
#
# Each group gets the same sheepskin-gap test. A consistent sign across groups is
# descriptive only: it does not separate the two theories.

# %%
group_rows = []
for group, prefix in GROUPS.items():
    g = sheepskin_gap(wide, prefix=prefix)
    t = newey_west_mean_test(g)
    group_rows.append(
        {
            "group": group,
            "mean_gap": t.mean,
            "se_hac": t.se,
            "ci_low": t.ci_low,
            "ci_high": t.ci_high,
            "share_years_positive": float((g > 0).mean()),
            "r2_bachelors_trend": float(
                trends[(trends["group"] == group) & (trends["level"] == "bachelors_degree")]["r2"].iloc[0]
            ),
        }
    )
group_table = pd.DataFrame(group_rows).set_index("group")
print(group_table.round(4).to_string())

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
for group, prefix in GROUPS.items():
    prem = log_premium_over_hs(wide, prefix=prefix)["bachelors_degree"]
    ax.plot(prem.index, prem.values, label=group, lw=2 if group == "all" else 1.3)
ax.axhline(0, color="grey", lw=0.8)
ax.set_xlabel("Year")
ax.set_ylabel("ln(bachelor's wage / high-school wage)")
ax.set_title("Bachelor's premium over high school, by group")
ax.legend(frameon=False, ncol=3)
fig.tight_layout()
fig.savefig(FIG / "fig04_bachelor_premium_by_group.png")
plt.show()

# %% [markdown]
# ## 7. What the data cannot tell us
#
# * **No experience dimension.** Signalling predicts the premium should shrink with
#   experience as employers learn productivity; human capital predicts it should grow
#   or persist. This table has no experience axis, so neither prediction can be tested.
# * **Aggregated, autocorrelated series.** 50 annual observations of group means. The
#   HAC standard errors are approximate, and there is no micro-level variation.
# * **Assumed years of schooling.** The credential and non-credential steps depend on the
#   years mapping (Section 5).
# * **Credential step includes more schooling.** A credential step can reflect extra skill
#   content, not only a signal, so a positive gap is consistent with both theories.
