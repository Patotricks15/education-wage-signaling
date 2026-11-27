# Education as a signal: descriptive wage-premia test (US, 1973–2022)

> **Read first.** The data are aggregated group means by year. They have no experience variable, and the fit of the signalling-relevant pattern is weak. The results below are descriptive. They are **not** a causal test of signalling (Spence) versus human capital.

## Problem

Spence's signalling model says education can earn a wage premium even when it adds no productivity, because the credential reveals ability. A human-capital model says the premium reflects skills acquired in school. Both predict a wage premium by education level, so the premium alone does not separate them.

This project asks a narrower question: **do the wage premia by education level show the pattern a credential (sheepskin) effect would produce?** It compares the wage return of the step that ends in a bachelor's degree with the return of a step of the same length that does not end in a degree.

## Data

Kaggle `asaniczka/wages-by-education-in-the-usa-1973-2022` (EPI *State of Working America* data, CC0-1.0). It is one row per year with mean hourly wages by education level, for all workers and by gender, race and race × gender. Details and download instructions are in [`data/README.md`](data/README.md).

**Fit limits from the data itself:**
- Aggregated group means: 50 annual observations per series, no individual records.
- **No experience variable.** Signalling predicts that the premium should shrink with experience as employers learn productivity; human capital predicts it should grow or persist. Neither can be tested here, so the experience test in the project plan was dropped.
- Years of schooling per level are assumptions (see Method).

## Method

1. **Premia.** `ln(w_level / w_HS)` by year, for every group.
2. **Trends.** OLS of log wage on year, per group and level. R² shows how well a smooth time trend describes each series. This is descriptive only.
3. **Sheepskin gap.** Credential step (some college → bachelor's) return per assumed year of schooling, minus non-credential step (high school → some college) return per year. Both steps are assumed to span 2 years, so the gap is not driven by the length difference. Assumed years: less than HS 11, HS 12, some college 14, bachelor's 16, advanced 18.
4. **Inference.** Mean of the annual gap with Newey-West (HAC, 4 lags) standard errors, because consecutive years are autocorrelated.
5. **Sensitivity.** Some college set to 13, 14 and 15 years.
6. **Groups.** The same test for each group.

Implementation: `src/education_wage_signaling/` (`data.py`, `premia.py`, `model.py`, `api.py`). Analysis: `notebooks/01_analysis.ipynb`, source in `notebooks/01_analysis.py`.

## Results

**Premia (all workers).** The bachelor's premium over high school rose from ln ≈ 0.39 in 1973 (wage 32.8 vs 22.2) to ln ≈ 0.64 in 2022 (41.6 vs 21.9). The less-than-high-school gap widened from ln ≈ −0.20 to −0.28. The trend fits describe the degree levels well (R² = 0.87 bachelor's, 0.93 advanced) and the lower levels poorly (R² = 0.21 less than HS, 0.03 HS, 0.19 some college).

**Sheepskin gap (all workers).**

| Statistic | Value |
|---|---|
| Mean gap (log points per assumed year) | **0.147** |
| HAC standard error | 0.010 |
| 95% CI | [0.127, 0.167] |
| Years with gap > 0 | 50 of 50 |
| Linear trend in gap | +0.022 per decade (HAC p ≈ 3e-32) |

Era averages (per year of schooling):

| Era | Credential step (SC→BA) | Non-credential step (HS→SC) | Gap |
|---|---|---|---|
| 1973–1989 | 0.158 | 0.045 | 0.113 |
| 1990–2005 | 0.201 | 0.062 | 0.139 |
| 2006–2022 | 0.241 | 0.054 | 0.188 |

**Gap by group** (mean, log points per year; all positive in every year):

| Group | Gap | 95% CI |
|---|---|---|
| All | 0.147 | [0.127, 0.167] |
| Men | 0.157 | [0.138, 0.175] |
| Women | 0.120 | [0.102, 0.138] |
| White | 0.146 | [0.128, 0.165] |
| Black | 0.123 | [0.099, 0.147] |
| Hispanic | 0.118 | [0.096, 0.140] |

**Sensitivity to the years mapping** (only the some-college assumption varied):

| Some-college years | Credential span | Non-credential span | Mean gap | 95% CI | Years > 0 |
|---|---|---|---|---|---|
| 13 | 3 | 1 | 0.027 | [0.014, 0.040] | 45 of 50 |
| **14 (baseline)** | 2 | 2 | 0.147 | [0.127, 0.167] | 50 of 50 |
| 15 | 1 | 3 | 0.364 | [0.322, 0.407] | 50 of 50 |

The sign holds across the mapping, but the size does not. At 13 years the gap is close to zero.

### Figures

Premia over high school, all workers:

![Education premia over high school](reports/figures/fig02_log_premium_over_hs.png)

Sheepskin gap by year, with the mean and its 95% HAC interval:

![Sheepskin gap](reports/figures/fig03_sheepskin_gap.png)

Bachelor's premium over high school, by group:

![Bachelor's premium by group](reports/figures/fig04_bachelor_premium_by_group.png)

Mean hourly wage by level (all figures, including `fig01_wages_by_level.png`, are in `reports/figures/`).

### Interpretation

The data show a consistent credential-step pattern. The return to the step ending in a bachelor's degree is larger per year than the return to an equal-length step without a degree, in every year and every group, and the gap widened over time. This is what a sheepskin effect would produce.

It does not show signalling. The credential step also adds schooling content, so a human-capital model produces the same pattern. Also, the magnitude depends on the years-of-schooling assumption (Sensitivity table). Without an experience axis, the signalling-specific prediction cannot be tested.

## Limitations

- **Not a causal test.** The analysis describes premia. It does not identify why they exist.
- **Signalling and human capital are not separated.** Both predict a positive credential step. The experience-profile test that would separate them needs individual data with experience (e.g. CPS or NLSY).
- **Weak fit where it matters.** The less-than-HS, HS and some-college trend fits have R² of 0.03–0.21, and the degree trends mostly describe a smooth upward drift, not a discriminating prediction.
- **Assumed years of schooling.** The per-year returns depend on the mapping. The sign is robust for 13–15 years; the magnitude is not.
- **Aggregated, autocorrelated data.** The 50 annual points are group means. HAC standard errors are approximate, and there is no within-year variation.
- **Units and price basis unverified.** The Kaggle metadata does not state them. The analysis uses ratios, so units cancel in the premia and the gap.
- **Simple trend model.** The prediction endpoint uses an in-sample log-linear trend. It is not a forecast and should not be used for decisions about individuals.

## Project layout

```
src/education_wage_signaling/   data.py (load, validate, reshape), premia.py (returns, gap, HAC test),
                                model.py (log-linear trends), api.py (FastAPI)
notebooks/01_analysis.py        analysis in jupytext percent format (paired .ipynb is executed in place)
reports/figures/                saved figures
tests/                          offline pytest suite on a synthetic wage table with known slopes
data/README.md                  source, licence, download
```

## How to run

Requires Python 3.10+.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 1. Download the data (see data/README.md)
env -u KAGGLE_API_TOKEN /home/patotricks15/.local/share/kaggle-venv/bin/kaggle datasets download \
  -d asaniczka/wages-by-education-in-the-usa-1973-2022 -p data/raw --unzip

# 2. Tests (offline, synthetic data)
.venv/bin/pytest

# 3. Notebook: convert and execute in place (writes figures to reports/figures/)
.venv/bin/jupytext --to ipynb notebooks/01_analysis.py -o notebooks/01_analysis.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_analysis.ipynb

# 4. API (reads data/raw/wages_by_education.csv, or EWS_DATA_PATH)
.venv/bin/uvicorn education_wage_signaling.api:create_app --factory --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"education":"bachelors_degree","year":2022,"group":"all"}'
```

`POST /predict` takes `education` (one of the five levels), `year` (1973–2022, integer) and `group` (`all`, `men`, `women`, `white`, `black`, `hispanic`; default `all`). It returns the in-sample trend prediction, the premium over high school, and the trend R². Unknown fields, out-of-range years, wrong types and malformed JSON return 422.

Example response for 2022, bachelor's, all workers: predicted hourly wage 40.15, premium over high school 90.5%, trend R² 0.875.

## Licence

Data: CC0-1.0, as reported by the Kaggle CLI and dataset metadata (see `data/README.md`). The code in this repository has no licence file yet.
