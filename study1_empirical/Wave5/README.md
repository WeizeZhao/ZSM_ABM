# WVS Wave 5: comparable Study 1 analyses

This folder contains three analysis scripts and three visualization scripts.
It reuses the shared methods in `../analyze_nonlinearity.py` and does not run
the full individual/country moderator screen or change the Wave 6 analysis.

## Run order

1. `analyze_adversity.py`: savings-status models, income-RCS robustness and
   settlement-size sensitivity; also exports data and linkage audits.
2. `analyze_fd.py`: four financial-dissatisfaction models and the four-panel figure data.
3. `analyze_distribution.py`: disposable Gini, redistribution, country-gradient
   REML regressions, country forest, four regression tables and validation.
4. Run each matching `visualize_*.py` after its analysis. These scripts run
   directly in Spyder; parameters are at the top. Install the dependencies
   listed in the parent folder's requirements file.

All outputs stay in this folder's `Results` and `Figures` directories.

## Data and statistical specification

The raw harmonized Wave 5 subset contains 83,975 respondents
in 58 countries, surveyed in 2004–2009.
ZSM is `11 - E041`; income is `X047_WVS`; financial dissatisfaction is
`11 - C006`; savings is `X044 - 1`; original survey weights are `S017`.
Income categories are national survey responses, not monetary income or verified
population deciles.
The shared cache was aligned to the source archive; source records and missingness
are independently checked in `Results/validation.json`.

Food, medical and cash-income deprivation were not measured in this wave.
The hardship replication therefore examines savings status without these three
controls, matching Wave 6's separate-savings robustness model. The savings plot
contains this available comparison alone.

Controls and inference match Wave 6: age centered at 45 in decades and squared,
sex, three education categories, six marital categories, eight employment categories,
and continuous political self-placement centered at 5.5; original survey weights,
country intercepts and country-clustered CR1 covariance. Entirely unavailable control
domains are omitted only in that country, up to two; measured required variables
use complete cases. Each country requires 100 retained respondents and eight
observed income categories. Town size is a separate sensitivity analysis.

Income splines use knots 1, 4, 6 and 8. FD targets are the within-country mean
and +/-1 SD, bounded by observed support; predictions use survey-weight totals.
Savings models use income and income squared and include an income-spline check.

National gradients are OLS slopes through every integer-position prediction
in ranges 1–10, 1–5 and 6–10, from independent survey-weighted country RCS models
with HC1 covariance. Meta-regressions include centered log GDP and its square,
REML residual heterogeneity and modified Knapp–Hartung t(K-4) inference. The six
Gini/redistribution tests share one BH correction. First-stage controls and income
coefficients are country-specific. Pooled distributional spline checks are also saved.

SWIID and GDP are linked to the observed survey year. A country-wave spanning
multiple years uses survey-weighted averages of exact-year indicators; incomplete
year coverage stays missing. The annual values and resulting country contexts are
in `Results/Data`. Forest GDP/Gini terciles and redistribution median splits are
computed within this wave, with thresholds and group counts recorded.

## Samples

| Analysis | Respondents | Countries |
|---|---:|---:|
| Savings | 49,449 | 49 |
| Financial dissatisfaction | 53,138 | 53 |
| gini_disp | 53,702 | 52 |
| abs_red | 38,973 | 38 |

## Outputs

- `Figures/adversity_savings`: savings categories versus saving money.
- `Figures/financial_satisfaction`: the same 2x2 layout as Wave 6.
- `Figures/distributional_environments`: conditional curves and income gradients.
- `Figures/distributional_country_gradients`: GDP-adjusted country scatterplots,
  REML lines and confidence intervals for the three income ranges.
- `Figures/country_income_zsm_forest`: individual countries and GDP/Gini/redistribution
  groups, with separate axes for pooled and country rows.

Every figure is supplied as PNG and vector PDF. Regression tables are in
`Results/Tables`; all covariate estimates appear before focal estimates.
`Results/replication_summary.md` reports the results without selecting tests
by direction or significance. Its CSV, detailed estimates, fitted models,
sample audits and uncertainty estimates are preserved for further analysis.

Forest country intervals are 90%, 95% and 99%, using HC1 covariance and
t(n-p) references. Group summaries use REML and modified Knapp–Hartung
t(K-1) intervals. Asterisks mark evaluation outside observed income support.
