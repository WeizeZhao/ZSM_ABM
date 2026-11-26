# Disposable-income Gini and country income–ZSM gradients

This folder contains a sensitivity analysis of the disposable-income Gini
coefficients in Table 5. It does not replace the primary Fairness analysis or
modify the manuscript.

Run `analyze_gini_robustness.py` using the project's Python environment. All
settings are at the top of the script. It reads the existing prepared WVS6 data
through `codes/study1_empirical/_common.py` and uses the existing marital and
employment coding in `_additional_controls.py`. No additional downloads are
required. The `PROJECT` setting should point to the project root.

The script estimates the complete 3 × 2 × 3 × 3 grid:

- Individual controls: original; original on the expanded complete-case sample;
  original plus categorical marital and employment status.
- GDP adjustment: centered log real PPP GDP per capita, with or without its square.
- Country-level inference: REML with modified Knapp–Hartung; REML-weighted HC3;
  equal-country OLS with HC3.
- Income ranges: 1–10, 1–5, and 6–10.

The grid contains 54 estimates, including 18 for the whole income range. This is
a sensitivity analysis, not a preregistered set of independent confirmations.
All estimates and multiplicity-adjusted values are retained. Country omission
is used only for influence diagnostics, not to select the analysis sample.

Outputs in `Results`:

- `gini_sensitivity_report.md`: interpretation and principal comparisons.
- `specifications.csv`: every specification, estimate, interval, and p/q value.
- `country_gradients.csv`: first-stage country gradients and their variances.
- `first_stage_coefficients.csv`: all individual-level regression coefficients.
- `second_stage_coefficients.csv`: all country-level regression coefficients.
- `country_weights.csv`: country weights, residuals, and leverage diagnostics.
- `leave_one_country_out.csv`: influence diagnostics for the whole income range.
- `design.json`: analysis settings and methodological references.
- `validation.json`: independent HC3 validation and sample diagnostics.

The script checks that the original country gradients and all three original
Gini meta-regressions reproduce the existing primary outputs. HC3 calculations
were independently checked against statsmodels for both GDP specifications and
both principal control sets. Numerical results matched.
