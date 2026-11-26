# WVS6 income-position support diagnostic

Run `audit_income_support.py`, followed by `visualize_income_support.py`.
Dependencies: NumPy, pandas, SciPy and Matplotlib. The paper root is configurable
at the top of the analysis script or through `ZSM_PAPER_ROOT`.

This diagnostic reproduces the current first-stage and country meta-regression
results exactly before calculating a fixed-reference-gradient sensitivity.
The source files and formal manuscript/results remain unchanged.

## Scope

The sample is the country-gradient estimation sample: 58 countries and 69,565
complete respondents under the existing available-control policy, including
52 countries/63,494 respondents for Gini and 33/40,835 for redistribution.
These counts do not describe every hardship or financial-satisfaction model.

Controls, original individual survey weights, country inclusion, RCS knots and
GDP/GDP-squared adjustment are held fixed. No sparse country is excluded.
The threshold N<10 is a descriptive flag, not an exclusion or significance rule.

## Coverage

In the Gini sample, 28 of 52 countries have fewer than ten observations at
income category 10; the median country N there is 8.5 (median Kish N=7).
In redistribution models, 21 of 33 countries have fewer than ten observations
at category 10; median N=7 (median Kish N approximately 6.3).
Income categories 1-5 have substantially better observed coverage.

The current 1,4,6,8 knots match the 5th/35th/65th/95th percentiles of the common
country-balanced, survey-weighted income distribution. No knot change is made.
The RCS is linear beyond category 8, so the fitted upper-range slope uses
information from categories 6-8 as well as the sparse highest categories.

Kish N describes unequal-weight precision only; it is not a full complex-survey
design effect. First-stage HC1 covariance and REML inverse-total-variance weights
account for estimated gradient precision, while sparse-region functional-form
uncertainty still needs interpretation.

## Sensitivity definition

The original gradient is OLS through fitted values at all integer positions in
the specified range. The alternative uses the same fitted values and their
covariance, but weights positions using one fixed reference distribution.
This reference averages the survey-weighted category proportions of all 58
eligible countries. All countries and all moderator models use the same weights,
renormalized within each income band.

Only the curve summary changes. This does not replace individual survey weights,
make the model respondent sample country-equal, or compute an average derivative.
Uniform-position and reference-weighted gradients target different summaries.

The estimates retain the same directions and similar magnitudes. For income
1-5, Gini changes from .03768 (p=.0193) to .03574 (p=.0223); redistribution from
-.05651 (p=.0408) to -.05557 (p=.0276). Full-range redistribution changes from
-.03809 (p=.0184) to -.04165 (p=.00759). The high-range intervals include zero
under both definitions. Within-method six-test BH corrections are saved.
This check supports reporting the original estimand alongside a sensitivity;
smaller p values do not determine which estimand answers the research question.

## Files

- `Results/country_income_support.csv`: N, weight share and Kish N by country/category.
- `support_summary.csv` and `top_two_support.csv`: overall and moderator-sample coverage.
- `income_reference_distribution.csv`: fixed reference probabilities.
- `country_gradient_comparison.csv`: original and reference-weighted country gradients.
- `meta_regression_sensitivity.csv`, `meta_weights.csv`: all six tests under both definitions.
- `precision_weight_diagnostics.csv`: first-stage SEs and meta-weight shares of sparse countries.
- `analysis_summary.md`, `validation.json`: full report and exact reproduction checks.
- `Figures/income_support.png` and `.pdf`: density and sparse-country proportions.

This is a limited diagnostic; no broader specification search was performed.
