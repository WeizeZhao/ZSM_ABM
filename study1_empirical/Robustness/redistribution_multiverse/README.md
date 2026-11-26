# Redistribution and income-ZSM gradients: finite specification analysis

This is an exploratory sensitivity analysis prompted by known Table 5 results.
It is not a preregistered confirmatory analysis. The manuscript and primary
Table 5 remain unchanged.

## Fixed design

The script executes the following complete grid once, without stopping at
significance or choosing country exclusions using results:

- Individual adjustment: age/age squared/sex; additionally education; or
  additionally education and continuous political self-placement.
- Macro adjustment: no GDP, or log real PPP GDP per capita.
- Redistribution: official absolute redistribution; relative redistribution
  using official absolute redistribution divided by market Gini; or the
  pre-existing median split at 9.6 Gini points.
- Income gradients: the original country-wide RCS with knots 1,4,6,8; or
  separate survey-weighted income slopes estimated within each income band.
- Country analysis: REML with modified Knapp-Hartung intervals; or equal-country
  OLS with HC3 covariance and Student-t inference.

The 72 specifications each estimate the full, lower and upper income-range
relationships, giving 216 coefficients. A further 72 direct lower-minus-upper
tests retain paired-country dependence. All tests are two-sided. Every estimate
and p value is retained. BH adjustments are provided across all 216 focal tests
and, separately, across the 72 specifications within each income band.

## Results using GDP and all individual controls

For the same original RCS country gradients, 33 countries and 41,053 respondents,
changing the continuous redistribution variable to the **existing** high/low
classification produces the following REML/Knapp-Hartung estimates:

| Redistribution encoding | Income range | Estimate | 95% CI | p |
|---|---|---:|---|---:|
| Absolute, per 5 Gini points | 1-5 | -0.04571 | [-0.10163, 0.01022] | .10548 |
| Relative, per 10 percentage points | 1-5 | -0.04788 | [-0.10236, 0.00661] | .08283 |
| Existing high versus low split | 1-5 | -0.13691 | [-0.26229, -0.01152] | .03338 |
| Existing high versus low split | 6-10 | -0.04032 | [-0.20891, 0.12827] | .62880 |

The split is high redistribution >9.6 versus low <=9.6, with 16 high and 17 low
countries. The threshold was already used in the country forest and was not
optimized here. The grouped association asks a different question from a
constant marginal association per unit of redistribution.

The income 1-5 grouped estimate has q=.08761 across all 216 focal tests and
q=.08969 across the 72 lower-income tests. The direct lower-versus-upper
effect difference is -0.09846, 95% CI [-0.30501, 0.10810], p=.33809.
One significant interval and one nonsignificant interval do not establish
that their effects differ.

The within-band linear approach with the same grouped predictor and full
controls gives a lower-income difference of -0.11023, 95% CI
[-0.21825, -0.00222], p=.04576 (25,607 lower-income respondents in 33 countries).
Its upper-income p=.32692, and its direct band-difference p=.71737. This is
an alternative gradient estimand; it does not validate the detailed nonlinear
shape of the original income spline.

Among all 36 GDP-adjusted lower-income specifications, four have nominal p<.05;
all four use the fixed high/low coding with REML. None has q<.05 after the
complete-grid correction. Among 36 specifications without GDP adjustment,
30 lower-income results have nominal p<.05. The latter do not separate the
redistribution association from differences in national economic development.

## Country coverage

Official redistribution data cover 34 WVS6 country-coded survey samples.
The existing GDP-adjusted sample has 33 because Taiwan lacks the linked GDP
measure. Omitting GDP allows that additional sample; dropping ideology
controls mainly adds respondents, not additional countries with official
redistribution measures. The fixed support rules exclude no country in this run.

Twenty other survey samples have market and disposable Gini values but no
official redistribution estimate. They are not added by subtracting those
Ginis. SWIID explicitly states that, for these countries, the difference may
reflect information derived from other countries rather than country-specific
tax/transfer redistribution:

https://fsolt.org/fsolt_quarto/swiid/swiid_faq/

No country is removed for a large residual, an inconvenient slope, or a p value.
Raw ideology values are not imputed. CHN/JOR/SGP omit the ideology covariate
where that item is entirely unavailable, matching the existing primary policy.

## Files and reproduction

- `analyze.py`: all settings at the top; run directly in Spyder or Python.
- `Results/design.json`: fixed grid, eligibility, measurement and stopping rule.
- `Results/all_specifications.csv`: all 216 estimates, intervals, p/q values,
  sample sizes and country lists.
- `Results/all_between_band_tests.csv`: all 72 direct contrasts.
- `Results/first_stage_gradients.csv`: adjusted country gradients, variances,
  lower/upper covariance and respondent counts.
- `Results/country_coverage.csv`: official coverage and excluded invalid fills.
- `Results/summary.csv`: complete counts by income band and GDP adjustment.
- `Results/validation.json`: original-model reproduction and completion checks.

The original Table 5 coefficients and standard errors are reproduced
numerically. The grouped lower-income estimate is also independently reproduced
using the formal Table 5 fitting function with a binary predictor. Association
tests do not establish a causal effect of redistribution or needs satisfaction.
