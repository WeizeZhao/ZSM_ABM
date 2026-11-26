# Distributional country-gradient specification check

This check evaluates methodological alternatives to the current manuscript's
Table 5. It does not change the primary models, manuscript, or figures.

All specifications use the existing adjusted country RCS gradients, existing
income ranges and eligible countries. Redistribution uses 33 countries.
Individual controls, ideology missingness treatment, income knots, and
first-stage survey weights remain unchanged. All tests are two-sided.

The four specifications were fixed for this diagnostic run before calculating
the alternative estimates. This is a sensitivity analysis prompted by known
results, not a preregistered confirmatory test.

| Method | Macro adjustment | Income 1-5 coefficient | 95% CI | p | Income 6-10 p |
|---|---|---:|---|---:|---:|
| REML + modified Knapp-Hartung | Log GDP | -0.04571 | [-0.10163, 0.01022] | .10548 | .32408 |
| Equal-country OLS + HC3 | Log GDP | -0.04712 | [-0.11326, 0.01902] | .15605 | .34655 |
| REML + modified Knapp-Hartung | Log GDP + market Gini | -0.05199 | [-0.11092, 0.00695] | .08160 | .29346 |
| Equal-country OLS + HC3 | Log GDP + market Gini | -0.05578 | [-0.12718, 0.01562] | .12095 | .28280 |

Coefficients indicate the change in the income-ZSM slope associated with five
additional redistribution Gini points. Market-Gini-adjusted specifications
condition on initial income inequality and therefore estimate a different
conditional association from GDP-only specifications. Disposable Gini is not
added as a simultaneous control in the redistribution specifications.

None of the income 1-5 redistribution estimates reaches p < .05. The direct
lower-minus-upper tests yield p = .691-.905. A significant coefficient in one
income range and a nonsignificant coefficient in another would not itself
establish a difference between ranges.

The full-range redistribution associations have nominal p = .018-.050 across
the four specifications. `Results/specifications.csv` reports all coefficients,
confidence intervals, p values, BH q values across six comparisons per
specification, and BH q values across all 24 comparisons. Results must not be
selected for presentation according to significance.

`Results/between_band_tests.csv` reports direct contrasts using the paired
country data. First-stage lower/upper covariance is recovered from saved
country model covariance matrices for the REML contrast. The equal-country
contrast uses HC3 on the within-country lower-minus-upper outcome.

`Results/country_weights.csv` exposes country weights, residuals and leverage.
`Results/macro_correlations.csv` documents correlations among redistribution,
market Gini and log GDP; redistribution and log GDP correlate at r = .594.
The original Table 5 estimates and standard errors are reproduced numerically.

Run `analyze.py` directly with Python or Spyder. Required packages are NumPy,
Pandas and SciPy. Source analyses are read from `PROJECT`; outputs are written
only to this folder's `Results` subfolder.

Methodological references:

- Jackson and colleagues' treatment of weighted least squares and
  Hartung-Knapp inference:
  https://doi.org/10.1002/jrsm.1356
- HC3 covariance implementation/documentation:
  https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hc3.html
