# Wave 5: distributional influence diagnostics

Run `analyze.py`, followed by `visualize.py`. This folder is a separate
sensitivity audit. It does not modify the primary Wave 5/Wave 6 estimates,
figures, samples or manuscript. Parameters are at the top of `analyze.py`.

The original country-gradient model is retained: moderator per five Gini
points, centered log GDP and its square, REML residual heterogeneity and
modified Knapp–Hartung t(K-4) inference. The first-stage country estimates
and controls are unchanged. Gini uses 52 countries and redistribution 38.

The audit includes every single-country deletion, leverage and leave-one-out
predictive residual diagnostics, fixed-threshold exclusion sensitivities,
equal-country OLS/HC3, and inverse-total-variance weighted Huber regression.
Huber uses tuning 1.345, MAD scale and H2 covariance. Country-pairs bootstrap
uses 2,000 attempts for each of six models, refitting the REML variance and
Huber estimator in every draw. Bootstrap-SE/t intervals and percentile
intervals are saved separately. These working robust regressions are labeled
separately from the original REML model.

High leverage is hat > 3p/K, p=4. A residual flag requires an absolute
leave-one-out predictive standardized residual above 3. High leverage does
not establish a data error or justify removing a country from the primary
sample. Full leverage and moderator-specific partial leverage are both saved.

The individual-level pooled RCS check retains original survey weights,
country intercepts, available individual controls, and income interactions
with linear and squared centered log GDP. It reports every country deletion,
the joint three-term interaction and both income-range contrasts. BH q values
within each type of deletion comparison are saved to expose selection risks.
Country composition is additionally checked using the same countries in
Waves 5 and 6, retaining both waves' results.

Results:

- `Results/report.md`: complete interpretation and all method comparisons.
- `Results/method_comparison.csv`: all 42 country-gradient method results.
- `Results/country_influence.csv`: leverage, residuals and coefficient influence.
- `Results/leave_one_country_out.csv`: all 270 country-gradient deletions.
- `Results/pooled_rcs_country_deletions.csv`: individual-level RCS checks.
- `Results/common_country_comparison.csv`: matched-country results in both waves.
- `Results/country_metadata_audit.csv`: survey-year, sample and source-value checks.
- `Results/wave5_wave6_decomposition.csv`: descriptive effect-size/SE comparison.
- `Results/bootstrap_coefficients.npz`: all country-bootstrap coefficient draws.
- `Figures/wave5_robustness_comparison`: five methods across six national models,
  with 95% intervals. The individual-level RCS checks are in the results tables.

Every tested sensitivity is retained. A favorable country deletion is not
adopted as the primary result. Cross-wave coefficient comparisons are
descriptive and do not test a causal or temporal difference.

Methods references: [metafor influence diagnostics](https://wviechtb.github.io/metafor/reference/influence.html)
and [statsmodels robust linear models](https://www.statsmodels.org/stable/rlm.html).
