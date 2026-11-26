# Influence-resistant country-gradient comparisons

Run `analyze_robust_country_gradients.py`, then
`visualize_robust_country_gradients.py`. Settings are at the top of each script.
The analysis uses the existing country estimates in `Results/Fairness` and does
not change individual controls, GDP adjustment, countries, or primary outputs.
Required packages: numpy, pandas, scipy, statsmodels, scikit-learn, matplotlib.

The comparison is fixed at four estimators:

1. Original REML with modified Knapp–Hartung intervals.
2. The same REML analysis after clipping only the focal distributional predictor
   at its 5th and 95th country percentiles. Log GDP is unchanged. Percentiles use
   linear interpolation. This is a change of predictor, not just a change of SE.
3. Huber M regression with standard tuning 1.345, using equal-country weighting.
4. Multivariate Theil–Sen regression, also with equal-country weighting and log
   GDP adjustment. All three-country subsets are used, with exact multiplicities
   when a country occurs more than once in a bootstrap sample.

Each method is applied to both distributional indicators and all three income
ranges. No thresholds or countries are selected by the resulting p-values.
All countries, including ZAF, remain in every original-data estimate.

Country-pairs bootstrap: 1,999 repetitions, fixed seed, with each country record
resampled as a unit. Winsorization percentiles are recomputed in every bootstrap
sample. Huber and Theil–Sen use percentile bootstrap intervals without assigning
a conventional meta-regression p-value. The bootstrap treats saved country
gradient estimates as the observed country outcomes; it does not rerun WVS
individual-level models. All bootstrap draws, warnings and failures are saved.

The comparison figure uses bootstrap intervals for all three alternatives and
the original KH interval for the baseline. The CSV additionally reports KH
intervals and six-test BH corrections for winsorized REML.

Main files:

- `Results/robust_comparison.csv`: all estimates and both available interval types.
- `Results/bootstrap_draws.csv`: all resampling estimates.
- `Results/robust_country_weights.csv`: Huber weights and robust-model residuals.
- `Results/winsorization_audit.csv`: every original and clipped predictor value.
- `Results/bootstrap_failures.csv`: recorded failures, including their causes.
- `Results/design.json`: fixed settings, input checksum, and methodological sources.
- `Results/robust_estimation_report.md`: numerical interpretation.
- `Figures/robust_country_comparison.png` and `.pdf`: six-panel comparison.

Method sources:

- [Statsmodels RLM](https://www.statsmodels.org/stable/generated/statsmodels.robust.robust_linear_model.RLM.html)
- [Scikit-learn robust-regression guide](https://scikit-learn.org/stable/modules/linear_model.html#robustness-regression-outliers-and-modeling-errors)
- [Theil–Sen implementation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.TheilSenRegressor.html)
- [Winsorization definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mstats.winsorize.html)

Robust estimators and predictor clipping answer related but different statistical
questions. These comparisons supplement the original analysis; they do not
establish that an extreme country is erroneous or that a new method should
replace the primary model because its interval excludes zero.
