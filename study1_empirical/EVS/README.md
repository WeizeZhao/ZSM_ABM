# EVS distributional-context analysis

Run `analyze_distribution.py`, then `visualize_distribution.py`. Parameters are
at the top of each script. The analysis uses the shared WVS Wave 6 estimation
functions in the parent `study1_empirical` folder. It does not run or change
the WVS analyses. No manuscript files are modified.

## Data and coding

Only EVS records (`study=1`, `wave=5`) in the joint ZA7505 v5.0.0 file are used:
59,438 respondents in 36 countries, surveyed in 2017-2021. WVS7 records are excluded.

- E039: original 1-10 scale; higher values mean competition is viewed as harmful.
- C002_01: reversed as `6 - response`, giving 1 strongly disagree to 5 strongly
  agree with prioritizing native workers when jobs are scarce.
- A165: `response - 1`; 0 most people can be trusted, 1 cannot be too careful.
- Income: X047E_EVS5, country-specific household income deciles.
- Weight: positive original `gwght`, without population-size or equal-country
  reweighting and without imputing missing values.

These outcomes measure different attitudes. They are not relabeled as direct ZSM
measures. The binary distrust outcome uses the same linear-model framework as
the WVS analysis, with results in probability units.

SWIID 9.92 Gini and absolute redistribution are linked to each actual survey year.
GDP is World Bank NY.GDP.PCAP.PP.KD, constant 2021 PPP international dollars,
retrieved from its Our World in Data mirror. The direct World Bank API was
unavailable at retrieval. The cached values, source URL and metadata are in
`Results/Data`; no years are backfilled. Portugal has no usable EVS income data.
Azerbaijan lacks survey-year SWIID Gini; six further income-eligible countries
lack absolute redistribution.

## Statistical design

Each country receives a survey-weighted income RCS model with knots 1, 4, 6, 8.
Controls match WVS6: age and age squared, sex, three-level education, continuous
left-right ideology, six-category marital status and eight-category employment.
The shared policy allows at most two entirely unmeasured control domains to be
omitted within the affected country, with complete cases on the remaining
variables. All EVS countries have observations in all control domains. Country
models require 100 respondents and eight observed income deciles.

Income gradients are OLS slopes through the RCS predictions at all integer income
positions in 1-10, 1-5 or 6-10. Stage-one uncertainty uses HC1. Each distributional
indicator separately predicts these gradients in REML random-effects
meta-regression, controlling centered log GDP and its square. Country weights are
the inverse of sampling variance plus REML residual heterogeneity. Inference uses
modified Knapp-Hartung intervals and t(K-4). Moderator coefficients are per five
Gini points. SWIID uncertainty is not propagated, matching the WVS6 procedure.

The results retain 18 primary tests (3 outcomes x 2 indicators x 3 income ranges),
both BH q values across all 18 and the six tests within each outcome, paired
between-band tests preserving first-stage covariance, and leave-one-country-out
diagnostics. Separate pooled country-fixed-effect RCS interaction models are
also supplied. Their contrasts compare +1 with -1 country-level SD and use OLS
slopes through integer RCS predictions; they are not the two-stage estimator.

Before fitting EVS, the script reproduces all six saved WVS6 country-gradient
meta-regressions with the same estimation functions. See `Results/validation.json`.

## Outputs

- `Results/analysis_summary.md`: complete result summary and methods.
- `Results/country_meta_regressions.csv`: all primary estimates, intervals, p and q.
- `Results/country_control_coefficients.csv`: every first-stage control coefficient.
- `Results/country_meta_coefficients.csv`: all second-stage coefficients.
- `Results/country_control_coverage.csv`: country eligibility and omitted controls.
- `Results/leave_one_country_out.csv`: country-influence diagnostics.
- `Figures/evs_distributional_moderation`: 3 x 2 coefficient summary, 95% intervals.
- `Figures/evs_country_gradients_E039`, `C002_01`, `A165`: GDP-adjusted country
  scatterplots and REML regression lines with 95% intervals, following WVS6.
- `Figures/evs_pooled_conditional_curves`: separate pooled RCS profiles relative
  to decile 1 at distributional-context mean +/- 1 SD, 95% contrast intervals.

Plots are saved as PNG and vector PDF. Full coding and source metadata are in
`Results/Data/provenance.json`.
