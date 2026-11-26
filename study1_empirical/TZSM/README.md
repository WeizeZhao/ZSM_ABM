# TZSM: independent exploratory evidence for the income-ZSM study

Source data: `D:/zerosumABM_paper/codes/datasets/TZSM`, the public replication files for
Andrews Fearon and Goetz (2024), *The Zero-Sum Mindset*.

- Publication: https://doi.org/10.1037/pspa0000404
- Public data: https://osf.io/rwnma/
- Annotated author analyses: https://rpubs.com/andrewsfearon
- Competitive-orientation scale: https://pmc.ncbi.nlm.nih.gov/articles/PMC5972296/

The publication year is 2024; the data were not all collected in 2024. The two main
longitudinal datasets include observations from before and during the onset of COVID-19.

## Run in Spyder

1. Open and run `analyze.py`. Change `DATA_DIR` at the top only if the raw data move.
2. Open and run `visualize.py`.

Dependencies: Python, numpy, pandas, scipy and matplotlib. The scripts do not require
numba, pyarrow, statsmodels or patsy. Outputs are always located relative to the scripts.
Both scripts can be run independently of the current working directory.

`Results/report.md` provides the interpretation. `tests.csv` retains every hypothesis
contrast and its family-level Benjamini-Hochberg q-value; `coefficients.csv` retains the
control coefficients. This folder is an exploratory supplement; it does not replace the
WVS analyses or edit the manuscript.

## Analysis conventions

- Direct economic ZSM is the complete-case mean of three items, checked against the
  authors' mean variable. General ZSM is a separate outcome.
- Income position is the within-sample weighted mid-distribution rank scaled to 1-10,
  not the original WVS self-placement category. The gradient comparison uses the fitted
  curve at positions 1-5 and 6-10. Equal category spacing and log-dollar midpoints are
  separately labeled sensitivities, not substituted for the rank model.
- RCS knots: 1,4,6,8. The three-knot sensitivity uses 1,5.5,10. The log-income sensitivity
  sets knots at the observed 5th,35th,65th,95th percentiles without inspecting outcomes.
- s13 uses the supplied weights, normalized to mean one. Other samples have unit weights.
- Controls are age/age squared, sex, education, race and ideology where supplied.
  Grouped age in s13 and s10 is categorical. Experimental condition is included where
  present. Education, race, sex and ideology are categorical.
- Continuous moderators enter with all three RCS interactions; slopes are compared
  directly at -1 and +1 weighted SD. These are conditional predictions, not a median split.
- Inference uses WLS/OLS with HC3 robust covariance and residual t/F reference distributions.
  Curves show pointwise 95% confidence intervals for adjusted mean ZSM.
- Predictions are drawn only over observed rank support. Endpoint gradients include the
  short linear-tail extension to ranks 1 and 10. Gradients are OLS slopes through fitted
  integer-rank predictions, not a difference between endpoints.

## Figure captions

**economic_income_curves.** Adjusted income-ZSM curves for three independent samples.
Red denotes the three-item economic scale; blue denotes general ZSM. Shading shows
pointwise 95% HC3 intervals. Sample A controls age/age squared, sex, education, race and
ideology; sample B uses grouped age and the supplied survey weights; sample C controls
age/age squared, sex and education. Economic-model analytic sample sizes are displayed;
general-ZSM sample C has N=242 rather than 243. P-values are raw joint nonlinearity tests;
the corresponding family q-values are provided in the test ledger.

**competition_orientation_moderation.** Four competitive orientations in the s13 sample,
N=2,160. Each panel is a separate weighted RCS-interaction model with the same controls.
Higher and lower levels are +1 and -1 SD of the named orientation. The anxiety scale
measures anxiety-driven avoidance of competitive situations; it is not a direct measure
of household economic insecurity. The plots do not establish the direction of influence.

**context_moderator_summary.** Differences between income gradients at +1 and -1 SD of
nine moderators, across the full, lower and upper income-position ranges. Red outcomes
are economic ZSM; blue outcomes are general ZSM. Error bars are 95% HC3 intervals.
Filled markers indicate q<.05 among 45 context-moderation tests. Household size and number
of earners are entered separately here; mutual-adjustment results are retained in tables.

**longitudinal_income_zsm.** A-B show unadjusted paired-sample means and normal-approximation
95% intervals by reported income change. Sample A (s1b) has 353 paired observations;
sample B (s2) has 335. The colored groups are formed by observed changes, not random
assignment. C reports the income-change association with follow-up ZSM, controlling
baseline ZSM, baseline income and demographics. Analytic N is 353 for A, 350 for its
attrition-weighted sensitivity and 320 for B. D compares income-history groups while
controlling current income RCS, baseline ZSM and demographics; unchanged income is the
reference. Error bars in C-D are 95% HC3 intervals. These are observational associations.

## Audit and scope

The exploration covers measurement validity, income-curve shape, psychological moderators
and two-wave associations. The 43-country student data have no respondent income in the
supplied file and therefore cannot estimate country-specific income gradients. No new
country-redistribution test is asserted. Financial satisfaction and direct household
deprivation are not supplied in the analyzed files.

Additional checks performed after the first exploratory pass are identified in the report:
the remaining two competitive-orientation dimensions, robustness controls, monetary-income
and pooled-sample specifications. They are not presented as preregistered hypotheses.
