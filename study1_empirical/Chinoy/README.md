# Chinoy survey: income-ZSM nonlinearity verification

Run `analyze_income_nonlinearity.py`, then `visualize_income_nonlinearity.py`.
Both scripts can be run directly in Spyder. Dependencies: numpy, pandas, scipy,
matplotlib. No statsmodels, patsy, R or pyarrow dependency is required.
The raw Stata file and prior analyses are unchanged.

## Source and measurement

Source paper: Chinoy, Nunn, Sequeira and Stantcheva (2026), American Economic
Review, https://doi.org/10.1257/aer.20240692.
The authors' survey was conducted in seven batches in 2020-2023. Their raw
replication file has 34,835 rows; the authors' baseline eligibility rules retain
20,352. Each eligible response ID is unique. The seven batches are not treated
as observations of a respondent panel. No survey-weight field is supplied.

The questionnaire records eight intervals of self-reported pretax household
income: below $15,000; $15,000-24,999; $25,000-39,999; $40,000-54,999;
$55,000-74,999; $75,000-99,999; $100,000-149,999; and $150,000 or more.
Stored values are category representatives, not exact dollar income.
The primary analysis converts them to the eligible sample's unweighted mid-CDF
rank, scaled 1-10. This scale is held fixed across models and is not a national
population decile measure.

The four outcomes, each standardized once in the eligible source sample, are:

- `pca4`: first PC of ethnic_0s, trade_0s, citizen_0s and income_0s, oriented
  positively on all four. This combines economic judgments about ethnic,
  national/citizenship, international-trade and income groups.
- `income_item`: income_0s, whether gains of one income class come at others'
  expense (1-5).
- `wvs_item`: 11 minus wvs_0s, the WVS-style wealth-can-grow item (1-10).
- `wealth_item`: wealth_0s_2statement, the four-category forced choice between
  wealth creation and acquiring wealth at others' expense (1-4). Its coding
  direction is verified against Questionnaire Q160 and the authors' source code.

Primary questionnaire: https://socialeconomicslab.org/zero_sum_political_divides_q/
(Q4 for income and Q160 for wealth; statements 1 and 2 are positive-sum and
zero-sum respectively). Alternative formulations are discussed in Appendix E:
https://socialeconomicslab.org/zero_sum_political_divides_oa/.
Different questions were fielded in different batches. Available-case primary
samples therefore differ; the common-sample analysis fixes all four to N=8,787.

## Analysis

Four-knot restricted cubic splines at ranks 1,4,6,8. Controls: age, age squared,
gender, education, race, US-born status, party identification, survey batch and
state. The categorical variables retain valid other-response categories.
Use complete cases for required variables; remove singleton nuisance cells
iteratively before estimation. Main covariance is HC3 with residual t/F
references. State-cluster CR1 intervals and tests are supplied separately.

Each segment gradient is the OLS slope through the five integer-rank fitted
values at 1-5 or 6-10. Their difference is computed with its full covariance,
not inferred from separate significance levels. Four nonlinear tests form one
BH/Holm family and four segment contrasts another, within each specification
and covariance. The PCA measurement/scaling step is held fixed for inference.

Sensitivity specifications are fully retained: no party control; common sample;
authors' HQ1 attention/response-quality restriction; three knots 1,5.5,10; and
ordinal income spacing, with knots mapped from original categories 1,3,5,8.
The earlier October 2026 findings were inspected before this verification;
this is an exploratory verification, not a new preregistered replication.

## Findings

| Outcome | N | Nonlinear p | BH q | Lower gradient | Upper gradient | Upper-minus-lower p |
|---|---:|---:|---:|---:|---:|---:|
| Four-item PCA | 20,271 | .001003 | .002006 | -.034680 | +.007198 | .000206 |
| Income-class item | 20,321 | .086010 | .099182 | -.034172 | -.009966 | .032600 |
| WVS-style item | 8,805 | .099182 | .099182 | -.012051 | -.050837 | .031967 |
| Two-statement wealth item | 11,627 | .000307 | .001229 | +.009254 | -.049642 | .000085 |

All gradients are outcome SD per income-rank unit. The two-statement wealth
item most closely matches the weak-lower/stronger-upper negative pattern.
Its upper-minus-lower difference is -.058895 SD, 95% CI [-.088266,-.029524],
BH q=.000341. With state clustering this contrast has p=.000757 (q=.003028).
Its fitted shallow peak is around rank 3-4; the lower segment's positive slope
itself is not established (95% CI [-.011902,.030410]). The robust finding is a
difference in segment slopes, not a separately established increase at low income.

That direction survives no-party, common-sample, HQ1, three-knot and ordinal-
spacing checks. On the common sample, the HC3 segment contrast has p=.00504
(q=.02014). The common-sample state-cluster contrast has p=.01528, q=.06112;
not every sensitivity survives four-test adjustment.

The WVS-style item has the same segment direction, but state-cluster p=.07329.
The PCA is nonlinear in another direction: decline at low ranks followed by
flattening/slight rebound. The income-class item's negative association also
flattens at higher ranks. These are not uniform replications of the same shape.
Do not relabel a significant joint curvature test as support for a prescribed
shape or replace the four-item index by the favorable single item without
reporting the other outcomes.

## Output and checks

`Figures/chinoy_income_nonlinearity.png` and `.pdf` show all four outcomes,
RCS confidence bands, and adjusted category means from separate saturated
income-category fits with the same sample and controls. Bands are pointwise
95% intervals. Only supported ranks are drawn; integer-gradient calculations
use linear tails to rank endpoints 1 and 10, as in the preceding TZSM analyses.

`Results/summary.csv` supplies every specification and covariance. `tests.csv`,
`coefficients.csv`, `curve_predictions.csv`, `adjusted_category_points.csv`,
`sample_coverage.csv`, `outcome_scales.csv`, `pca_loadings.csv`,
`income_coverage_by_batch.csv` and `audit.json` retain the full verification.
Checks include QR agreement, 72 prediction-gradient identities, unchanged raw
hash and unique response IDs. No respondent-level records are exported.
All 11 statistical fallacy patterns were reviewed; relevant limitations are
measurement/selection differences, prior exploration, multiple testing and
the absence of causal identification of a security-threshold mechanism.
