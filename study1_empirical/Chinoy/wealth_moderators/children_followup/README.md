# Children and the income-wealth-ZSM curve

This focused follow-up was requested after inspecting the children row in the
earlier moderator forest. That inspection and the earlier nominal p-values are
recorded in `protocol.md`. The previous moderator screen and manuscript remain
unchanged. This is a targeted observational follow-up, not a new independent
confirmatory sample.

## Reproduction

Run `analyze_children.py`, then `visualize_children.py` directly in Spyder or
Python. Dependencies: numpy, pandas, scipy, matplotlib. The scripts import the
unchanged parent `analyze_wealth_moderators.py`, which imports the preceding
Chinoy income analysis. The raw Stata file is read only.

Eligibility, outcome scaling, frozen income rank and the baseline controls
match the preceding wealth-item analysis. The outcome is the standardized
two-statement wealth zero-sum item. Income is the original eligible survey's
mid-CDF rank on 1-10. The baseline uses RCS knots1,4,6,8; age and age squared;
categorical gender, education, race, US-born status, party, survey batch and
state. No survey-weight variable is supplied.

The child question asks how many children the respondent has. It provides no
child age, co-residence, financial-dependency or childcare-expenditure data.
Raw code11 means10-or-more and is mapped to10. The focused primary contrast
is zero versus two children; the original contrast, zero versus2.8700343, is
also reproduced exactly. Comparisons among parents use one versus three.

## Why the age-by-income controls matter

Child count correlates with age (r=.304 in wealth-item respondents). The earlier
screen also found that age moderates the income curve. Controlling age main
effects therefore does not allow for age-related differences in income slopes.
The focused specification retains the baseline controls, adds categorical
marriage and employment, and includes each income-spline term interacted with
age and age squared. It was specified before fitting this follow-up.

Predictions average over the same within-model covariate distribution for every
child count. Nuisance income-by-age and income-by-family interactions are
updated consistently at each income value before averaging. They are not held
at a constant product term. HC3 is primary; state-cluster CR1 with G-1 degrees
of freedom is supplied for every model. All tests are two-sided.

## Main results

N=11,627. In the continuous count model with age-by-income controls:

| Quantity | Estimate | 95% CI | p |
|---|---:|---|---:|
| Income1-5 gradient, no children | -.01499 | [-.04303,.01304] | .295 |
| Income1-5 gradient, two children | +.03095 | [.00558,.05631] | .0168 |
| Lower-income difference, two minus zero | +.04594 | [.01727,.07461] | .00169 |
| Upper-income difference, two minus zero | -.01432 | [-.04722,.01859] | .394 |
| Upper-minus-lower difference in moderation | -.06026 | [-.10484,-.01568] | .00807 |

The lower-income difference has state-cluster p=.00131. Within the explicitly
defined14-specification lower-income sensitivity family, BH q=.00588 for HC3
and .00410 for clustering. These do not replace the older broad moderator
screen's q-values. The direct upper-minus-lower test supports a stronger
lower-income difference, independently of whether separate intervals cross0.

The positive lower-income difference indicates a less negative or more positive
association. It is not simply a flatter curve: the two-child low-income slope
is positive. The better description is stronger nonmonotonicity, with income
not associated with lower zero-sum belief in the lower segment among parents.

## Parenthood versus the number of children

A model with separate groups0,1,2,3+ and the same controls gives:

| Child group | Income1-5 gradient | Income6-10 gradient |
|---|---:|---:|
| 0 | -.03094 | -.02668 |
| 1 | +.04715 | -.02884 |
| 2 | +.06915 | -.05259 |
| 3+ | +.04545 | -.06817 |

The lower-income contrast between2 and0 is +.10009, CI[.03760,.16258],
p=.001695, BH q=.02034 within the12 grouped regional contrasts. The contrast
between3+ and0 is +.07639, p=.01197, q=.07180. Differences between2 and1 or
between3+ and1 are not clear (p=.583 and .965).

Separating any parenthood from additional children gives an income1-5
parenthood contrast (one versus zero) of +.07958, CI[.02542,.13374], p=.00398.
The additional-count contrast (three versus one) is +.00922,
CI[-.03442,.05287], p=.679. Among parents only (N=7,346), the one-versus-three
contrast is likewise small and uncertain (+.01018, p=.652).
Thus, the data support a parenthood-related distinction more clearly than a
monotonic increase with number of children. Child count alone does not establish
dependency pressure or its causal contribution to zero-sum belief.

## Robustness and boundaries

Lower-income contrasts remain positive with flexible age RCS-by-income
controls (p=.00174), family-by-income interactions (p=.00156), counts capped
at3 (p=.000814), ordinal income spacing (p=.00219), HQ1 quality restriction
(p=.0183), and a direct linear model in observed lower-half income positions
(p=.00252). The age25-54 sample gives p=.00802. Within its parents-only subset,
the additional-count contrast remains uncertain (p=.338).

Sensitivity is not uniform: three income knots yield p=.0461 (focused q=.0646),
and a piecewise-linear income model yields p=.0617. The continuous-count
baseline reproduces the original p=.05472; marriage/employment main effects
alone reproduce p=.03595. Every specification is retained.

An economic-needs explanation is compatible with the parenthood pattern,
but needs, dependency costs, fertility preferences and perceived security are
not directly measured here. These results concern cross-sectional income
associations, not the consequences of an income increase or having a child.

## Files

- `Figures/children_income_wealth_zsm.*`: continuous counts, separate count
  groups, gradients and parenthood/additional-count decomposition.
- `Figures/children_robustness.*`: all fourteen continuous-count specifications.
  Filled points indicate the focused-family BH q<.05, not the previous broad
  moderator screen's correction.
- `Results/children_tests.csv` and `children_summary.csv`: all contrasts,
  HC3 and state-cluster inference, including direct regional comparisons.
- `Results/coefficients.csv`, `curve_predictions.csv`, `sample_coverage.csv`,
  `income_children_cells.csv`, `audit.json` and `validation.json`: complete
  model, coverage and reproducibility records.

Plots show supported income positions; segment gradients use the same five
integer fitted values as the preceding analyses. The lower-half-only linear
model reports no high-income extrapolation. Confidence intervals are pointwise.
