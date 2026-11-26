# MTurk versus US s13: analysis audit

`compare_samples.py` reads the existing parent `analyze.py` helper and raw TZSM
files. Run directly in Python or Spyder (numpy, pandas, scipy required).
Manuscripts, raw data and previous analysis outputs are unchanged.

The samples are separate recruitments: s1a is Sample A1, recruited through MTurk
in 2018 (821 original, 811 complete cases). s13 is Sample N, recruited through
i360 in partnership with Populace in 2023 (2,160 complete cases). Source:
Andrews Fearon and Goetz (2024), Appendix A, doi:10.1037/pspa0000404.
The latter survey provides weights calibrated to demographic and geographic
population characteristics; its unweighted version is the same 2,160 people.

Both analyses use the complete three-item economic-ZSM mean, four-knot income
RCS, HC3 covariance, and the same gradient definitions. The income scales have
13 versus 20 original categories. Their ranks describe positions within each
sample, not matched dollar incomes. Controls cover the same concepts, but
age is continuous plus quadratic in s1a and categorical in s13, and education
and political-orientation response categories differ across questionnaires.

The original unweighted s13 fit removes regression weights but intentionally
retains survey-weighted income ranks for a weight-only comparison. Recomputing
unweighted income ranks gives nonlinear p=.523 and upper-minus-lower p=.266,
compared with .429 and .271 when retaining the weighted ranks. Removing age
from both models (fixed original complete cases) does not erase their difference.

Direct comparisons of upper-minus-lower gradients give MTurk minus unweighted
s13 = -.294, 95% CI [-.476,-.112], p=.00154 when both use unweighted ranks.
MTurk versus the original weighted s13 gives -.163, 95% CI [-.373,.046], p=.126.
These are independent-sample asymptotic Wald comparisons, not causal estimates
of platform or survey-year effects. They are diagnostic follow-ups after
observing the sample differences, with all specifications retained.

The 2023 weighted survey should not be replaced by its unweighted sensitivity
because one version better matches a preferred hypothesis. The MTurk curve
supports the nonlinear pattern in that sample; the weighted survey identifies
an overall negative association with imprecisely estimated curvature.

See `Results/within_sample_specifications.csv`, `between_sample_tests.csv`,
`sample_descriptives.csv`, `income_rank_audit.csv` and `audit.json` for the full
checks. The analysis audit includes the statistical fallacy review.
