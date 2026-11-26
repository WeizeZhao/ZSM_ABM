# Psychological and economic moderators of income and wealth zero-sum belief

The outcome is `wealth_0s_2statement`, oriented toward stronger zero-sum belief
and standardized as in the preceding Chinoy income-nonlinearity analysis.
Questionnaire Q160 contrasts wealth creation with acquiring wealth from others:
https://socialeconomicslab.org/zero_sum_political_divides_q/.
No manuscript or raw-data changes are made.

## Reproduction

Run, in order, from Spyder or Python:

1. `analyze_wealth_moderators.py`
2. `check_focused_models.py`
3. `check_author_index.py`
4. `visualize_wealth_moderators.py`

Dependencies: numpy, pandas, scipy, matplotlib. The scripts import the existing
parent `analyze_income_nonlinearity.py` for the unchanged sample definitions,
income rank, spline, QR/HC3 calculations and state-cluster CR1 covariance.
The fallback helper path is explicit for runs from an independent staging
directory. Raw data remain at the existing project dataset path.

## Model and scope

Initial eligible survey N=20,352. The baseline complete wealth-item model has
N=11,627. Each moderator uses complete cases for its own required fields.
Controls: age and age squared; categorical gender, education, race, US-born
status, party identification, survey batch and state. Income is the original
source sample's frozen mid-CDF rank, scaled 1-10. RCS knots are 1,4,6,8.
There are no supplied survey weights. A main moderator effect is included,
unless already absorbed by the categorical/age controls. All three income
spline terms interact with the moderator. HC3 is primary; state-cluster CR1
is supplied throughout.

Binary contrasts use 0 versus 1. Continuous/ordinal contrasts use eligible
wealth-sample mean +/-SD, bounded to observed range and held fixed across
robustness samples. Direct gradient contrasts use regression slopes through
the integer fitted values in 1-10, 1-5 or 6-10. Curves use the same reference
distribution of nuisance controls; shaded intervals are pointwise, not
simultaneous. Income-rank endpoint gradients include the same small linear-tail
extrapolation used by the preceding analyses, whereas plots show only support.

Twenty initial candidates were fixed in `protocol.md`. The primary joint
interaction family contains 20 tests; nonlinear interactions another 20;
regional differences one family of 60; bend contrasts another 20, separately
for HC3 and clustered inference. After that screen, the authors' existing
three-item effort/opportunity index was checked. The expanded primary family
therefore contains 21 joint tests and 63 regional contrasts, retaining all
original candidates, including demographic diagnostics. Its adjusted values
are in `expanded_moderator_tests.csv`. Do not use the narrower follow-up
families as replacements for this expanded screen.

The user subsequently prioritized psychological/economic variables. Demographic
results remain in the audit; the focused forest excludes age, gender and
education as focal moderators while retaining them as model controls.

## Main psychological/economic result

The most consistent substantive candidate is an effort/opportunity composite
using the exact three input variables in the authors' `luck_effort` PCA:

- `chance_success`: everyone can succeed economically;
- `effort_past`: whether one's effort has paid off;
- `success_control = 6-success_nocontrol`: success is under individual control.

All three are oriented toward greater efficacy/opportunity. A PCA is fitted
without reference to the outcome. Positive loadings are .662, .653 and .370;
PC1 explains 47.6% of standardized input variance. This check was added after
the original screen, not preregistered. The authors' construction is in
`datasets/Chinoy2026/code/00_make_analysis_data.R`, `index_definitions`.

N=11,603. At -1SD the full income gradient is +.01662 SD per rank (95% CI
[.00621,.02704]); at +1SD it is -.01299 ([-.02492,-.00106]). Their difference
is -.02961 ([-.04409,-.01513]), p=.0000614, q=.00387 across the expanded 63
regional contrasts. The joint interaction p=.001084, q=.01638 across 21
moderators. With state clustering, the full-gradient difference has p=.000621,
q=.03914; the joint interaction has p=.004672, q=.04906.

The two segment differences are -.04713 (income 1-5) and -.04202 (6-10).
Their difference is not established (p=.8575). Thus, this supports moderation
of the overall gradient, not a preferential effect confined to lower income
or a demonstrated change in nonlinear curvature (nonlinear-block p=.274).
Conditioning on the index changes the income association from the marginal
baseline curve; these are conditional observational comparisons, not effects
of changing beliefs or income.

The full-gradient difference remains negative with added marriage, employment
and children controls (p=.000068), three knots (p=.000159), ordinal income
spacing (p=.000187), and HQ1 quality restriction (p=.003526). The latter has
q=.0952 in its 27-contrast follow-up family and joint-interaction p=.0337,
q=.2703. Not all quality-screened tests survive their family correction.

Additional conditional checks add categorical economic ideology and its own
income interaction: the index's full-gradient contrast remains -.03013,
p=.000101 (state-cluster p=.001377). Adding categorical current subjective
income and its income interaction gives -.03358, p=.0000154 (state-cluster
p=.000103). These are post-screen conditional associations, not mediator or
causal-effect estimates.

Important measurement qualification: standardized alpha is only .429. These
heterogeneous indicators form an economic-belief composite, not a validated
unidimensional self-efficacy or economic-security scale. Financial satisfaction
and direct liquid-buffer measures are absent from the supplied replication
file. The result does not establish the safety-threshold mechanism causally.

## Other candidates

Realized effort returns and perceived opportunity separately imply more
negative full income gradients (differences -.02289 and -.02141), with nominal
p=.00510 and .00431. Their expanded joint-interaction q=.0930 and regional
q=.0803; these are weaker than the composite. Simultaneous agency controls
attenuate individual relations. Subjective relative income, experienced
mobility and economic ideology also have nominal interactions, without clear
expanded-family significance. Poverty persistence, job-seeking unemployment,
government trust and interpersonal trust do not yield clear moderation.

Categorical external-control coding produces a joint interaction (HC3
p=.001005; three-candidate q=.003016), but it is not a monotonic gradient in
external control. The full income slope is most negative at response levels
1 and 5 and nearly flat at 3. The highest-minus-lowest slope contrast is
not established, and HQ1 yields HC3 joint p=.0566. These are explicit
post-screen categorical sensitivities, not a stronger replacement for the
original continuous screen.

## Relation to the original paper and previous project analyses

The original paper already constructs the effort/luck composite and analyzes
historical mobility and demographic correlates of zero-sum thinking. Their
mere associations are not new findings. Its source code also contains income
interactions when redistribution preferences are the outcome, and flexible
age-by-income controls. Those are different estimands from the present
wealth-ZSM outcome with income-by-belief interactions. Searches of the local
replication scripts did not locate this same RCS moderation analysis.
Earlier project files already examined effort-return and mobility interactions
with categorical income; the present individual-item checks are refinements.
The added result is the composite's conditional income gradient in the
wealth-specific measure, within the same previously explored database.

## Files and validation

- `Figures/psychological_economic_moderators.*`: focused forest, with all
  displayed regional tests judged against the expanded family.
- `Figures/effort_opportunity_moderation.*`: index-conditioned curves and
  income gradients at +/-SD.
- `Figures/economic_belief_and_trust_curves.*`: six fixed single-variable
  comparisons, including null results.
- `Results/moderator_tests.csv` and `moderator_summary.csv`: complete initial
  screen and preselected robustness models.
- `Results/expanded_moderator_tests.csv`: retains the initial screen and adds
  the author-based composite with expanded multiplicity adjustment.
- `Results/author_index_*`: all index estimates, loadings, scales, overlap,
  coefficients, robustness results and measurement audit.
- `Results/categorical_agency_*`: categorical checks for all three beliefs.
- `Results/age_robustness_*`: earlier demographic diagnostic retained for audit.
- `Results/source_audit.json` and `validation.json`: provenance and checks.

Original raw hashes and preceding results are preserved. Checks include QR
agreement, direct prediction-gradient identities, valid moderator bounds,
overlap counts in all eight income categories, coefficient availability,
independent contrast/FDR reproduction and 11/11 statistical-fallacy review.
