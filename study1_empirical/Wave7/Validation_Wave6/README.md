# WVS6 validation of the two WVS7 candidates

Run `analyze.py` directly in Spyder or Python. Dependencies: numpy, pandas, scipy.
The script reads the original Wave6 file and the prepared Study 1 cache; it does
not alter either input or any manuscript. All code is self-contained.

**Directly available:** WVS7 Q34 maps to WVS6 V46, job priority for native workers
when jobs are scarce. **Unavailable:** Q128, immigration increases unemployment,
has no matching standard Wave6 question. It is not replaced with a different
item and receives no artificial validation result.

The criterion is `11−V101`, economic ZSM on the 1–10 scale. The candidate is
`3−V46`: disagree=0, neither=1, agree=2. Record linkage verifies respondent IDs,
income, original survey weights and the ZSM item against the original Wave6 file.

The analysis reports:

- Original-weight Pearson correlations on all available pairs and on the
  controlled model sample, plus a weighted within-country correlation.
- Three country-fixed-effects regressions on an identical complete sample:
  country intercepts alone; then income RCS; then all common Study 1 controls.
- Common controls: age/age squared, sex, education, continuous ideology,
  categorical marital and employment status. Income knots are `[1,4,6,8]`.
  At most two wholly unavailable control domains may be omitted per country,
  following the main Study 1 sample rule. All observed required items must be
  complete. Countries require N>=100 and at least eight income categories.
- CR1 country-clustered covariance with t(K−1) inference; partial correlations
  and incremental within-country R2. An independent weighted
  Frisch–Waugh–Lovell reconstruction checks each adjusted coefficient.
- A matched three-model sensitivity sample requiring observed immigrant status
  (V245), with immigrant status added in the final model. Countries without the
  item are excluded from this sensitivity sample, not assigned unit values.
- A fully adjusted categorical model, avoiding an imposed linear trend across
  disagree/neither/agree. All three pairwise contrasts and the two-dummy joint
  test are reported.
- Country-specific fully controlled coefficients with HC1 covariance and an
  intercept-only REML summary using modified Knapp–Hartung t(K−1) inference.

All outputs are in `Results`, including `analysis_summary.md`,
`regression_results.csv`, `categorical_contrasts.csv`, `country_associations.csv`,
`correlations.json`, country coverage and validation. These are association
checks of convergence, not evidence that the items are interchangeable or that
one belief causes the other.

Question definitions:
[WVS6 codebook, V46 and V101](https://brazilianpoliticalsciencereview.org/wp-content/uploads/2020/09/F00007761-WV6_Codebook_v20180912.x27313.pdf).
