# Economic ZSM: separate item analyses

Run `analyze_economic_items.py`, then `visualize_economic_items.py` in Spyder or
Python. They use the existing parent `analyze.py` helper and the unmodified
`codes/datasets/TZSM/s13.csv` file. No additional statistical package is needed
beyond numpy, pandas, scipy and matplotlib.

All three primary models use the same 2,160 US respondents, original survey
weights, income coding and demographic/political controls as the preceding
`income_segments_2160` analysis. See `protocol.md` for the analysis specification
and `Results/audit.json` for data provenance and inference details.

The nonlinear joint tests have p-values 0.280, 0.556 and 0.122 for raw columns
`zsb_econ_1`, `zsb_econ_2` and `zsb_econ_3`. Their upper-minus-lower slope contrasts
have p-values 0.340, 0.487 and 0.347. All three point estimates indicate a steeper
negative association in the upper half, without a clearly established segment
difference. Three-test BH adjustments are included in the results.

The three items have similar fitted income shapes: pairwise nonlinear-shape
tests yield p-values 0.886, 0.812 and 0.652. Their average exactly reproduces the
original index curve. Sensitivity analyses are retained, including unweighted
models whose segment contrasts reverse direction. Results therefore depend on
the weighting specification; no sensitivity is selected for significance.

Figure: each panel shows one weighted item curve and a pointwise 95% interval
at the same survey-weighted reference distribution of controls. Rank 1-10 is
the previously used within-sample weighted mid-CDF scale, not ten raw dollar
income brackets. Linear tails include slight extrapolation beyond the observed
mid-rank support; `within_support` flags these points in the prediction file.

The source paper (Andrews Fearon and Goetz, 2024, Table 3,
https://doi.org/10.1037/pspa0000404) identifies three economic statements about
wealth gains, wealth losses and wealth concentration. The downloaded CSV and
code do not explicitly document their mapping to the three numbered columns;
the figure and result tables retain the original column numbers without
assigning an unverified wording order.

This is an exploratory item decomposition after inspecting the composite. It
does not replace the original three-item index or change the manuscript.
