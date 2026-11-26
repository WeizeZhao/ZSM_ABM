# ZAF influence check

Run `analyze_zaf_influence.py` with the project's Python environment. The project
path and country code are set at the top. It reads the existing country RCS
gradients and reestimates the second-stage regressions, including heterogeneity,
with and without ZAF. All remaining countries and first-stage estimates stay
unchanged. No manuscript, primary result, or primary figure is overwritten.

Dependencies are the existing `analyze_fairness.py`, `_common.py`, and
`Robustness/gini_gradient_sensitivity/analyze_gini_robustness.py`. Original
Table 5 estimates and all 54 prior sensitivity estimates are checked against
their saved outputs before the results are exported.

`Results/zaf_influence_report.md` explains the findings.
`table5_with_without_zaf.csv` contains the six original meta-regressions in both
samples. `previous_specifications_with_without_zaf.csv` repeats every prior
Gini specification in both samples. `country_diagnostics.csv` contains all
countries' leverage, weights, and conditional standardized residuals.
`input_country_gradients.csv` preserves the original country estimates, and
`design.json` records the input checksum and analysis details.
