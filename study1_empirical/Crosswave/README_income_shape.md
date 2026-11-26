# Comparing income-profile shapes

`analyze_income_shape.py` jointly estimates the three outcome equations on identical
complete cases with original survey weights and full controls, excluding CHN/JOR/SGP.
It verifies every raw coefficient and covariance diagonal block against
`analyze_income_outcomes.py`. Income RCS knots are 1,4,6,8; country-by-wave intercepts
and country-clustered cross-equation covariance preserve the paired design.

The proportionality test permits a free scale/sign multiplier across the three
income coefficients. It has two restrictions; the two ZSM-satisfaction comparisons
receive within-cohort Holm correction. Additional standardized-coefficient tests,
derivative tests and all sensitivity designs remain available in the CSVs.

Relative nonlinearity is (SSE_linear-SSE_spline)/(SSE_controls-SSE_spline). It is a
fraction of the incremental income fit, not total outcome variance or absolute
curvature. Normalized profiles are divided by their own fitted-income-profile SD.
Satisfaction is reversed only for oriented shape comparisons. The maximum test
requires positive category-1 and negative category-10 derivatives, using the larger
one-sided p value. It does not by itself prove a globally single-peaked curve.

5,000 paired country draws preserve all outcomes and a country's waves together.
Stored joint-system NPZ files supply the confidence bands in
`visualize_income_combined.py`. Main figures are PDF, PNG and SVG. Source-year
composition differs across waves; vertical offsets are not interpreted as time trends.
