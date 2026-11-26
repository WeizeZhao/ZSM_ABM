# Quadratic log-GDP adjustment

This exploratory sensitivity analysis adds a squared log-GDP term to the
country-gradient regressions. It preserves the existing countries, first-stage
gradients, individual controls, redistribution cutpoint and uncertainty methods.
It does not update the manuscript or primary Table 5.

The added specification is:

    country slope = intercept + redistribution + g + g squared + error

where g is log(real PPP GDP per capita) centered at its equal-country mean.
This is the square of centered log GDP, not log(GDP squared) or raw GDP squared.
Centering changes the intercept/linear-term parameterization, not the
redistribution coefficient or fitted quadratic adjustment.

## Original RCS gradients, full individual controls, REML + modified KH

All rows use 33 countries and 41,053 respondents. The two additional controls
are centered log GDP and its square; residual degrees of freedom are 29.

| Redistribution predictor | Income 1-5 estimate | 95% CI | Lower-range p | Upper-range p |
|---|---:|---|---:|---:|
| Absolute, per 5 Gini points | -0.05067 | [-0.10508, 0.00374] | .06677 | .29528 |
| Relative, per 10 percentage points | -0.05204 | [-0.10506, 0.00099] | .05416 | .30078 |
| Existing high versus low groups | -0.15337 | [-0.27479, -0.03195] | .01509 | .58020 |

The grouped predictor is high redistribution >9.6 versus low <=9.6, using the
existing forest cutpoint (16 high versus 17 low countries). With only linear
log GDP, its lower-range estimate was -0.13691, p=.03338.

In the grouped lower-range model, the log-GDP-squared coefficient has p=.04437.
The direct difference between lower- and upper-range redistribution coefficients
is -0.11322, 95% CI [-0.32359, 0.09716], p=.28008. The grouped lower-range
redistribution result has q=.07762 after BH correction across the expanded
324-test sensitivity grid. It is nominal evidence for a group difference, not
evidence that the two income ranges have statistically different effects.

## Complete grid and reproduction

The quadratic term is added to every existing combination of three individual
control sets, three redistribution codings, two gradient estimators and two
country-level methods: 36 new specifications, 108 new coefficients and 36
new direct band comparisons. No alternative is selected using its p value.

Eleven of the 36 new lower-income tests have nominal p<.05; no upper-income test
does. None of these lower-income tests has q<.05 across the full expanded grid.
The existing 72 specifications are retained alongside the new ones, producing
108 specifications and 324 focal coefficients in total.

The script reads previously saved first-stage results from:

    codes/study1_empirical/Robustness/redistribution_multiverse/Results

Run that package first if its inputs are absent. Then run `analyze.py` directly
in Spyder or Python. It requires NumPy, Pandas and SciPy. All adjustable settings
are at the top. Data and the primary manuscript remain unchanged.

Outputs:

- `Results/linear_quadratic_comparison.csv`: matched comparison of linear and
  quadratic log-GDP controls.
- `Results/quadratic_specifications.csv`: all 108 new estimates, intervals,
  p/q values and log-GDP-squared p values.
- `Results/quadratic_coefficients.csv`: every regression coefficient.
- `Results/expanded_all_specifications.csv`: all 324 focal coefficients.
- `Results/expanded_between_band_tests.csv`: all 108 paired band comparisons.
- `Results/design.json`, `validation.json`, `source_manifest.json`: design,
  numerical reproduction checks and source hashes.

Every corresponding linear-GDP estimate and standard error is reproduced
numerically before the quadratic results are saved. These country comparisons
estimate cross-sectional associations and do not establish causal effects.
