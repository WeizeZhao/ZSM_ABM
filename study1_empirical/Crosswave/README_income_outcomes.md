# Income profiles of ZSM and satisfaction

Run `analyze_income_outcomes.py`, then `analyze_income_shape.py` and
`visualize_income_combined.py` for the manuscript's five-panel figure.
The input is the audited WVS3/5/6 cache, joined by wave/country/source-record order
to A170 life satisfaction from the same harmonized time-series file. Financial
satisfaction is C006, and ZSM is reversed E041. All are measured on 1-10 scales.

The main comparison uses identical respondents across all three outcomes. Original
survey weights, full age/sex/education/marital/employment/ideology controls, and the
exclusion of CHN/JOR/SGP apply to every wave and the pooled model. Income RCS knots
are 1,4,6,8. Pooled models include country-by-wave intercepts and country-clustered
CR1 covariance. These repeated cross-sections do not identify individual income
changes. Outcome-specific samples, common-country samples and a pooled equal-country
alternative are retained with explicit labels.

The five-panel output includes pointwise 95% paired country-bootstrap intervals.
The lower panels compare normalized profiles and relative nonlinear income fit;
these are shape comparisons, not mediation tests. Model covariances, contrasts,
joint tests, sample counts and source alignment audits are saved in Income_outcomes.
