# TGH: economic gender zero-sum beliefs, items 1+3

This directory contains one analysis specification: the complete-case mean of
items 1 and 3, restricted cubic splines with status-quantile knots, and a common
reference-distribution weighted status gradient. Both the country-gradient REML
analysis and the pooled country-fixed-effects analysis are retained.

## Run

Install `numpy`, `pandas`, `scipy`, and `matplotlib` in the Python environment used
by Spyder. Run `analyze.py`, then `visualize.py`. No command-line arguments are
required. Settings are at the top of each script. `PAPER_ROOT` defaults to
`D:\zerosumABM_paper`; the `ZSM_PAPER_ROOT` environment variable can override it.

The analysis is self-contained: it does not import any other project analysis
script. The original data remain in
`codes/datasets/Towards Gender Harmony/Repo/DataBaseTGH.csv`.
Keep `Results/Data/country_context_2019.csv`, `context_sources.json`, and
`inference_history.csv` with the scripts. They supply the matched macro data,
their provenance, and the original inference-family information. All other
analysis tables and figures can be regenerated.

## Measurement and sample

- **Outcome:** unweighted mean requiring valid 0–5 responses to both items:
  1. More good jobs for women mean fewer good jobs for men.
  3. Women's economic gains translate into men's economic losses.
- **Predictor:** `Social_status`, the subjective 0–10 ladder describing money,
  education, and jobs. It is not household income.
- **Controls:** age and age squared; categorical gender, education, and marital
  status; tradition and equality political values; men's and women's expected
  family/career priorities; awareness of gender inequality. The two political
  values are not a left-right ideology measure. "I'm still studying" is a
  separate education category.
- **Respondent weighting:** unit weights; TGH supplies no survey weights.
  Countries need at least 100 complete respondents and eight observed status
  categories. Where a whole control domain is unavailable nationally, the
  sampling rule permits at most two absent domains, counting employment, which
  is absent throughout TGH. Other missing control responses are excluded.
- England, Wales, and Northern Ireland are combined as the United Kingdom.
- The eligible reference sample has **27,776 respondents in 57 countries or
  territories**. Gini analyses have **26,988 respondents in 55 countries**;
  redistribution analyses have **23,319 respondents in 42 countries**.

## Knots and the common gradient

First calculate each eligible country's status proportions. Their unweighted
country mean is one common reference distribution, saved in
`Results/Data/status_reference_distribution.csv`. Its 5th, 35th, 65th, and 95th
percentiles give knots **[3, 5, 7, 8]**. This step uses status values, not ZSM
values. It is completed before restricting to countries with each macro measure.

For each fitted curve, regress its predictions at integer status positions on
status, weighting positions by that same reference distribution. The resulting
weighted projection slope is the gradient. Compute it over status 0–10, 0–5,
and 6–10. The common weights are normalized within each band by the weighted
regression calculation. They do not change respondent regression weights and
are not an average of derivatives. Sparse positions remain in the analysis.

## Estimation

1. **Country-gradient analysis:** fit a separate controlled RCS regression in
   each country, removing only constant or linearly redundant control columns.
   Obtain all three reference-weighted gradients and HC1 sampling covariances.
   Regress each gradient on Gini or absolute redistribution separately using
   random-effects REML, controlling log GDP per capita, centered log GDP
   squared, and V-Dem women's political empowerment (`v2x_gender`). Report
   modified Knapp–Hartung intervals with `K−5` degrees of freedom, constraining
   the covariance scale to at least one. Effects are per five Gini points.
2. **Pooled analysis:** fit RCS terms interacted with the macro measure, log
   GDP, centered log GDP squared, and women's political empowerment, with
   country fixed intercepts and the individual controls. These models use
   common individual control coefficients. Use CR1 country-clustered covariance
   and `K−1` degrees of freedom. Report the three weighted slope contrasts per
   five Gini points and the three-term joint test for the moderator interaction.
3. **Pooled curve exports:** compute the pooled status curves at the macro measure's
   country-level mean minus/plus one standard deviation. Other macro covariates
   are at their centering values. Curves are expressed relative to status 5
   within each condition; the anchor does not equate absolute belief levels.

## Figures

The output follows the corresponding Study 1 country figures:

- **`country_status_zsm_forest`:** three columns for status 0–10, 0–5 and 6–10;
  the same country order, sorted by the full-range gradient. The top section
  reports all-country and GDP/Gini tercile and redistribution median-split
  REML summaries, with a separate horizontal scale. Each group summary controls
  national women's political empowerment. Within each grouping, all groups are
  evaluated at the same empowerment reference: the mean across all matched
  countries, identical to the centering value in the corresponding continuous
  regression. Groups retain separate empowerment coefficients and REML
  heterogeneity estimates. Intervals use modified Knapp–Hartung inference with
  `K−2` degrees of freedom. GDP is used for GDP grouping and for macro-data
  eligibility, but log GDP and its square are not covariates in the group
  summaries. The lower section reports
  each country's HC1-based estimate. Shading/line thickness distinguishes 90%,
  95%, and 99% intervals. An asterisk marks a country whose status range does
  not cover all prediction positions in at least one reported band.
- **`distributional_country_gradients`:** 2×3 panels, with Gini in the first row
  and redistribution in the second; the columns show the three status ranges.
  Points are country gradients adjusted to the centering values of log GDP,
  centered log GDP squared, and national women's political empowerment using
  the corresponding REML coefficients. Lines and 95% intervals come from those
  same controlled REML regressions; the regressions are not refitted to the
  displayed points. Point sizes reflect sample size, the 15 largest samples are
  labeled, and each panel reports its country count.

All gradients continue to use the common reference-distribution weights and
quantile knots. Both figures share the individual control variables, respondent
weights, first-stage country estimates, gradient definition, and non-GDP macro
control. The Gini grouping and regression both use the same 55 countries; the
redistribution grouping and regression both use the same 42 countries. GDP and
its square enter only the continuous moderator regressions. Country weights
always have the same inverse sampling-plus-heterogeneity variance formula;
their numerical values differ because heterogeneity is estimated separately in
each group or regression. The forest reports adjusted group means, while the
scatter panels estimate continuous macro moderation.

Country macro variables refer to **2019**, within the published January
2018–February 2020 collection window. Actual country-specific collection dates
are unavailable. SWIID supplies disposable Gini and absolute redistribution;
GDP per capita is World Bank WDI `NY.GDP.PCAP.PP.KD`, distributed by Our World in
Data (constant 2021 international dollars, PPP). V-Dem supplies the national
women's political empowerment index. Source paths and links are recorded in
`Results/Data/context_sources.json`.

## Results and inference history

`Results/analysis_summary.md` reports every retained slope and joint test.
Tables also contain all first- and second-stage control coefficients, fit
statistics, country weights, cross-band gradient covariances, and sample audits.
`validation.json` records reproducibility checks and software versions.

This specification was selected after exploratory outcome/method comparisons.
The `q_previous_family` column preserves the original Benjamini–Hochberg
correction over 48 country slope tests, 48 pooled slope tests, or eight pooled
joint tests, as identified by `family_size`. `inference_history.csv` retains the
selected specification's original p/q values and family sizes. If parameter
changes produce different p values, those historical q values are left blank
instead of being applied to different results.

The predictor and outcome concern social status and gender-economic conflict;
they are not interchangeable with WVS income and general economic ZSM.
Convenience-sample cross-country associations do not establish causal effects.

## Files

```text
TGH/
  analyze.py
  visualize.py
  README.md
  Results/
    Data/                    # Matched context, coding, reference weights, audits
    country_*.csv            # Country RCS fits, gradients, REML results
    forest_*.csv             # Forest country order, group definitions and summaries
    forest_design.json
    forest_figure_layout.json
    pooled_*.csv             # Pooled fits, contrasts, curves, joint tests
    analysis_summary.md
    validation.json
    figure_validation.json
    figure_method_alignment.json
    reproduction_check.json
  Figures/
    country_status_zsm_forest.png
    country_status_zsm_forest.pdf
    distributional_country_gradients.png
    distributional_country_gradients.pdf
```
