# WVS Wave 7: income gradients and distributional moderation

Run `analyze.py`, then `visualize.py`, directly in Spyder or Python. Install
`numpy`, `pandas`, `scipy`, and `matplotlib`. Parameters are at the top of the
scripts. They run independently of other analysis modules.

The scripts reproduce the main Study 1 estimators. The original WVS7 source
remains in `codes/datasets/WVSdataset/wave7`. Keep `Results/Data` with this
folder: it contains the matched macro inputs, original source metadata, country
mapping, and sample audits. No manuscript is edited by either script.

## Outcomes and coding

| Variable | Outcome | Coding |
|---|---|---|
| Q128 | Immigration increases unemployment | 1=agree, 0=disagree; hard-to-say excluded |
| Q34 | Native workers should have job priority | 6 minus original five-point response |
| Q33 | Men should have job priority | 6 minus original five-point response |
| Q122 | Rejecting immigrants' useful job contribution | 1=disagree, 0=agree; hard-to-say excluded |
| Q109 | Competition is harmful | Original 1–10, higher=harmful |
| Q57 | Interpersonal caution | Original response minus one; 1=need to be careful |

Q128_all compares explicit agreement against all other valid responses, including
hard-to-say. Q122_all compares explicit rejection against all other valid
responses. They are coding sensitivity checks, not extra measures of general
ZSM. Q122 and Q128 are never combined, and the uncertain response is not assigned
an ordinal midpoint. Original five-point Q33/Q34 are used, not the non-ordinal
three-category recodes. These outcomes retain their distinct substantive meanings.

## Controls

All outcomes control age/age squared, sex, three-level ISCED education, marital
and employment categories, and continuous political self-placement. Original
positive W_WEIGHT survey weights are retained. The main Study 1 expanded-sample
rule permits up to two wholly unavailable control domains by country, while all
measured required responses are complete cases. Entirely unavailable ideology
is omitted only in the affected countries; the omission is audited.

| Outcomes | Additional individual controls | Additional country controls beyond log GDP and its square |
|---|---|---|
| Q128, Q34, Q122, their sensitivity codings | Q263 foreign-born status | Migrant stock as % population; unemployment rate |
| Q33 | Complete mean of reversed Q29–Q31, general gender traditionalism | V-Dem women's political empowerment; unemployment rate |
| Q109, Q57 | None | None |

The gender control uses Q29–Q31 (political leaders, education and business
leadership) and never includes the outcome Q33. Northern Ireland and Great
Britain are combined as one UK country unit. The file contains 97,220 respondents
in 66 original study units, representing 65 country/territory units after that
harmonization.

## Country gradients and moderation

Fit separate controlled, survey-weighted OLS/RCS models in each country, with
knots `[1,4,6,8]`. Country samples require N>=100, at least eight income categories,
and variation in the outcome; binary outcomes require ten observations in each
category. Constant or exactly redundant controls are omitted locally.

Compute the OLS projection slope through fitted RCS predictions at every integer
income position in 1–10, 1–5 and 6–10. Propagate the HC1 covariance through each
linear contrast. Reference-distribution weighting from the separate TGH analysis
is not used: these are the main WVS Study 1 gradients.

For each outcome, income range, and moderator, regress the country gradient on
Gini or absolute redistribution, centered log GDP and its square, and the
outcome-specific country controls above. Gini and redistribution enter separate
models; market Gini is not controlled. REML estimates residual heterogeneity;
country weights are 1/(sampling variance + heterogeneity variance). Modified
Knapp–Hartung intervals use a covariance multiplier bounded below by one and
t(K−p), including all fitted country covariates in p. Effects are per five Gini
points. Direct lower-minus-upper tests use cross-band sampling covariance.

Secondary pooled respondent models use country fixed intercepts, common
individual-control coefficients, and income-RCS interactions with each national
covariate. Covariance is CR1 country-clustered, with t(K−1) inference. Both
OLS-projection and average-adjacent gradients are exported with separate
multiplicity families. The primary comparisons are the country-gradient models.

All six outcomes and both moderator directions are reported, regardless of
significance. Country models and pooled OLS contrasts each have a 36-test main
family, with six-test within-outcome q values also supplied. Sensitivity tests
are a separate 12-test family. Joint interaction and direct between-band tests
have separate families. Leave-one-country-out estimates are saved for every
main country-gradient regression.

## Macro matching and sources

- SWIID9.92 Gini and directly supplied absolute redistribution match the survey
  year exactly. Missing redistribution is not constructed from two Ginis.
- GDP per capita is real PPP income in constant 2021 international dollars from
  the retained OWID `gdp-per-capita-worldbank` series; its metadata records the
  underlying World Bank, Eurostat, OECD and IMF sources.
- Unemployment is the ILO modelled estimate via World Bank/OWID, matched to the
  survey year.
- Immigrant population is UN DESA International Migrant Stock 2024, distributed
  by OWID. Use the latest observation at or before the survey year with lag
  no greater than four years. This is migrant stock, not net migration. No
  future observation or undocumented interpolation is used. Lags range from
  zero to four years and are recorded for all countries.
- Women's political empowerment is V-Dem v16 `v2x_gender`, matched to the year.

Sources:

- [WVS7 questionnaire and documentation](https://www.worldvaluessurvey.org/WVSDocumentationWV7.jsp)
- [UN international migrant stock](https://www.un.org/development/desa/pd/content/international-migrant-stock/)
- [OWID migrant share](https://ourworldindata.org/grapher/migrant-stock-share)
- [OWID GDP](https://ourworldindata.org/grapher/gdp-per-capita-worldbank)
- [OWID unemployment](https://ourworldindata.org/grapher/unemployment-rate)

`Results/Data/country_year_links.csv` records every match and omission. No
time-invariant contextual variable embedded in WVS replaces survey-year matching.

## Outputs

- `Results/analysis_summary.md`: complete country and pooled result tables.
- `Results/model_comparison.csv`: matched country and pooled contrasts.
- `Results/country_meta_regressions.csv`: all main and sensitivity results.
- `Results/pooled_moderation_contrasts.csv`: both pooled gradient summaries.
- `Results/between_band_tests.csv`: direct lower-minus-upper tests.
- `Results/leave_one_country_out.csv`: all main country influence checks.
- Other CSV files: all control coefficients, country variances/covariances,
  model fit, REML weights, adjusted points and fitted regression intervals.
- `Figures`: six 2×3 country-gradient scatter plots and one six-panel effect
  summary, each in PNG and PDF. Binary-outcome slopes are displayed in
  percentage points; ordinal outcomes retain their own scale units.
- `Results/validation.json`: an exact check against all six saved WVS6
  second-stage regressions, fixed protocol hash and software versions.

The sampling and modeling specification is fixed in `protocol.md`. Associations
of these related beliefs do not by themselves validate them as interchangeable
measures of general economic zero-sum mindset.

## Wave6 criterion check

The direct Q34-to-V46 criterion check is in `Validation_Wave6`. It finds a near-zero
controlled linear association with V101 ZSM and a non-monotonic categorical pattern.
The Wave7 job-priority findings therefore retain their employment-preference
interpretation. Q128 has no matching standard Wave6 item and cannot receive a
direct Wave6 criterion check. See `Validation_Wave6/Results/analysis_summary.md`.
