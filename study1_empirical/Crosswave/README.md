# Study 1: WVS3 / WVS5 / WVS6 replications

The full interpretation is in [comparison_report.md](comparison_report.md).
Formal manuscript and existing primary results are not modified by these scripts.

## Execution order

Run each script in Spyder, or from a Python terminal:

1. `prepare.py`: harmonize measurements and build exact/year-limited external links.
2. `analyze.py`: income nonlinearity, financial dissatisfaction, savings, country
   gradients, redistribution/Gini, common-country and weighting checks.
3. `moderators.py`: all estimable wave-specific personal/country moderators.
4. `pooled_moderators.py`: pooled models for candidates estimable in at least two waves.
5. `heterogeneity.py`: direct cross-wave tests with country clustering.
6. `validate.py`: independent weighted-within regression and source-year checks.
7. `visualize.py`: PNG and editable SVG figures, using saved results.
8. `report.py`: numerical comparison and code manifest.

Parameters are at the top of the analysis scripts. The default project is
`D:\zerosumABM_paper`; input databases remain in their existing locations.
`prepare.py` caches its selected raw columns and external contexts.
Delete `Results/Data/harmonized_raw.csv.gz` to rebuild that extraction after a
change to the WVS source file. Cached context validity uses source size, date,
code hash, and country-year keys.

## Inputs and dependencies

- `empirical connection/WVS_Time_Series_1981-2022_csv_v5_0.csv`.
- Current WVS6 cache and shared estimator in `codes/study1_empirical`.
- SWIID 9.92 official summary in `codes/datasets/SWIID`.
- Historical mapping and GDP JSON in `codes/SI/study1_3_wave_replication`.
- Current WVS6 World Bank/Polity links in `study1_empirical/Results/Data`.
- Supplied WHO, ASPIRE, ILOSTAT, V-Dem, WGI, DPI, GPS, GDIM and Findex files in
  `codes/datasets`. These are linked by survey year using the saved rules.
- Python packages: numpy, pandas, scipy, matplotlib, statsmodels, openpyxl.

No individual panel is inferred. No missing redistribution values are constructed
from two separate Ginis. Late financial-access observations are not backcast.

## Main outputs

- `Results/`: full coefficient, fit, contrast and covariance outputs.
- `Results/Data/`: measurement and country-year linkage audits.
- `Results/Moderators/Wave3`, `Wave5`, `Wave6`, `Pooled`: complete moderator results.
- `Figures/`: five figures in PNG and SVG.
- `comparison_report.md`: results, limitations of comparability, and recommendations.

The core pooled estimator assigns each country equal total weight, divided between
its available waves, with survey weights retained within country-wave cells.
Country-wave fixed effects and country-clustered inference account for repeated
countries. A survey-weighted pooled sensitivity is also retained. Country-stage
pooled models use wave fixed effects and country-clustered inference.

Single-wave country-stage REML and OLS comparisons are both saved. GDP linear and
quadratic specifications and a fixed 9.6-point redistribution cutoff are reported
without selecting a preferred wave/specification by its p value. Broad moderator
scans retain BH-adjusted q values. See each design JSON for details.
