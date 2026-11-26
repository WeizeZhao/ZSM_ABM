# Country inclusion sensitivity

Run `analyze_country_inclusion.py` directly in Spyder or Python. Parameters are at
the top; outputs are written to `Results` beside the script. The empirical project
root can be changed in `EMPIRICAL_ROOT`.

The script audits all 60 WVS6 countries and omits a control domain within a country
only when the entire country has no valid observations for that domain. The six
domains are age, sex, education, ideology, marital status and employment status.
At most two domains may be omitted. Remaining individual-level nonresponse is
handled by complete cases, and all other countries retain their existing controls.
No control values or external country indicators are imputed.

Only disposable Gini and absolute redistribution country regressions are tested.
The three inclusion scenarios are the current strict sample, the requested four
additional countries, and all eligible countries under the availability rule.
Both linear and quadratic log-GDP specifications are reported. Unchanged
redistribution samples in the last two scenarios produce identical regressions;
these repeated outputs are not independent replications.

Estimation reuses the project `_country_gradients.py`, `_meta.py` and the `fit`
function in `Robustness/country_gdp_quadratic_20261115/analyze_gdp_quadratic.py`.
NumPy, pandas and SciPy are required. No graphics or manuscript compilation is
needed. Current primary results and manuscript sources are not overwritten.

`country_control_coverage.csv` documents control and external-variable availability
for every country. `country_regressions.csv` reports every fitted specification;
the country gradients, control coefficients, covariances, sample lists and meta
weights are also exported. `validation.json` checks reproduction of all 156 current
country-gradient rows and 12 current linear/quadratic GDP regressions, and checks
hashes of the protected primary inputs and results.
