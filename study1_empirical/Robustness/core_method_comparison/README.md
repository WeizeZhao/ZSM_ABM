# Study 1 core method comparison

This directory contains a bounded sensitivity comparison, not a replacement of the primary Study 1 analyses. It compares financial-dissatisfaction moderation, disposable-Gini moderation, redistribution moderation, and country gradient regressions over income 1–10, 1–5 and 6–10. No other moderator screens or ABM simulations were rerun.

## Run

1. Run `analyze_core_comparison.py`. Its parameter block controls the comparison grid, bootstrap repetitions and random seed. The default recomputes the specified comparison rather than silently reusing earlier outputs. `PROJECT` identifies the existing paper project.
2. Run `summarize_and_visualize.py` to create compact comparison tables, paired between-band intervals, the full English report and two figures.
3. Run `validate_comparison.py` to check reproduction of the official reference specification, equal country weights, matched samples and bootstrap accounting. This check intentionally compares against the official files as saved on 14 November 2026; it can fail if those files are subsequently changed.

Dependencies: numpy, pandas, scipy, matplotlib, statsmodels, plus the existing project helpers `_common.py`, `_additional_controls.py` and `_huber.py` in `codes/study1_empirical`. The analysis reads the existing prepared Wave 6 file; its SHA256 is recorded in `Results/design.json`.

## Read

- `Results/presentation_assessment_zh.md`: interpretation and concrete presentation recommendations in Chinese.
- `Results/comparison_report.md`: complete primary comparison tables and inference definitions.
- `Results/specifications.csv`: the 16 main specifications and 12 matched-sample/GDP-quadratic checks.
- `Results/pooled_effects.csv`: all conditional gradients, direct moderation contrasts and between-band contrasts, including both adjacent-change and OLS-through-predictions summaries.
- `Results/pooled_joint_tests.csv`: three-degree-of-freedom income-RCS interaction tests.
- `Results/country_regressions.csv`: REML-KH, OLS-HC3, Huber-H3-t and bootstrap-t estimates, intervals, p and within-specification BH q values.
- `Results/country_bootstrap_draws.csv`: every valid country-pairs resample; failures are separately logged. Main anchors have 4,999 resamples and supplementary anchors 1,999.
- `Results/paired_country_band_difference_intervals.csv`: paired percentile intervals for the difference between lower- and upper-income country coefficients. These must not be confused with the marginal bootstrap-t intervals for either coefficient.
- `Results/validation_checks.csv`: 22 checks against the unchanged official reference and internal accounting.

The comparison is post hoc and all tested variants are retained. No row is an independent replication. Original pooled survey weights and equal country totals define different estimands. REML is a precision/heterogeneity-weighted country analysis; OLS and Huber have equal base country weights. A pooled context interaction and a second-stage country-gradient regression are different models.

The official manuscript, primary analysis scripts and primary results were not modified. Temporary bootstrap checkpoints are not part of this published comparison directory.
