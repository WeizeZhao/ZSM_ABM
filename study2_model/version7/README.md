# Economic encounters and zero-sum beliefs

Run with Python and NumPy, SciPy, pandas, Numba and Matplotlib. Use the project layout under `codes`; the country-profile plots and country-held-out fits also use the survey files and analysis modules in `study1_empirical`. Run `python -B reproduce.py` from this directory. To reproduce one component, run its scripts in the order below.

| Directory | Analysis and outputs |
|---|---|
| part1 | Run simulate.py and visualize.py for the demand and curvature experiment. Results contains the reference income-category shares, seed-level outcomes and contrasts; Figures contains the four-panel figure. |
| part2 | Run simulate.py and visualize.py for national calibration, gradients and redistribution curves. Results/Inputs holds the grouped survey, resource-distribution and external validation inputs. Run fitting/simulate.py to repeat screening and scale estimation, used by the SI country-held-out analysis. |
| part3 | Run simulate.py and visualize.py for network mixing, relative-resource contest odds, and the decomposition of competitive encounters. |
| SI | Resource settlement, belief feedback, defensive competition, parameter sensitivity, convergence, country-label permutation, held-out prediction and country-specific profiles. Each experiment has its own Results directory; graphical experiments also have Figures. SI/write_tables.py renders the calibration and prediction tables. |

For Fig. S6, run `simulate.py` and then `visualize.py` in `SI/S5_belief_feedback`. `Results/income_profiles_by_seed.csv` and `Results/income_profiles.csv` contain the three decision rules by WVS income category, before and after averaging populations.

For Fig. S7, run `simulate.py` and then `visualize.py` in `SI/S5_network`. The second script uses Pillow to export the animation. The analysis compares near- and far-threshold entry in local and rewired networks, with discounted or equally weighted exposure histories. `Results/summary.csv` separates the design and validation populations. See the component README for output definitions.

For Fig. S8, run the scripts of the same names in `SI/S5_parameter_sensitivity`; the four scans vary demand dispersion, income dispersion, competition cost and the stake-to-gain ratio.

The common game rules are in part1/model.py. Inputs use national mean resources of one. Competition transfers the same stake in either direction; in the country and reference simulations the stake is .35, the gain from mutual cooperation is .10 and the utility cost of competing is .015. Each population contains 300 households. Seeds are specified in the experiment scripts. Simulation intervals refer to variation across replications. Survey uncertainty is reported separately.
