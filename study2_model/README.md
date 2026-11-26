# Computational model

Each version2/part1--part3 directory contains model.py, simulate.py, visualize.py,
Results/ and Figures/. Edit parameters at the top of the appropriate simulate.py,
run it in Spyder or Python, then run visualize.py. Model mechanisms are defined
in model.py. The shared model is implemented once in part1/model.py; network
and shock extensions in part2 and part3 reuse it.

Existing formal results and figures are retained. part1/Results/Inputs contains
the empirical resource-calibration inputs. Both simulation and analysis execute
from simulate.py; plotting writes only to Figures/ and plot data to Results/.
The legacy common folder is a compatibility interface, not a separate model.
