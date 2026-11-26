"""Reproduce the Study 2 supplement from the formal version6 Part 1 and Part 2 outputs."""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main(rebuild=False):
    tests = [
        "S5_resource_dynamics/simulate.py", "S5_resource_dynamics/visualize.py",
        "S5_belief_feedback/simulate.py", "S5_belief_feedback/visualize.py",
        "S5_parameter_sensitivity/simulate.py", "S5_parameter_sensitivity/utility_and_stakes.py",
        "S5_parameter_sensitivity/solvency_and_curvature.py", "S5_parameter_sensitivity/plot_solvency.py",
        "S5_parameter_sensitivity/threshold_identification.py", "S5_parameter_sensitivity/absolute_demand.py",
        "S5_parameter_sensitivity/plot_threshold_identification.py",
        "S5_parameter_sensitivity/visualize.py", "S5_convergence/simulate.py", "S5_convergence/visualize.py",
        "S5_calibration/export_country_calibration.py", "S5_calibration/permutation_holdout.py",
        "S5_country_profiles/simulate.py", "S5_country_profiles/visualize.py", "write_tables.py"]
    env = {**os.environ, "MPLBACKEND":"Agg", "OPENBLAS_NUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
    for relative in tests:
        script = ROOT/relative
        command = [sys.executable, "-B", str(script)]
        if rebuild and script.name == "permutation_holdout.py":
            command.append("--rebuild")
        print(relative, flush=True)
        subprocess.run(command,cwd=script.parent,env=env,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild",action="store_true",help="Regenerate all 2,500 country input pairings.")
    main(parser.parse_args().rebuild)

