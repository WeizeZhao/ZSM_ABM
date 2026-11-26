"""Generate the Study 2 results, figures and manuscript table bodies."""
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
def main():
    steps=[p+"/"+s+".py" for p in ("part1","part2","part3") for s in ("simulate","visualize")]
    steps+=["part2/fitting/simulate.py"]
    for name in ["resource_dynamics","belief_feedback","network","parameter_sensitivity","convergence","country_profiles"]:
        steps += ["SI/S5_"+name+"/"+s+".py" for s in ("simulate","visualize")]
    steps+=["SI/S5_parameter_sensitivity/threshold_distance.py","SI/S5_calibration/export_country_calibration.py",
            "SI/S5_calibration/permutation_holdout.py","SI/S5_calibration/nested_prediction.py","SI/write_tables.py"]
    env={**os.environ,"MPLBACKEND":"Agg","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    for step in steps:
        script=ROOT/step
        print(step,flush=True)
        subprocess.run([sys.executable,"-B",str(script)],cwd=script.parent,env=env,check=True)
if __name__=="__main__":main()
