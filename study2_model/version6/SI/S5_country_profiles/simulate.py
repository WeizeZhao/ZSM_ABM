"""Recover national WVS-category profiles using the official country simulation seeds."""
from pathlib import Path
import json
import runpy
import sys
import numpy as np
import pandas as pd
from numba import config, set_num_threads

ROOT = Path(__file__).resolve().parent
PART2 = ROOT.parents[1] / "part2"
sys.dont_write_bytecode = True


def main():
    model = runpy.run_path(str(PART2/"model.py"))
    cfg = json.loads((PART2/"Results/settings.json").read_text())
    with np.load(PART2/"Results/Inputs/survey_projections.npz") as f:
        design = dict(f)
    cal = pd.read_csv(PART2/"Results/country_calibration.csv")
    with np.load(PART2/"Results/national_resources.npz") as f:
        np.testing.assert_array_equal(f["countries"], cal.country)
        design["resource"]=f["resource"]
    network = model["core"].local_network(cfg["N"],cfg["DEGREE"])
    set_num_threads(min(6,config.NUMBA_NUM_THREADS))
    with np.load(PART2/"Results/official.npz") as ref:
        seeds, slopes, countries = ref["seeds"],ref["gradients"],ref["countries"]
    np.testing.assert_array_equal(cal.country,countries)
    profiles = []
    for seed,expected in zip(seeds,slopes):
        agents = model["country_run"](seed,design["resource"],cal,network,cfg)
        profile = model["category_means"](agents[:,:,0],design)
        computed = cfg["OBSERVATION_SCALE"]*np.einsum("ck,ck->c",design["gradient_map"],profile)
        np.testing.assert_allclose(computed,expected,rtol=0,atol=1.e-11)
        profiles.append(profile)
    (ROOT/"Results").mkdir(exist_ok=True)
    np.savez_compressed(ROOT/"Results/projected_profiles.npz",seeds=seeds,countries=countries,
                        gradients=slopes,profiles=profiles)


if __name__=="__main__":
    main()

