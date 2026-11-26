"""Threshold exposure by income and paired counterfactual country projections."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq
from numba import config,set_num_threads

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1];sys.path.insert(0,str(PROJECT/"part2/fitting"))
import simulate as fit


def main():
    out=HERE/"Results";src=PROJECT/"part2/Results";design=fit.model.load_design(PROJECT)
    cfg=json.loads((src/"settings.json").read_text());scale=cfg["OBSERVATION_SCALE"]
    cal=pd.read_csv(src/"country_calibration.csv",float_precision="round_trip")
    with np.load(src/"national_resources.npz") as f:r=f["resource"];names=f["countries"]
    with np.load(src/"Inputs/survey_projections.npz") as f:data=dict(f)
    np.testing.assert_array_equal(names,cal.country)
    nu=cal.nu.to_numpy()[:,None];sig=cal.sigma.to_numpy()[:,None];net=design.core.local_network(cfg["N"],cfg["DEGREE"])
    seeds=cfg["SEED_BLOCKS"]["official"];n=cfg["N"];stream=cal.demand_rng_index.to_numpy(int)
    inp=(r,{5:(nu,sig,None)},stream,design,net,cfg,data)
    set_num_threads(min(5,config.NUMBA_NUM_THREADS))
    spec=(5,12.,"dispersion",.2,0.);fixed=(5,1.,"money",1.,0.)
    def diff(g):
        L=lambda y:expit(cfg["ETA"]*(y-g))
        return .5*(L(cfg["A"])+L(-cfg["A"]))-L(cfg["B"])-cfg["COST"]
    low=brentq(diff,0,.4);high=brentq(diff,.4,1.)
    rows=[]
    for lab,sp in [("Conditional distance",1+11/(1+(r/.2)**6)),("Unscaled distance",1.)]:
        def above(g):return expit((np.log(nu/r)-np.log1p(g/r)/sp)/sig)
        for measure,raw in [("below",above(0)),("incentive",above(low)-above(high)),("far",above(high))]:
            val=design.category_means(raw,data)
            for k in range(10):rows.append((lab,measure,k+1,val[data["mass"][:,k]>0,k].mean()))
    tab=pd.DataFrame(rows,columns=["specification","measure","income","proportion"])
    tab.to_csv(out/"threshold_exposure.csv",index=False)
    z=tab.pivot(index="income",columns=["specification","measure"],values="proportion")
    lines=[r"\begin{tabular}{@{}rrrrr@{}}",r"\toprule",r"Income category & Below need & In incentive interval & Far below need & In interval, unscaled distance \\",
           r"\midrule"]
    for k,row in z.iterrows():
        vals=[row["Conditional distance",a] for a in ["below","incentive","far"]]+[row["Unscaled distance","incentive"]]
        lines.append(str(k)+" & "+" & ".join(f"{100*x:.1f}" for x in vals)+r" \\")
    (out/"threshold_exposure_rows.tex").write_text("\n".join(lines+[r"\bottomrule",r"\end{tabular}"])+"\n")
    ix=np.flatnonzero(np.isclose(data["curve_grid"],np.rint(data["curve_grid"])))
    P=np.einsum("hip,cpk->hick",data["curve_L"][:,ix],data["macro_projection"])
    original=None;rows=[]
    for lab,spec0,ctrl in [("Conditional distance",spec,"linked"),("Unscaled distance",fixed,"linked"),("Shuffled distance",spec,"shuffled")]:
        profiles=fit.run([spec0],seeds,inp,ctrl)[:,0]
        curves=scale*np.einsum("hick,sck->shi",P,profiles,optimize=True)
        if original is None:
            original=curves
            with np.load(src/"official.npz") as f:np.testing.assert_allclose(curves,f["curves"][:,:,ix],atol=1e-10,rtol=0)
        for h,label in enumerate(["lower","higher"]):
            for what,x in [("category4_minus_1",curves[:,h,3]-curves[:,h,0]),("paired_change",(curves-original)[:,h,3]-(curves-original)[:,h,0])]:
                rows.append((lab,label,what,*design.core.interval(x)))
    pd.DataFrame(rows,columns=["specification","redistribution","measure","mean","lo","hi"]).to_csv(out/"threshold_contrasts.csv",index=False)


if __name__=="__main__":main()
