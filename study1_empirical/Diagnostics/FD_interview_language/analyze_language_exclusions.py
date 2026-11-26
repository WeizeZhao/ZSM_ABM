"""Recalculate the financial-dissatisfaction contrast and country gradients by interview language."""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

for thread_setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_setting] = "1"
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
EMP = OUT.parents[1]
PART = EMP.parent / "study2_model/version5/part2"
sys.path.insert(0, str(EMP))
import analyze_distribution as dist
import analyze_fd as fd
import analyze_nonlinearity as survey
from importlib.util import spec_from_file_location, module_from_spec

spec = spec_from_file_location("language_test_v5", PART / "simulate.py")
sim = module_from_spec(spec)
spec.loader.exec_module(sim)
COUNTRIES = ["KAZ", "UZB"]


def language_data():
    data = survey.load_data()
    file = next((EMP.parent / "datasets/WVSdataset/wave6").rglob("WV6_Data_csv_v20201117.csv"))
    raw = pd.read_csv(file, sep=";", usecols=["B_COUNTRY_ALPHA", "V3", "V257", "V59"])
    raw = raw.rename(columns={"B_COUNTRY_ALPHA": "country", "V3": "id"})
    data = data.merge(raw.loc[raw.country.isin(COUNTRIES)], on=["country","id"],
                      how="left", validate="many_to_one")
    a = data.loc[data.country.isin(COUNTRIES)]
    np.testing.assert_allclose(a.fd, a.V59.where(a.V59.between(1, 10)), equal_nan=True)
    assert a.groupby(["country", "V257"]).size().to_dict() == {
        ("KAZ", 2230):351, ("KAZ", 3630):1149, ("UZB", 3630):120, ("UZB", 4450):1380}
    excluded = (data.country.eq("KAZ") & data.V257.eq(3630)) | (data.country.eq("UZB") & data.V257.eq(4450))
    return data, data.loc[~excluded].copy()


def collect(data, extra, outcomes, minimum):
    return survey.available_country_sample(data, extras=extra, outcomes=outcomes, matrix_zeros=True,
        min_n=minimum, min_categories=survey.MIN_INCOME_CATEGORIES)


def fd_rows(q, label):
    q, support, fitted, interaction = fd.build_models(q, fd.controls())
    m = fitted["M4_rcs_interaction"]
    s = pd.DataFrame(support).set_index("country")
    w = q.groupby("country").weight.sum().reindex(s.index)
    def target(value):
        return np.average(np.clip(value, (s.observed_min-s["mean"])/s.sd,
                                  (s.observed_max-s["mean"])/s.sd), weights=w)
    rows, differences = [], []
    def record(band, contrast, values):
        rows.append(dict(scenario=label, n=m["n"], countries=m["g"], band=band,
                         contrast=contrast, **values))
    for band in survey.BANDS:
        lo, hi = [survey.band_vector(m, band, "fd_z", target(x), "adjacent") for x in (-1,1)]
        for name, vec in [("Low FD",lo), ("High FD",hi), ("High minus low FD",hi-lo)]:
            record(band, name, survey.estimate(m, vec))
        differences.append(hi-lo)
    record("Lower minus upper","High minus low FD",survey.estimate(m,differences[0]-differences[1]))
    record("Joint","Spline interaction",survey.joint(m,interaction))
    return rows


def country_projection(q, n):
    f = dist.country_model(q)
    L = dist.gradient_vectors(f["terms"])["Income 1-10"]
    categories = q.income.to_numpy(int)-1
    w = q.weight.to_numpy(float,copy=True)
    w /= w.sum()
    mass = np.bincount(categories,weights=w,minlength=10)
    x = np.c_[np.ones(len(q)), survey.spline(q.income), q[f["terms"][4:]]]
    coef_map = np.linalg.solve(x.T@(w[:,None]*x), x.T@(w[:,None]*np.eye(10)[categories]))
    edges = np.r_[0.,np.cumsum(mass)]
    overlap = np.maximum(0.,np.minimum((np.arange(n)+1)[:,None]/n,edges[1:]) -
                         np.maximum(np.arange(n)[:,None]/n,edges[:-1]))
    return dict(mass=mass,overlap=overlap,gradient_map=L@coef_map,observed=L@f["beta"],
                observed_se=np.sqrt(L@f["covariance"]@L))


def calibration(data, countries, resource):
    sample,_ = collect(data, ["gini_disp","log_gdp"], (), 0)
    integration = []
    for iso,r in zip(countries.country,resource):
        q = sample.loc[sample.country.eq(iso)]
        mass = np.bincount(q.income.to_numpy(int)-1,weights=q.weight,minlength=10)
        mass = mass/mass.sum()
        left = np.r_[0.,mass.cumsum()[:-1]]
        points = left[:,None]+mass[:,None]*(np.arange(15)+.5)/15
        integration.append(np.interp(points,(np.arange(len(r))+.5)/len(r),np.log(r)))
    # The small-sample sensitivity uses exactly the same likelihood and bounds as the
    # paper. Eligibility is applied separately when forming the primary country set.
    def eligible(frame, extras, outcomes, **kwargs):
        return collect(frame,extras,outcomes,0)
    source = SimpleNamespace(load_data=lambda: data.copy(), available_country_sample=eligible,
        MIN_COUNTRY_N=survey.MIN_COUNTRY_N, MIN_INCOME_CATEGORIES=survey.MIN_INCOME_CATEGORIES)
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        (tmp/"Inputs").mkdir()
        np.savez(tmp/"Inputs/ordinal_economic_arrays.npz",logr=integration)
        with patch.object(sim,"OUT",tmp), patch.object(sim,"load_module",return_value=source):
            sim.calibrate_demand(countries)
    return countries


def main():
    data, filtered = language_data()
    fd_results = []
    for name, frame, minimum in [("published",data,100),("language_exclusion_primary",filtered,100),
                                  ("language_exclusion_keep_small_sample",filtered,0)]:
        q,audit=collect(frame,["fd"],["zsm"],minimum)
        fd_results.extend(fd_rows(q,name))
    fd_results=pd.DataFrame(fd_results)
    published=pd.read_csv(fd.OUT/"income_gradients.csv").query(
        "method=='adjacent' and condition=='High minus low FD' and band=='Income 1-5'").iloc[0]
    baseline=fd_results.query("scenario=='published' and contrast=='High minus low FD' and band=='Income 1-5'").iloc[0]
    np.testing.assert_allclose(baseline[["estimate","se","p"]].astype(float),
                               published[["estimate","se","p"]].astype(float),atol=1e-11)
    fd_results.to_csv(OUT/"study1_double_exclusion.csv",index=False)
    print(fd_results.query("contrast=='High minus low FD'").to_string(index=False),flush=True)

    inputs=sim.OUT/"Inputs"
    countries=pd.read_csv(inputs/"countries52.csv")
    design=dict(np.load(inputs/"model_inputs52.npz"))
    archive=np.load(sim.OUT/"replications.npz")
    seeds=archive["seeds"]
    np.testing.assert_array_equal(archive["countries"],countries.country.to_numpy(str))
    np.testing.assert_array_equal(seeds,sum(sim.SEED_BLOCKS.values(),[]))
    positions=np.flatnonzero(countries.country.isin(COUNTRIES))
    original=countries.iloc[positions].reset_index(drop=True)
    updated=original.copy()
    metadata=[]
    for label, frame in [("published",data),("language_exclusion",filtered)]:
        sub=frame.loc[frame.country.isin(COUNTRIES)]
        aux=calibration(sub,original.copy(),design["resource"][positions])
        q,audit=collect(sub,["gini_disp","log_gdp"],["zsm"],0)
        for k,(i,iso) in enumerate(zip(positions,original.country)):
            group=q.loc[q.country.eq(iso)]
            proj=country_projection(group,sim.N)
            if label=="published":
                for key,val in proj.items():
                    np.testing.assert_allclose(val,design[key][i],atol=1e-8)
                np.testing.assert_allclose(aux.loc[k,["nu","sigma"]].astype(float),
                                           original.loc[k,["nu","sigma"]].astype(float),rtol=1e-6)
            else:
                for key,val in proj.items():
                    design[key][i]=val
            metadata.append(dict(scenario=label,country=iso,n=len(group),income_categories=group.income.nunique(),
                     min_income=group.income.min(),max_income=group.income.max(),fd_n=aux.loc[k,"fd_n"],
                     nu=aux.loc[k,"nu"],sigma=aux.loc[k,"sigma"],calibration_rmse=aux.loc[k,"rmse"],
                     observed=proj["observed"],observed_se=proj["observed_se"]))
        if label=="language_exclusion":
            updated=aux
    for key in ["nu","sigma"]:
        countries.loc[positions,key]=updated[key].to_numpy()
    cfg={k:v for k,v in vars(sim).items() if k.isupper() and k not in ("ROOT","OUT")}
    sim.set_num_threads(min(8,sim.config.NUMBA_NUM_THREADS))
    profiles=[]
    for j,seed in enumerate(seeds,1):
        profiles.append(sim.model.country_profiles(int(seed),design,countries,cfg))
        if j%15==0: print("Completed",j,"seeds",flush=True)
    gradients=sim.OBSERVATION_SCALE*np.einsum("ck,sck->sc",design["gradient_map"],np.array(profiles))
    unchanged=~countries.country.isin(COUNTRIES).to_numpy()
    np.testing.assert_allclose(gradients[:,unchanged],archive["gradients"][:,unchanged],atol=1e-10,rtol=0)
    published_obs=np.load(inputs/"model_inputs52.npz")["observed"]
    meta=pd.DataFrame(metadata)
    for label,array in [("published",archive["gradients"]),("language_exclusion",gradients)]:
        meta.loc[meta.scenario.eq(label),"predicted"]=array[:,positions].mean(0)
    meta.to_csv(OUT/"study2_language_country_details.csv",index=False)
    print(meta.to_string(index=False),flush=True)
    eligible=set(meta.loc[(meta.scenario=="language_exclusion")&(meta.n>=survey.MIN_COUNTRY_N)&
                          (meta.income_categories>=survey.MIN_INCOME_CATEGORIES),"country"])
    use=~countries.country.isin(sim.EXCLUDED_FROM_GRADIENT).to_numpy()
    restricted=use & ~countries.country.isin(set(COUNTRIES)-eligible).to_numpy()
    fit_table=pd.read_csv(sim.OUT/"country_predictions.csv")
    np.testing.assert_array_equal(fit_table.country,countries.country)
    fit_table=fit_table.rename(columns={"n":"published_n","observed":"published_observed",
                                        "predicted":"published_predicted"})
    fit_table["retained_n"]=fit_table.published_n
    selected=meta.loc[meta.scenario=="language_exclusion"].set_index("country")
    fit_table.loc[positions,"retained_n"]=selected.loc[countries.country.iloc[positions],"n"].to_numpy()
    fit_table["eligible_after_exclusion"]=restricted
    fit_table["observed_after_exclusion"]=design["observed"]
    fit_table["observed_se_after_exclusion"]=design["observed_se"]
    mean,lo,hi=sim.model.core.interval(gradients)
    fit_table["predicted_after_exclusion"]=mean
    fit_table["mc_lower_after_exclusion"]=lo
    fit_table["mc_upper_after_exclusion"]=hi
    fit_table.loc[use,["country","gini","published_n","retained_n","eligible_after_exclusion",
            "published_observed","published_predicted","observed_after_exclusion",
            "observed_se_after_exclusion","predicted_after_exclusion","mc_lower_after_exclusion",
            "mc_upper_after_exclusion"]].to_csv(OUT/"study2_language_country_predictions.csv",index=False)
    rows=[]
    for label,y,p,mask in [("published",published_obs,archive["gradients"],use),
                           ("published_matched_countries",published_obs,archive["gradients"],restricted),
                           ("language_exclusion_primary",design["observed"],gradients,restricted),
                           ("language_exclusion_keep_small_sample",design["observed"],gradients,use)]:
        for block,subset in dict(sim.SEED_BLOCKS,pooled=seeds).items():
            yhat=p[np.isin(seeds,subset)].mean(0)
            rows.append(dict(scenario=label,block=block,countries=mask.sum(),
                        **sim.model.metrics(y[mask],yhat[mask])))
    metrics=pd.DataFrame(rows)
    old=pd.read_csv(sim.OUT/"fit_summary.csv")
    cols=["r2","rmse","correlation"]
    np.testing.assert_allclose(metrics.loc[metrics.scenario.eq("published"),cols],old[cols],atol=1e-12)
    metrics.to_csv(OUT/"study2_double_exclusion_fit.csv",index=False)
    print(metrics.query("block=='pooled'").to_string(index=False),flush=True)


if __name__=="__main__":
    main()
