"""Source, functional-form and country-weight sensitivity of FD moderation."""
from shared import *


def main():
    out = folder("financial_satisfaction")
    raw = wvs.add_design(wvs.load_data())
    qmain = sample(raw, ["fd"])
    shared = sample(raw, ["fd_harmonized","fd_raw_wave6"])
    both = raw.fd_harmonized.notna() & raw.fd_raw_wave6.notna()
    mismatch = both & ~np.isclose(raw.fd_harmonized, raw.fd_raw_wave6, equal_nan=True)
    check = raw[["country"]].assign(compared=both.astype(int), mismatched=mismatch.astype(int))
    check = check.groupby("country").sum()
    check.to_csv(out/"source_agreement.csv")
    disputed = set(check.index[check.mismatched.gt(0)])
    assert disputed == {"KGZ","UZB"}
    outputs = []
    official = pd.read_csv(RES/"Satisfaction/income_gradients.csv")
    for spec, frame, source, categorical, equal in [
        ("main", qmain, "fd", False, False),
        ("matched_harmonized", shared, "fd_harmonized", False, False),
        ("matched_wave6", shared, "fd_raw_wave6", False, False),
        ("omit_discordant_countries", shared[~shared.country.isin(disputed)], "fd", False, False),
        ("omit_reversed_countries", shared[~shared.country.isin(wvs.WAVE6_REVERSE_V59)], "fd", False, False),
        ("categorical_income", qmain, "fd", True, False),
        ("countries_equal", qmain, "fd", False, True),
        ("categorical_countries_equal", qmain, "fd", True, True)]:
        q=frame.copy()
        q["fd_z"], support=wvs.within_z(q,source)
        assert q.fd_z.notna().all()
        sup=pd.DataFrame(support).set_index("country")
        mass=(pd.Series(1.,index=sup.index) if equal else q.groupby("country").weight.sum().reindex(sup.index))
        targets={i:np.average(np.clip(i,(sup.observed_min-sup["mean"])/sup.sd,
                                  (sup.observed_max-sup["mean"])/sup.sd),weights=mass) for i in [-1,1]}
        basis=indicator_basis if categorical else wvs.spline
        names=[f"income_cat_{i}" for i in range(2,11)] if categorical else wvs.RB
        add_basis(q,basis(q.income),names)
        q["fd_z2"]=q.fd_z**2
        ints=[t+"_fd_z" for t in names]
        for t,z in zip(names,ints):
            q[z]=q[t]*q.fd_z
        f=wvs.study_fit(q,names+["fd_z","fd_z2"]+ints+wvs.study_controls(),equal=equal)
        vectors={}
        for band,(left,right) in wvs.BANDS.items():
            d=(basis([right])[0]-basis([left])[0])/(right-left)
            for level,v in targets.items():
                mapping=dict(zip(names,d))
                mapping.update(zip(ints,d*v))
                vectors[band,str(level)]=np.array([mapping.get(t,0.) for t in f["terms"]])
            vectors[band,"High minus low FD"]=vectors[band,"1"]-vectors[band,"-1"]
        for condition in ["1","-1","High minus low FD"]:
            vectors["Lower minus upper",condition]=vectors["Income 1-5",condition]-vectors["Income 6-10",condition]
        for (band,condition),v in vectors.items():
            est=wvs.estimate(f,v)
            if spec=="main" and condition=="High minus low FD":
                row=official.query("method=='adjacent' and band==@band and condition==@condition").iloc[0]
                match([est[k] for k in ("estimate","se")],[row.estimate,row.se],band)
            outputs.append(dict(spec=spec,source=source,weighting="Country equal" if equal else "Survey",
                          band=band,condition=condition,n=f["n"],countries=f["g"],**est))
    pd.DataFrame(outputs).to_csv(out/"gradients.csv",index=False)


if __name__=="__main__":
    main()

