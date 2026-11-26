"""Country-held-out training targets; redistribution is only used to score predictions."""
import sys
import numpy as np
import pandas as pd


def folds(cal):
    fold=np.empty(len(cal),int)
    rng=np.random.default_rng(64021)
    for present,g in cal.groupby(cal.abs_red.notna()):
        ids=g.sort_values("abs_red" if present else "gini_disp").index
        for k in range(0,len(ids),3):
            v=ids[k:k+3];fold[v]=rng.permutation(3)[:len(v)]
    return fold


def targets(codes,names,design,fold):
    sys.path.insert(0,str(codes/"study1_empirical"))
    import analyze_nonlinearity as u
    from analyze_distribution import DistributionAnalysis
    d=u.add_design(pd.read_csv(codes/"study1_empirical/Results/Data/prepared_data.csv.gz",low_memory=False))
    d["ideology_c"]=d.ideology-5.5
    for j,k in enumerate(u.RB):d[k]=u.spline(d.income)[:,j]
    q,_=u.available_country_sample(d[d.country.isin(names)],extras=["gini_disp","log_gdp"],matrix_zeros=True,min_n=u.MIN_COUNTRY_N,min_categories=u.MIN_INCOME_CATEGORIES)
    red=np.isin(np.arange(len(names)),design["redistribution_indices"])
    out={}
    for f in [-1,0,1,2]:
        keep=fold!=f;fit,_=DistributionAnalysis.macro_model(q[q.country.isin(names[keep&red])],"abs_red")
        basis=u.spline(np.arange(1,11))-u.spline(1.)
        L=np.zeros((2,10,len(fit["terms"])))
        for h,sign in enumerate([-1,1]):
            for j,k in enumerate(u.RB):
                L[h,:,fit["terms"].index(k)]=basis[:,j]
                L[h,:,fit["terms"].index(k+"_moderator")]=sign*basis[:,j]
        H=np.zeros((len(names),10,len(fit["terms"])))
        np.add.at(H,(pd.Index(names).get_indexer(fit["q"].country),fit["q"].income.to_numpy(int)-1),fit["w"][:,None]*fit["x"]*fit["norms"])
        op=np.einsum("hip,pq,ckq->hick",L,fit["bread"],H,optimize=True)
        assert np.all(op[:,:,~keep]==0.)
        out[f]=(L@fit["b"],op)
    ix=np.flatnonzero(np.isclose(design["curve_grid"],np.rint(design["curve_grid"])))
    np.testing.assert_allclose(out[-1][0],design["curve_empirical"][:,ix],atol=1e-8)
    np.testing.assert_allclose(out[-1][1],np.einsum("hip,cpk->hick",design["curve_L"][:,ix],design["macro_projection"]),atol=1e-8)
    return out
