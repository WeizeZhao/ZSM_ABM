"""Country-paired bootstrap checks of the income profile in Waves 3, 5 and 6."""
from shared import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTCOMES=["zsm","financial_satisfaction","life_satisfaction"]
N_BOOT=5000
SEED=20261121


def load_sample(out):
    base=pd.read_csv(CROSS/"Data/prepared_crosswave.csv.gz",float_precision="round_trip",low_memory=False)
    life=pd.read_csv(CROSS/"Income_outcomes/Data/life_satisfaction_items.csv.gz",
                     usecols=["wave","country","record","A170"])
    keys=["wave","country"]
    raw=base.merge(life,on=keys+["record"],validate="one_to_one",how="left",indicator=True)
    assert raw._merge.eq("both").all()
    raw["financial_satisfaction"]=11-raw.fd
    raw["life_satisfaction"]=raw.A170.where(raw.A170.between(1,10))
    # Use all valid income reporters before selection on the three outcomes or controls.
    mass=(raw[raw.income.between(1,10) & raw.weight.gt(0)].groupby(keys+["income"]).weight
          .sum().rename("income_mass").reset_index().sort_values(keys+["income"]))
    groups=mass.groupby(keys).income_mass
    mass["midrank_decile"]=10*(groups.cumsum()-.5*mass.income_mass)/groups.transform("sum")
    mass.to_csv(out/"income_midrank_lookup.csv",index=False)
    raw=raw.merge(mass[keys+["income","midrank_decile"]],on=keys+["income"],how="left",validate="many_to_one")
    q=wvs.IncomeProfiles.complete(raw,OUTCOMES)
    assert len(q)>0 and not q.duplicated(["wave","country","record"]).any() and q.midrank_decile.notna().all()
    support=q.groupby(keys).midrank_decile.agg(["min","max"])
    support["covers_10_to_90"]=support["min"].le(1) & support["max"].ge(9)
    support.to_csv(out/"percentile_support.csv")
    return q


def statistics(q,basis):
    """Country totals of within-country-wave cross products (three outcomes jointly)."""
    names=wvs.study_controls()
    x=np.column_stack([basis,q[names].to_numpy()])
    y=q[OUTCOMES].to_numpy()
    w=q.weight.to_numpy()
    indices=q.groupby(["country","wave"],sort=True).indices
    countries=sorted(q.country.unique())
    cid={c:i for i,c in enumerate(countries)}
    p=x.shape[1]
    info=np.zeros((len(countries),p,p))
    rhs=np.zeros((len(countries),p,len(OUTCOMES)))
    totals=np.zeros((len(countries),1+basis.shape[1]+len(OUTCOMES)))
    for (country,_),idx in indices.items():
        i=cid[country]
        v=w[idx]
        xx=x[idx]-np.average(x[idx],axis=0,weights=v)
        yy=y[idx]-np.average(y[idx],axis=0,weights=v)
        info[i]+=(xx.T*v)@xx
        rhs[i]+=(xx.T*v)@yy
        totals[i]+=np.r_[v.sum(), v@basis[idx],v@y[idx]]
    return info,rhs,totals


def curves_for_counts(m,stats,grid):
    info,rhs,totals=stats
    a=(m@info.reshape(len(info),-1)).reshape(-1,*info.shape[1:])
    b=(m@rhs.reshape(len(rhs),-1)).reshape(-1,*rhs.shape[1:])
    # A bootstrap sample can omit all respondents in a rare control category.
    coef=np.linalg.pinv(a,rcond=1e-12,hermitian=True) @ b
    ng=grid.shape[1]
    moments=m@totals
    xbar=moments[:,1:1+ng]/moments[:,:1]
    ybar=moments[:,1+ng:]/moments[:,:1]
    return ybar[:,None,:]+(grid[None,:,:]-xbar[:,None,:])@coef[:,:ng,:]


def estimate_profile(q,cohort,spec,rng,rows,points,official):
    grid=np.arange(1.,11.)
    if spec=="categories":
        basis,design=indicator_basis(q.income),indicator_basis(grid)
    elif spec=="midrank":
        grid=np.arange(1.,10.)
        knots=(1,4,6,9)
        basis,design=wvs.spline(q.midrank_decile,knots),wvs.spline(grid,knots)
    else:
        basis,design=wvs.spline(q.income),wvs.spline(grid)
    stats=statistics(q,basis)
    k=len(stats[0])
    obs=curves_for_counts(np.ones((1,k)),stats,design)[0]
    counts=rng.multinomial(k,np.full(k,1/k),size=N_BOOT)
    draws=np.concatenate([curves_for_counts(m,stats,design) for m in np.array_split(counts,50)])
    meta=dict(cohort=cohort,spec=spec,n=len(q),countries=k,
            unit="10 percentile points" if spec=="midrank" else "1 reported category")
    plot_grid,plot_obs,plot_draws=grid,obs,draws
    if cohort=="Pooled" and spec!="categories":
        # Evaluate the fitted basis continuously, including every original grid point.
        plot_grid=np.linspace(grid[0],grid[-1],20*(len(grid)-1)+1)
        fine=(wvs.spline(plot_grid,(1,4,6,9)) if spec=="midrank" else wvs.spline(plot_grid))
        transform=np.c_[np.ones(len(plot_grid)),fine] @ np.linalg.pinv(np.c_[np.ones(len(grid)),design])
        plot_obs=transform@obs
        plot_draws=transform@draws
        match(plot_obs[::20],obs,spec+" interpolation")
    for j,outcome in enumerate(OUTCOMES):
        lo,hi=np.quantile(plot_draws[:,:,j],[.025,.975],axis=0)
        for x,v,l,h in zip(plot_grid,plot_obs[:,j],lo,hi):
            points.append(dict(**meta,outcome=outcome,x=x*10 if spec=="midrank" else x,
                                estimate=v,lo=l,hi=h))
        idxs=[np.arange(5), np.arange(4,9) if spec=="midrank" else np.arange(5,10)]
        labels=["P10-P50","P50-P90"] if spec=="midrank" else ["Income 1-5","Income 6-10"]
        for method in ["average_adjacent","all_positions_OLS"]:
            vectors=[]
            for ix in idxs:
                v=np.zeros(len(grid))
                if method=="average_adjacent":
                    v[ix[[0,-1]]]=[-.25,.25]
                else:
                    ctr=grid[ix]-grid[ix].mean()
                    v[ix]=ctr/(ctr@ctr)
                vectors.append(v)
            for label,v in zip(labels+["Lower minus upper gradient"],vectors+[vectors[0]-vectors[1]]):
                point=v@obs[:,j]
                lo,hi=np.quantile(draws[:,:,j]@v,[.025,.975])
                if spec=="rcs" and method=="average_adjacent":
                    ref=official.query("scope=='Common outcomes' and cohort==@cohort and outcome==@outcome and contrast==@label")
                    match(point,ref.estimate.item(),(cohort,outcome,label))
                rows.append(dict(**meta,outcome=outcome,band=label,method=method,estimate=point,lo=lo,hi=hi))


def figure(out,points):
    labels=["Zero-sum mindset","Financial satisfaction","Life satisfaction"]
    fig,axes=plt.subplots(2,3,figsize=(10,5.8),sharey="col",layout="constrained")
    for j,(outcome,label) in enumerate(zip(OUTCOMES,labels)):
        data=points[(points.outcome==outcome)&(points.cohort=="Pooled")]
        for name,ax,color in [("rcs",axes[0,j],"#225c85"),("categories",axes[0,j],"#ac3d38"),
                              ("midrank",axes[1,j],"#225c85")]:
            g=data[data.spec==name]
            if name=="categories":
                ax.errorbar(g.x,g.estimate,yerr=[g.estimate-g.lo,g.hi-g.estimate],fmt="o",
                            ms=3,capsize=2,color=color,label="Category means")
            else:
                ax.plot(g.x,g.estimate,color=color,label="Restricted cubic spline")
                ax.fill_between(g.x,g.lo,g.hi,color=color,alpha=.14)
            ax.spines[["top","right"]].set_visible(False)
        axes[0,j].set_title(label)
        axes[0,j].set_xlabel("Reported income category")
        axes[1,j].set_xlabel("Within-survey income percentile")
        axes[0,j].set_xticks([1,3,5,7,10])
        axes[1,j].set_xticks([10,30,50,70,90])
    axes[0,0].legend(fontsize=8,frameon=False)
    for ax in axes[:,0]:
        ax.set_ylabel("Adjusted score (1–10)")
    for ext in ["pdf","png"]:
        fig.savefig(out/("income_shapes."+ext),dpi=210)
    plt.close(fig)


def main():
    out=folder("income_shapes")
    q=load_sample(out)
    rows,points=[],[]
    official=pd.read_csv(CROSS/"Income_outcomes/contrasts.csv",dtype={"cohort":str})
    official[official.scope.isin(["Common countries","Pooled country equal"])].to_csv(out/"published_sample_weight_checks.csv",index=False)
    shape=pd.read_csv(CROSS/"Income_shape/shape_tests.csv")
    shape.loc[shape.scope.isin(["Common countries","Pooled country equal"])].to_csv(out/"published_shape_checks.csv",index=False)
    for i,cohort in enumerate(["3","5","6","Pooled"]):
        frame=q if cohort=="Pooled" else q[q.wave.eq(int(cohort))]
        for spec in ["rcs","categories","midrank"]:
            # Identical country resamples across specifications and all three outcomes.
            estimate_profile(frame,cohort,spec,np.random.default_rng(SEED+i),rows,points,official)
    support=pd.read_csv(out/"percentile_support.csv").query("covers_10_to_90")
    supported=q.merge(support[["wave","country"]],on=["wave","country"],validate="many_to_one")
    estimate_profile(supported,"Pooled supported P10-P90","midrank",
                     np.random.default_rng(SEED+4),rows,points,official)
    pd.DataFrame(rows).to_csv(out/"gradients.csv",index=False)
    points=pd.DataFrame(points)
    points.to_csv(out/"adjusted_profiles.csv",index=False)
    figure(out,points)


if __name__=="__main__":
    main()

