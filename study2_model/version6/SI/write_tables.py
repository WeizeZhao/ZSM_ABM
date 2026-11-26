"""Render supplementary simulation table bodies from the reported numerical outputs."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
END=r" \\"
def write(folder,file,rows):
    headings={
        "reference_stakes_rows.tex": ("rrrrrr",r"Income & Capped (\%) & Mean stake & Net utility advantage & Compete (\%) & Mean ZSM"),
        "valuation_contrasts_rows.tex": ("lrrr","Stake ceiling & Threshold utility & Concave utility & Linear utility"),
        "permutation_rows.tex": ("lrrrrr",r"Inputs reassigned & Median $R^2$ & Central 95\% range & Median $R^2$ loss & Median RMSE & $p_{\rm perm}$"),
        "holdout_rows.tex": ("lrr",r"Prediction rule & Held-out $R^2$ & RMSE"),
    }
    columns,head=headings[file]
    content=[r"\begin{tabular}{@{}"+columns+r"@{}}",r"\toprule",head+END,r"\midrule",
             *rows,r"\bottomrule",r"\end{tabular}"]
    (folder/file).write_text("\n".join(content)+"\n",encoding="utf-8")


def main():
    p=ROOT/"S5_parameter_sensitivity/Results"
    x=pd.read_csv(p/"valuation_stake_profiles.csv")
    reference=x.query("utility=='threshold' and cap=='pair_balance'")
    rows=[f"{v.income:d} & {100*v.capped_share:.1f} & {v.mean_stake:.3f} & {v.advantage:.3f} & "
          f"{100*v.competition:.1f} & {v.zsm:.3f}"+END for v in reference.itertuples()]
    write(p,"reference_stakes_rows.tex",rows)
    x=pd.read_csv(p/"valuation_stake_contrasts.csv")
    rows=[]
    for cap,label in [("pair_balance","Pair's lower balance"),("common_balance","Common balance")]:
        cells=[]
        for name in ["threshold","concave","linear"]:
            v=x.loc[(x.utility==name)&(x.cap==cap)].iloc[0]
            cells.append(f"{v.estimate:.3f} [{v.lo:.3f}, {v.hi:.3f}]")
        rows.append(" & ".join([label,*cells])+END)
    write(p,"valuation_contrasts_rows.tex",rows)
    p=ROOT/"S5_calibration/Results"
    x=pd.read_csv(p/"permutation_summary.csv").set_index("scenario")
    rows=[]
    for k,label in [("random_gini","Resources only"),("random_demand","Demand only"),
                    ("independent","Both, independently"),("joint","Both, same donor")]:
        v=x.loc[k]
        rows.append(f"{label} & {v['median']:.3f} & [{v.lower:.3f}, {v.upper:.3f}] & "
                    f"{v.median_r2_loss:.3f} & {v.median_rmse:.4f} & {v.tail_probability:.5f}"+END)
    write(p,"permutation_rows.tex",rows)
    x=pd.read_csv(p/"holdout_scores.csv")
    labels={"Ginis and demand":"Both Ginis, log median demand and demand dispersion",
            "Agent-based model":"Agent-based model with a common scale factor"}
    write(p,"holdout_rows.tex",[f"{labels.get(v.model,v.model)} & {v.prediction_r2:.3f} & {v.rmse:.4f}"+END
                                 for v in x.itertuples()])


if __name__=="__main__":
    main()

