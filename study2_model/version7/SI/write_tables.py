"""Render supplementary simulation table bodies from the reported numerical outputs."""
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parent
END=r" \\"
def write(folder,file,rows):
    headings={
        "permutation_rows.tex": ("lrrrrr",r"Inputs reassigned & Median $R^2$ & Central 95\% range & Median $R^2$ loss & Median RMSE & $p_{\rm perm}$"),
        "holdout_rows.tex": ("lrr",r"Prediction rule & Held-out $R^2$ & RMSE"),
    }
    columns,head=headings[file]
    content=[r"\begin{tabular}{@{}"+columns+r"@{}}",r"\toprule",head+END,r"\midrule",
             *rows,r"\bottomrule",r"\end{tabular}"]
    (folder/file).write_text("\n".join(content)+"\n",encoding="utf-8")


def main():
    p=ROOT/"S5_calibration/Results"
    x=pd.read_csv(p/"permutation_summary.csv").set_index("scenario")
    rows=[]
    for k,label in [("random_gini","Resources only"),("random_demand","Demand only"),
                    ("independent","Both, independently"),("joint","Both, same donor")]:
        v=x.loc[k]
        rows.append(f"{label} & {v['median']:.3f} & [{v.lower:.3f}, {v.upper:.3f}] & "
                    f"{v.median_r2_loss:.3f} & {v.median_rmse:.4f} & {v.tail_probability:.5f}"+END)
    write(p,"permutation_rows.tex",rows)
    x=pd.read_csv(p/"predictor_comparison.csv").query("protocol=='LOOCV'")
    labels={"Ginis and demand":"Both Ginis and baseline demand parameters",
            "ABM, fixed specification":"Interaction model, specification fixed",
            "ABM, full selection":"Interaction model, specification reselected"}
    write(p,"holdout_rows.tex",[f"{labels.get(v.rule,v.rule)} & {v.r2:.3f} & {v.rmse:.4f}"+END for v in x.itertuples()])


if __name__=="__main__":
    main()

