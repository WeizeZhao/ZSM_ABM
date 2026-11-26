"""Export the shape tests and the moderator contrasts in SI2 from the Study 1 results."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

HERE = Path(__file__).resolve().parent
EMPIRICAL = HERE.parents[1] / "study1_empirical"
CROSSWAVE = EMPIRICAL / "Crosswave" / "Results"
MODERATORS = EMPIRICAL / "Results" / "Moderators"
OUTPUT = HERE / "Results"
OUTCOMES = {"zsm": "ZSM", "financial_satisfaction": "Financial satisfaction",
            "life_satisfaction": "Life satisfaction"}
SAMPLES = [("Main", wave, "Wave " + wave) for wave in ("3", "5", "6")] + [
    ("Main", "Pooled", "Pooled"),
    ("Common countries", "Pooled", "Pooled, countries in all three waves"),
    ("Pooled country equal", "Pooled", "Pooled, equal country weights")]
BANDS = {"Income 1-10": "1--10", "Income 1-5": "1--5", "Income 6-10": "6--10"}
END = r" \\"
RULE = r"\midrule"


def fmt(x, digits=3):
    value = f"{x:.{digits}f}"
    if digits == 1:
        return f"{0:.1f}" if float(value) == 0 else value
    if float(value) == 0:
        value = f"{0:.{digits}f}"
    return value.replace("-0.", "-.").removeprefix("0") if "." in value else value


def prob(x):
    assert 0 <= x <= 1
    if x < .001:
        return "<.001"
    return fmt(x, 4 if round(x, 3) == .050 else 3)


def ci(row, factor=1, digits=3):
    est, lo, hi = [fmt(row[c] * factor, digits) for c in ("estimate", "lo", "hi")]
    return rf"{est}\;[{lo},{hi}]"


def tex(s):
    return str(s).replace("–", "--").replace("%", r"\%").replace("&", r"\&").replace("_", r"\_")


def row_text(*cells, keep=False):
    return " & ".join(cells) + END + ("*" if keep else "")


def math(s):
    return "$" + str(s) + "$"


def heading(s, ncol, bold=False, keep=False):
    font = r"\bfseries " if bold else r"\itshape "
    return r"\multicolumn{" + str(ncol) + r"}{@{}l}{" + font + s + "}" + END + ("*" if keep else "")


def sample_size(m):
    n = format(int(m.n), ",").replace(",", "{,}")
    return rf"$N={n}$, $K={int(m.countries)}$"


def unique(d, **criteria):
    for key, val in criteria.items():
        d = d[d[key] == val]
    assert len(d) == 1, (criteria, len(d))
    return d.iloc[0]


def float_table(title, tag, header, body, note):
    return "\n".join([r"\begin{table}[H]", r"\centering\footnotesize",
        r"\caption{" + title + "}", r"\label{tab:s3_" + tag + "}",
        r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", header, RULE, *body,
        r"\bottomrule", r"\end{tabular}", r"\tabnote{" + note + "}", r"\end{table}"])


def shape_tables():
    def read(stem):
        return pd.read_csv(CROSSWAVE / "Income_shape" / (stem + ".csv"))
    endpoints = read("endpoint_slopes")
    metrics = read("shape_metrics")
    tests = read("shape_tests")
    diffs = read("paired_metric_differences")
    nonlinear = pd.read_csv(CROSSWAVE / "Income_outcomes" / "nonlinearity_tests.csv")
    rows, pairs = [], []
    for scope, cohort, label in SAMPLES:
        selection = dict(scope=scope, cohort=cohort)
        base = unique(metrics, **selection, outcome="zsm", metric="nonlinear_share")
        title = heading(f"{label} ({sample_size(base)})", 7)
        for body in (rows, pairs):
            body.extend([r"\addlinespace[3pt]", title])
        for outcome, name in OUTCOMES.items():
            key = dict(**selection, outcome=outcome)
            m = unique(metrics, **key, metric="nonlinear_share")
            rev = unique(tests, **key, test="Positive left and negative right endpoint derivatives")
            lo, hi = [unique(endpoints, **key, income=a) for a in (1, 10)]
            joint = unique(nonlinear, scope="Common outcomes" if scope == "Main" else scope,
                           cohort=cohort, outcome=outcome)
            assert joint.n == lo.n == m.n == base.n
            rows.append(row_text(name, math(ci(lo)), math(ci(hi)), math(f"{rev.peak_income:.1f}"),
                math(prob(rev.p)), math(prob(joint.p)), math(ci(m, 100, 1))))
            if outcome == "zsm":
                continue
            pair_key = dict(**selection, outcome="zsm vs " + outcome)
            pro, fixed, boot = [unique(tests, **pair_key, test=t) for t in (
                "Proportional income profiles with free amplitude",
                "Paired equality of standardized nonlinear terms",
                "Paired equality with bootstrap SD uncertainty")]
            diff = unique(diffs, **selection, comparison="zsm minus " + outcome, metric="nonlinear_share")
            assert np.isclose(diff.estimate, base.estimate - m.estimate) and pro.df1 == 2
            pairs.append(row_text(name, math(f"{pro.F:.2f}"), math(prob(pro.p)),
                math(prob(pro.holm_within_cohort)),
                math(prob(fixed.holm_within_cohort)) + " / " + math(prob(boot.holm_within_cohort)),
                math(ci(diff, 100, 1)), math(prob(diff.p))))
    a = float_table("Endpoint slopes, fitted peaks, and curvature of the three income profiles",
        "shape_endpoints", row_text("Outcome", "Slope at 1 [95\\% CI]", "Slope at 10 [95\\% CI]",
            "Peak", r"$p_{\rm turn}$", r"$p_{\rm NL}$", "Nonlinear share, \\%"),
        rows, r"""Slopes are derivatives on the original outcome scales per income category. Peak gives the
income position with the highest fitted outcome on a grid from 1 to 10. The turning-point test
requires a positive slope at 1 and a negative slope at 10. Its $p$ value is the larger of
the two one-sided values. $p_{\rm NL}$ is the joint Wald $F$ test of the two nonlinear
spline coefficients. Nonlinear share is the percentage of the improvement in fit from adding
income to the controls that is attributable to curvature. Brackets give 95\% intervals,
country-clustered for slopes and based on 5,000 paired country bootstrap draws for shares.
$N$ is the common respondent count and $K$ is the number of countries.""")
    q_turn = [unique(tests, scope="Main", cohort=c, outcome="zsm",
                     test="Positive left and negative right endpoint derivatives").q_across_waves
              for c in ("3", "5", "6", "Pooled")]
    reversal_note = (" Across Waves 3, 5, 6 and the pooled sample, respectively, the BH-adjusted "
                     "$q$ values for the ZSM turning-point test were "
                     + ", ".join(math(prob(q)) for q in q_turn) + ".")
    a = a.replace("number of countries.}", "number of countries." + reversal_note + "}")
    b = float_table("Paired comparisons of the ZSM income profile with each satisfaction profile",
        "shape_pairwise", row_text("Comparison with ZSM", "$F$", "$p$", "Holm $p$",
            r"\shortstack{Curvature, Holm $p$\\fixed / resampled SD}",
            r"\shortstack{Share difference\\pp [95\% CI]}", "$p$"),
        pairs, r"""The first three statistics test whether the three income coefficients of one curve are
proportional to those of the other, allowing a free multiplier of either sign
($F$ with 2 and $K-1$ degrees of freedom). The two curvature tests compare the nonlinear
coefficients on standardized outcomes after reversing the satisfaction scale, allowing linear
slopes to differ. The first treats the outcome SD as fixed. The second re-estimates it within
each bootstrap draw. Holm adjustment covers the two comparisons within each sample and test.
The last two columns report the ZSM minus satisfaction difference in nonlinear share in
percentage points (pp), its paired bootstrap percentile interval, and the two-sided $p$ value
from the centered bootstrap distribution.""")
    return a + "\n\n" + b + "\n"



def long_table(family, body):
    national = family == "Country"
    name = "Country" if national else "Individual"
    tag = "country" if national else "personal"
    title = f"{name} moderators of the income--ZSM gradient by theme"
    columns = row_text("Income range", "Reference [95\\% CI]", "Comparison [95\\% CI]",
                       "Difference [95\\% CI]", "$p$", "$q$")
    return "\n".join([r"\begingroup\footnotesize",
        r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.08}",
        r"\setlength{\LTleft}{\fill}\setlength{\LTright}{\fill}",
        r"\begin{longtable}{@{}lrrrrr@{}}",
        r"\caption{" + title + r"}\label{tab:s3_mod_" + tag + "}" + END,
        r"\toprule", columns, RULE, r"\endfirsthead",
        r"\caption[]{" + title + " (continued)}" + END,
        r"\toprule", columns, RULE, r"\endhead",
        r"\midrule\multicolumn{6}{r@{}}{\textit{Continued on the next page}}" + END,
        r"\endfoot", r"\bottomrule\endlastfoot", *body,
        r"\end{longtable}\endgroup"])


def moderator_tables():
    def read(stem):
        return pd.read_csv(MODERATORS / (stem + ".csv"))
    models = read("model_summary")
    manifest = read("country_figure_manifest").set_index("variable")
    slopes = read("marginal_associations")
    effects = read("moderator_contrasts")
    paired = read("between_band_moderation")
    omnibus = read("omnibus_interactions")
    counts = {"Country": (56, 168, 56), "Personal": (28, 123, 41)}
    output = []
    for family, (k_models, k_effects, k_pairs) in counts.items():
        subset = models[models.family == family].copy()
        assert len(subset) == k_models
        for data, count in ((effects, k_effects), (paired, k_pairs), (omnibus, k_models)):
            d = data[data.family == family]
            assert len(d) == count
            np.testing.assert_allclose(false_discovery_control(d.p), d.q_fdr, atol=1e-10)
        if family == "Country":
            subset = subset.join(manifest[["display_group", "display_label", "display_order"]], on="variable")
            subset = subset.sort_values("display_order")
            subset.loc[subset.variable == "vdem_public_universalism", "display_label"] = "Universality of welfare programmes"
        else:
            subset["display_group"] = subset.section
            subset["display_label"] = subset.label
        body = []
        total_rows, total_pairs = 0, 0
        for theme, members in subset.groupby("display_group", sort=False):
            body.extend([r"\addlinespace[5pt]", heading(tex(theme), 6, bold=True, keep=True)])
            for model in members.itertuples():
                var = model.variable
                om = unique(omnibus, variable=var)
                label = tex(model.display_label)
                size = sample_size(model)
                if family == "Personal":
                    p = prob(om.p)
                    q = prob(om.q_fdr)
                    def test_symbol(symbol, value):
                        return symbol + ("" if value.startswith("<") else "=") + value
                    size += rf", $F({om.df1:.0f},{om.df2:.0f})={om.F:.2f}$, " + math(test_symbol("p", p)) + ", " + math(test_symbol("q", q))
                body.extend([r"\addlinespace[2pt]", heading(label + " (" + size + ")", 6, keep=True)])
                for b in paired[paired.variable == var].itertuples(index=False):
                    ref = model.reference
                    if b.condition != "+1 SD":
                        body.append(heading(r"\quad " + label + ", " + tex(b.comparison), 6, keep=True))
                    for band, rng in BANDS.items():
                        key = dict(variable=var, band=band)
                        r, c = [unique(slopes, **key, condition=g) for g in (ref, b.condition)]
                        eff = unique(effects, **key, condition=b.condition)
                        assert eff.n == model.n and eff.countries == model.countries
                        assert np.isclose(c.estimate - r.estimate, eff.estimate)
                        body.append(row_text(rng, math(ci(r)), math(ci(c)), math(ci(eff)),
                            math(prob(eff.p)), math(prob(eff.q_fdr)), keep=True))
                        total_rows += 1
                    body.append(row_text(r"\textit{Lower minus upper}", r"\textemdash", r"\textemdash",
                        math(ci(b._asdict())), math(prob(b.p)), math(prob(b.q_fdr))))
                    total_pairs += 1
        assert (total_rows, total_pairs) == (k_effects, k_pairs)
        output.append(long_table(family, body))
    return "\n\n".join(output) + "\n"


if __name__ == "__main__":
    for name, contents in [("shape_test_tables", shape_tables()),
                           ("thematic_moderator_tables", moderator_tables())]:
        (OUTPUT / (name + ".tex")).write_text(contents, encoding="utf-8")

