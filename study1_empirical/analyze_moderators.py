# %% Parameters
PERSONAL_EQUAL_COUNTRY_WEIGHT = False
RUN_LEAVE_ONE_COUNTRY_OUT = True
MIN_COUNTRIES = 20
COUNTRY_MIN_N = 100
COUNTRY_MIN_INCOME_CATEGORIES = 8
BANDS = {"Income 1-10": (1, 10), "Income 1-5": (1, 5), "Income 6-10": (6, 10)}
REBUILD_COUNTRY_CONTEXTS = False

import os, sys

for _thread in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[_thread] = "1"
sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path
import analyze_nonlinearity as u
import analyze_distribution as distribution

import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats


class CountryContexts:
    """Country-context construction and audited source linkage."""

    @staticmethod
    def attach_country_data(d, rebuild=False):
        """Attach one documented contextual value per WVS country; never impute years."""
        CountryContexts.OUT.mkdir(exist_ok=True, parents=True)
        files = [
            CountryContexts.DATA / "ASPIRE/ASPIRE performance indicators.dta",
            CountryContexts.DATA / "DPI/DPI2020/DPI2020.dta",
            CountryContexts.DATA / "GPS/country.dta",
            CountryContexts.DATA / "GDIM/GDIM_2023_03.csv",
            *sorted((CountryContexts.DATA / "ILOSTAT").glob("*.csv")),
            *sorted((CountryContexts.DATA / "V-Dem").glob("*.csv")),
            *sorted((CountryContexts.DATA / "WGI").glob("*.csv")),
            *sorted((CountryContexts.DATA / "WHO").glob("*.xlsx")),
            *sorted((CountryContexts.DATA / "WHO/service-coverage/data").glob("*.csv")),
        ]
        signature = dict(
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            files=[
                dict(
                    path=str(f.relative_to(CountryContexts.DATA)),
                    size=f.stat().st_size,
                    mtime_ns=f.stat().st_mtime_ns,
                )
                for f in files
            ],
            keys=d.groupby("country").year.first().to_dict(),
        )
        cache, manifest = (
            CountryContexts.OUT / "external_country_contexts.csv",
            CountryContexts.OUT / "external_context_manifest.json",
        )
        if not rebuild and cache.exists() and manifest.exists():
            if all(
                (
                    json.loads(manifest.read_text(encoding="utf-8")).get(key) == signature[key]
                    for key in ["files", "keys"]
                )
            ):
                contexts = pd.read_csv(cache)
                return CountryContexts._attach(d, contexts)
        keys = d.groupby("country", as_index=False).agg(
            year=("year", "first"), cow=("cow", "first")
        )
        contexts = keys[["country", "year"]].copy()
        links, definitions = ([], [])

        def add(
            variable,
            frame,
            country="country",
            year="year",
            value="value",
            source="",
            source_code="",
            units="",
            match="nearest",
            note="",
        ):
            a = (
                frame[[country, year, value]]
                .rename(columns={country: "country", year: "source_year", value: "value"})
                .copy()
            )
            a["country"] = (
                a.country.astype(str)
                .str.strip()
                .replace({"ROM": "ROU", "TMP": "TLS", "ZAR": "COD"})
            )
            a["source_year"] = pd.to_numeric(a.source_year, errors="coerce")
            a["value"] = pd.to_numeric(a.value, errors="coerce")
            a = a[a.country.isin(keys.country)].dropna(subset=["value", "source_year"])
            group = a.groupby(["country", "source_year"], as_index=False).agg(
                value=("value", "first"),
                minimum=("value", "min"),
                maximum=("value", "max"),
                records=("value", "size"),
            )
            if not np.allclose(group.minimum, group.maximum, rtol=1e-07, atol=1e-08):
                raise ValueError(
                    f"Conflicting sources require an explicit priority rule: {variable}"
                )
            q = keys[["country", "year"]].merge(group, on="country", how="left")
            q["year_gap"] = q.source_year - q.year
            q["absolute_gap"] = q.year_gap.abs()
            q = q.sort_values(
                ["country", "absolute_gap", "year_gap"], na_position="last"
            ).drop_duplicates("country")
            if match == "exact":
                eligible = q.absolute_gap.eq(0)
            elif match == "cohort":
                eligible = q.value.notna()
            else:
                eligible = q.absolute_gap.le(CountryContexts.MAX_YEAR_GAP)
            q["eligible"] = eligible
            q["variable"] = variable
            q["source"] = source
            q["source_code"] = source_code
            q["match_rule"] = match
            q["note"] = note
            links.append(q)
            values = q.set_index("country").value.where(q.set_index("country").eligible)
            dates = q.set_index("country").source_year.where(q.set_index("country").eligible)
            contexts[variable] = contexts.country.map(values)
            contexts[variable + "__year"] = contexts.country.map(dates)
            definitions.append(
                dict(
                    variable=variable,
                    source=source,
                    source_code=source_code,
                    units=units,
                    match_rule=match,
                    max_gap=CountryContexts.MAX_YEAR_GAP if match == "nearest" else None,
                    note=note,
                    source_files=";".join(
                        (
                            str(f.relative_to(CountryContexts.DATA))
                            for f in files
                            if source.split()[0].lower()
                            in str(f.relative_to(CountryContexts.DATA)).lower()
                        )
                    ),
                )
            )
            print(
                f"Context {variable:32s} countries={contexts[variable].notna().sum():2d}",
                flush=True,
            )

        aspire_specs = {
            "per_sa_allsa.cov_q1_tot": "aspire_sa_poor_coverage",
            "per_sa_allsa.adq_q1_tot": "aspire_sa_poor_adequacy",
            "per_allsp.cov_pop_tot": "aspire_sp_coverage",
        }
        pieces = []
        for q in pd.read_stata(
            CountryContexts.DATA / "ASPIRE/ASPIRE performance indicators.dta",
            columns=["Country_Code", "Year", "Indicator_Code", "val"],
            chunksize=100000,
            convert_categoricals=False,
        ):
            q = q[q.Indicator_Code.isin(aspire_specs)].copy()
            q["Year"] = pd.to_numeric(q.Year, errors="coerce")
            pieces.append(
                q[
                    q.Year.between(
                        keys.year.min() - CountryContexts.MAX_YEAR_GAP,
                        keys.year.max() + CountryContexts.MAX_YEAR_GAP,
                    )
                ]
            )
        aspire = pd.concat(pieces, ignore_index=True)
        for code, var in aspire_specs.items():
            add(
                var,
                aspire[aspire.Indicator_Code.eq(code)],
                "Country_Code",
                "Year",
                "val",
                source="ASPIRE",
                source_code=code,
                units="percent",
                note="Post-transfer welfare quintiles; adequacy is benefits / beneficiary income or consumption, not coverage.",
            )
        who = CountryContexts.DATA / "WHO"
        gh = pd.read_excel(
            next(who.glob("GHED*.xlsx")),
            sheet_name="Data",
            usecols=["code", "year", "oops_che", "gghed_gdp"],
        )
        for code, var in [("oops_che", "who_oop_share"), ("gghed_gdp", "who_public_health_gdp")]:
            add(var, gh, "code", "year", code, source="WHO GHED", source_code=code, units="percent")
        uhc = pd.read_csv(who / "service-coverage/data/UHC_INDEX_REPORTED.csv", low_memory=False)
        add(
            "who_uhc",
            uhc[uhc.SpatialDimension.eq("COUNTRY")],
            "SpatialDimensionValueCode",
            "TimeDim",
            "NumericValue",
            source="WHO UHC",
            source_code="UHC_INDEX_REPORTED",
            units="index 0-100",
            note="2025 revision of historical series.",
        )
        hardship = who / "financialhardship_who_gho.xlsx"
        h = pd.read_excel(hardship, sheet_name="FINPROTECTION_COUNTRY_COMPONENT")
        h = h[
            h.IndicatorLevel.eq("Total") & h.IndicatorCode.eq("FINANCIALHARDSHIP_PROPORTIONOFPOP")
        ]
        note = "SDG3.8.2 2025 definition: positive OOP exceeding 40% of discretionary household budget; actual survey year."
        add(
            "who_health_hardship",
            h,
            "SpatialDimensionValueCode",
            "TimeDim",
            "Numeric",
            source="WHO financial hardship",
            source_code="Total",
            units="percent",
            note=note,
        )
        h = pd.read_excel(hardship, sheet_name="FINPROTECTION_COUNTRY_WEALTHQUI")
        h = h[
            h.HOUSEHOLD_WELFARE_QUINTILE.str.startswith("Q1")
            & h.IndicatorCode.eq("FINANCIALHARDSHIP_PROPORTIONOFPOP")
        ]
        add(
            "who_health_hardship_poor",
            h,
            "SpatialDimensionValueCode",
            "YEAR",
            "Numeric",
            source="WHO financial hardship",
            source_code="Q1",
            units="percent",
            note=note,
        )
        ilo = CountryContexts.DATA / "ILOSTAT"
        q = pd.read_csv(next(ilo.glob("SDG_0852*.csv")))
        q = q[q.sex.eq("SEX_T") & q.classif1.eq("AGE_YTHADULT_Y15-24")]
        add(
            "ilo_youth_unemployment",
            q,
            "ref_area",
            "time",
            "obs_value",
            source="ILOSTAT",
            source_code="SDG_0852_SEX_AGE_RT:SEX_T:AGE_YTHADULT_Y15-24",
            units="percent",
        )
        q = pd.read_csv(next(ilo.glob("EMP_TEMP*.csv")))
        q = q[
            q.sex.eq("SEX_T")
            & q.classif1.isin(["STE_ICSE93_TOTAL", "STE_ICSE93_3", "STE_ICSE93_5"])
        ]
        if q.duplicated(["ref_area", "time", "source", "classif1"]).any():
            raise ValueError("Duplicate ILO employment source/classification records.")
        p = q.pivot(index=["ref_area", "time", "source"], columns="classif1", values="obs_value")
        p = p.dropna(subset=["STE_ICSE93_TOTAL", "STE_ICSE93_3", "STE_ICSE93_5"]).reset_index()
        p["value"] = 100 * (p["STE_ICSE93_3"] + p["STE_ICSE93_5"]) / p["STE_ICSE93_TOTAL"]
        add(
            "ilo_vulnerable_employment",
            p,
            "ref_area",
            "time",
            "value",
            source="ILOSTAT",
            source_code="ICSE93:100*(3+5)/TOTAL",
            units="percent",
            note="Own-account and contributing-family workers; numerator/denominator share the same source.",
        )
        q = pd.read_csv(next(ilo.glob("SDG_0131*.csv")))
        q = q[q.sex.eq("SEX_T") & q.classif1.eq("SOC_CONTIG_UNE")]
        add(
            "ilo_unemployment_benefits",
            q,
            "ref_area",
            "time",
            "obs_value",
            source="ILOSTAT",
            source_code="SOC_CONTIG_UNE",
            units="percent of unemployed",
        )
        for prefix, var in [
            ("ILR_TUMT", "ilo_union_density"),
            ("ILR_CBCT", "ilo_bargaining_coverage"),
        ]:
            q = pd.read_csv(next(ilo.glob(prefix + "*.csv")))
            add(
                var,
                q,
                "ref_area",
                "time",
                "obs_value",
                source="ILOSTAT",
                source_code=prefix,
                units="percent",
            )
        vdvars = {
            "v2peedueq": "vdem_education_equality",
            "v2pehealth": "vdem_health_equality",
            "v2dlunivl": "vdem_public_universalism",
            "v2pepwrses": "vdem_power_equality",
            "v2xcl_disc": "v2xcl_disc",
            "v2mecenefm": "v2mecenefm",
        }
        vd = pd.read_csv(
            next((CountryContexts.DATA / "V-Dem").glob("*.csv")),
            usecols=["country_text_id", "COWcode", "year"] + list(vdvars),
            low_memory=False,
        )
        vd = vd[vd.year.between(keys.year.min(), keys.year.max())]
        hk = vd[vd.country_text_id.eq("HKG")].copy()
        hk["country"] = "HKG"
        vd = vd.merge(
            keys[["country", "cow"]],
            left_on="COWcode",
            right_on="cow",
            how="inner",
            validate="many_to_one",
        )
        vd = pd.concat([vd, hk], ignore_index=True)
        for code, var in vdvars.items():
            add(
                var,
                vd,
                value=code,
                source="V-Dem v16",
                source_code=code,
                units="interval estimate or composite index",
                match="exact",
                note="West Bank and Gaza not pooled into the combined WVS Palestine sample. Negative interval estimates are valid.",
            )
        gps = pd.read_stata(CountryContexts.DATA / "GPS/country.dta", convert_categoricals=False)
        gps["year"] = 2012
        for code, var in [
            ("trust", "gps_trust"),
            ("posrecip", "gps_positive_reciprocity"),
            ("negrecip", "gps_negative_reciprocity"),
            ("altruism", "gps_altruism"),
            ("risktaking", "gps_risk_taking"),
            ("patience", "gps_patience"),
        ]:
            add(
                var,
                gps,
                "isocode",
                "year",
                code,
                source="GPS",
                source_code=code,
                units="standardized country mean",
                note="Independent 2012 Gallup preference sample; match only when WVS year is within two years.",
            )
        wgi = pd.read_csv(next((CountryContexts.DATA / "WGI").glob("*.csv")), low_memory=False)
        add(
            "wgi_voice",
            wgi[wgi["Governance dimension"].eq("va")],
            "Economy (code)",
            "Year",
            "Governance estimate (approx. -2.5 to +2.5)",
            source="WGI",
            source_code="va",
            units="governance estimate",
            match="exact",
            note="2026 release. Other WGI dimensions are not supplied in the current file.",
        )
        dpi = pd.read_stata(
            CountryContexts.DATA / "DPI/DPI2020/DPI2020.dta",
            convert_categoricals=False,
            convert_dates=False,
        )
        q = dpi[dpi.execrlc.isin([1, 2, 3])].copy()
        q["left"] = q.execrlc.eq(3).astype(float)
        add(
            "dpi_left_executive",
            q,
            "ifs",
            "year",
            "left",
            source="DPI",
            source_code="execrlc:3 vs 1/2",
            units="left=1, right/center=0",
            match="exact",
            note="Categorical contrast, not a one-SD shift. Unknown orientation 0 and missing code -999 are excluded.",
        )
        add(
            "dpi_checks",
            dpi[dpi.checks.ge(0)],
            "ifs",
            "year",
            "checks",
            source="DPI",
            source_code="checks",
            units="institutional-checks index",
            match="exact",
        )
        gd = pd.read_csv(CountryContexts.DATA / "GDIM/GDIM_2023_03.csv")
        gd = gd[
            gd.cohort.eq(1970)
            & gd.parent.eq("avg")
            & gd.child.eq("all")
            & gd.status.eq("Retrospective question")
        ].copy()
        if gd.code.duplicated().any():
            raise ValueError("GDIM source selection is not unique by country.")
        gd["mobility"] = 1 - gd.COR
        add(
            "gdim_education_mobility",
            gd,
            "code",
            "year",
            "mobility",
            source="GDIM",
            source_code="1-COR:1970:avg:all:retrospective",
            units="1 minus parent-child schooling correlation",
            match="cohort",
            note="Historical 1970-1979 birth cohort, retrospective parental education only. Survey year is provenance, not the date of mobility.",
        )
        contexts.to_csv(cache, index=False)
        pd.concat(links, ignore_index=True).to_csv(
            CountryContexts.OUT / "external_country_links.csv", index=False
        )
        pd.DataFrame(definitions).to_csv(
            CountryContexts.OUT / "external_indicator_definitions.csv", index=False
        )
        manifest.write_text(json.dumps(signature, indent=2), encoding="utf-8")
        return CountryContexts._attach(d, contexts)

    @staticmethod
    def _attach(d, contexts):
        columns = [c for c in contexts if c not in ["country", "year"]]
        d = d.drop(columns=[c for c in columns if c in d])
        return d.merge(
            contexts[["country"] + columns], on="country", how="left", validate="many_to_one"
        )


CountryContexts.ROOT = Path(__file__).resolve().parent
CountryContexts.DATA = (
    Path(os.environ.get("ZSM_PAPER_ROOT", "D:\\zerosumABM_paper")) / "codes/datasets"
)
CountryContexts.OUT = CountryContexts.ROOT / "Results/Data"
CountryContexts.MAX_YEAR_GAP = 2
CountryContexts.NEW_COUNTRY = [
    (
        "who_oop_share",
        "Out-of-pocket share of health spending",
        "Health and social protection",
        None,
    ),
    ("who_public_health_gdp", "Public health spending / GDP", "Health and social protection", None),
    ("who_uhc", "Universal health service coverage", "Health and social protection", None),
    (
        "who_health_hardship",
        "Health-spending financial hardship",
        "Health and social protection",
        None,
    ),
    (
        "who_health_hardship_poor",
        "Health hardship: poorest welfare quintile",
        "Health and social protection",
        None,
    ),
    (
        "aspire_sa_poor_coverage",
        "Social assistance coverage: poorest quintile",
        "Health and social protection",
        None,
    ),
    (
        "aspire_sa_poor_adequacy",
        "Benefit adequacy: poorest quintile",
        "Health and social protection",
        None,
    ),
    (
        "aspire_sp_coverage",
        "Population covered by social protection",
        "Health and social protection",
        None,
    ),
    ("ilo_youth_unemployment", "Youth unemployment rate", "Labour markets", None),
    ("ilo_vulnerable_employment", "Vulnerable employment share", "Labour markets", None),
    (
        "ilo_unemployment_benefits",
        "Unemployed receiving benefits",
        "Health and social protection",
        None,
    ),
    ("ilo_union_density", "Trade union density", "Labour markets", None),
    ("ilo_bargaining_coverage", "Collective bargaining coverage", "Labour markets", None),
    (
        "vdem_education_equality",
        "Equality in access to education",
        "Opportunity and public services",
        None,
    ),
    (
        "vdem_health_equality",
        "Equality in access to health care",
        "Opportunity and public services",
        None,
    ),
    (
        "vdem_public_universalism",
        "Universal provision of public services",
        "Opportunity and public services",
        None,
    ),
    ("vdem_power_equality", "Political power across economic groups", "Politics", None),
    ("gps_trust", "Trust: independent GPS sample", "Social climate", None),
    ("gps_positive_reciprocity", "Positive reciprocity", "Social climate", None),
    ("gps_negative_reciprocity", "Negative reciprocity", "Social climate", None),
    ("gps_altruism", "Altruism", "Social climate", None),
    ("gps_risk_taking", "Willingness to take risks", "Culture and preferences", None),
    ("gps_patience", "Patience", "Culture and preferences", None),
    ("wgi_voice", "Voice and accountability", "Politics", None),
    ("dpi_left_executive", "Left-wing executive party", "Politics", None),
    ("dpi_checks", "Institutional checks and balances", "Politics", None),
    (
        "gdim_education_mobility",
        "Intergenerational educational mobility",
        "Opportunity and public services",
        None,
    ),
]


class CountryModeration:
    """Two-stage national moderation using shared country gradients."""

    @staticmethod
    def contrast(beta, covariance, L, df):
        value = float(L @ beta)
        se = float(np.sqrt(max(0.0, L @ covariance @ L)))
        critical = stats.t.ppf(0.975, df)
        return dict(
            estimate=value,
            se=se,
            lo=value - critical * se,
            hi=value + critical * se,
            p=float(2 * stats.t.sf(abs(value / se), df)) if se else np.nan,
        )

    @staticmethod
    def analyze(
        d,
        variable,
        label,
        section,
        output,
        own=None,
        binary=False,
        min_countries=20,
        min_n=100,
        min_categories=8,
        leave_one_out=True,
    ):
        controls = u.study_controls()
        if own == "ideology":
            controls.remove("ideology_c")
        q, coverage = distribution.available_country_sample(
            d, [variable, "log_gdp"] + ([own] if own else []), controls
        )
        if own:
            q["own_item"], _ = u.within_z(q, own)
            controls.append("own_item")
            for b in u.RB:
                name = b + "_own_item"
                q[name] = q[b] * q.own_item
                controls.append(name)
        context = list(dict.fromkeys([variable, "log_gdp", "gini_disp", "gini_mkt", "abs_red"]))
        gradients, crosscov, coefficients, excluded, fits = distribution.country_gradients(
            q, controls, context, min_n, min_categories
        )
        if gradients.empty or gradients.country.nunique() < min_countries:
            raise ValueError("Insufficient eligible countries for meta-regression.")
        eligible = gradients.country.unique()
        q = q.loc[q.country.isin(eligible)].copy()
        cm = q.groupby("country")[variable].first()
        mean, sd = (float(cm.mean()), float(cm.std(ddof=0)))
        if not np.isfinite(sd) or sd < 1e-08:
            raise ValueError("No country moderator variation.")
        lower, upper = (
            (0.0, 1.0)
            if binary
            else (max(-1.0, (cm.min() - mean) / sd), min(1.0, (cm.max() - mean) / sd))
        )
        conditions = (
            [("Right / center", lower), ("Left", upper)]
            if binary
            else [("-1 SD", lower), ("+1 SD", upper)]
        )
        targets = {name: value if binary else mean + value * sd for name, value in conditions}
        scalars = dict(
            mean=mean,
            sd=sd,
            minus1=mean - sd,
            plus1=mean + sd,
            observed_min=float(cm.min()),
            observed_max=float(cm.max()),
            low_target_z=lower,
            high_target_z=upper,
            target_truncated_countries=int(not binary and (lower > -1 or upper < 1)),
            comparison_type="binary" if binary else "continuous",
        )
        if variable + "__year" in q:
            dates = q.groupby("country")[["year", variable + "__year"]].first()
            gap = dates[variable + "__year"] - dates.year
            scalars.update(
                source_year=(
                    float(dates[variable + "__year"].iloc[0])
                    if dates[variable + "__year"].nunique() == 1
                    else np.nan
                ),
                source_year_min=int(dates[variable + "__year"].min()),
                source_year_max=int(dates[variable + "__year"].max()),
                year_gap_min=int(gap.min()),
                year_gap_max=int(gap.max()),
                year_gap_mean=float(gap.mean()),
                countries_noncontemporaneous=int(gap.ne(0).sum()),
                countries_large_gap=int(gap.abs().ge(5).sum()),
                observed_later_context=bool(gap.gt(0).all()),
            )
        common = dict(
            variable=variable,
            label=label,
            family="Country",
            section=section,
            weighting="Survey weights; REML country synthesis",
        )
        rows = {
            name: []
            for name in [
                "models",
                "coefs",
                "omnibus",
                "countries",
                "effects",
                "contrasts",
                "between",
                "loco",
                "weights",
                "controls",
                "jackknife",
                "gradients",
                "gradient_covariances",
                "meta_models",
                "meta_weights",
                "country_fits",
                "exclusions",
            ]
        }
        totals = q.groupby("country").weight.sum()
        n = q.groupby("country").size()
        for country in totals.index:
            rows["weights"].append(
                dict(
                    variable=variable,
                    family="Country",
                    country=country,
                    n=int(n[country]),
                    weighting="Original within-country survey weights",
                    total_model_weight=float(totals[country] / q.weight.mean()),
                    proportion_model_weight=float(totals[country] / totals.sum()),
                    original_survey_weight=float(totals[country]),
                )
            )
        rows["models"].append(
            dict(
                **common,
                n=len(q),
                countries=len(cm),
                reference=conditions[0][0],
                lower_condition=conditions[0][0],
                upper_condition=conditions[-1][0],
                r2=np.nan,
                adjusted_r2=np.nan,
                within_r2=np.nan,
                adjusted_within_r2=np.nan,
                rmse=np.nan,
                parameter_count=3 if variable == "log_gdp" else 4,
                control_slopes="Country-specific",
                moderator_interactions="Country-gradient REML meta-regression",
                interaction_knot=np.nan,
                gradient="OLS slope through integer-position predictions",
                estimator="Two-stage REML",
                gdp_degree=2,
                control_availability="Omit wholly unavailable country-control domains",
                first_stage_covariance="HC1",
                inference="Modified Knapp-Hartung; t(K-p)",
                **scalars,
            )
        )
        rows["countries"].append(
            dict(variable=variable, family="Country", countries=";".join(sorted(cm.index)))
        )
        for frame, key in [
            (gradients, "gradients"),
            (crosscov, "gradient_covariances"),
            (coefficients, "controls"),
            (fits, "country_fits"),
            (excluded, "exclusions"),
        ]:
            rows[key].extend(
                (dict(variable=variable, family="Country", **r) for r in frame.to_dict("records"))
            )
        coefficients_by_band = []
        covariance_by_band = []
        df_by_band = []
        tau_by_band = []
        for band in distribution.BANDS:
            country = gradients.loc[gradients.band.eq(band)].copy()
            adjusted = variable != "log_gdp"
            result, beta, cov, coefs, weights = distribution.fit_country(
                country,
                variable,
                adjust_gdp=adjusted,
                moderator_term="moderator_per_5",
                unit="Per 5 original moderator units",
            )
            rows["meta_models"].append(
                dict(**result, label=label, section=section, moderator_sd=sd)
            )
            rows["coefs"].extend((dict(**common, band=band, **r) for r in coefs))
            rows["meta_weights"].extend(
                (dict(variable=variable, band=band, **r) for r in weights.to_dict("records"))
            )
            df = result["df"]
            center = result["moderator_center"]
            gdpc = result["log_gdp_center"]
            vectors = {}
            for condition, value in conditions:
                L = np.zeros(len(beta))
                L[0] = 1.0
                L[1] = (targets[condition] - center) / 5.0
                if not adjusted:
                    L[-1] = (targets[condition] - gdpc) ** 2
                vectors[condition] = L
                rows["effects"].append(
                    dict(
                        **common,
                        band=band,
                        condition=condition,
                        condition_order=value,
                        n=len(q),
                        countries=len(cm),
                        **CountryModeration.contrast(beta, cov, L, df),
                    )
                )
            difference = vectors[conditions[-1][0]] - vectors[conditions[0][0]]
            effect = CountryModeration.contrast(beta, cov, difference, df)
            rows["contrasts"].append(
                dict(
                    **common,
                    band=band,
                    condition=conditions[-1][0],
                    comparison=conditions[-1][0] + " vs " + conditions[0][0],
                    n=len(q),
                    countries=len(cm),
                    **effect,
                )
            )
            if band == "Income 1-10":
                rows["omnibus"].append(
                    dict(
                        **common,
                        F=(effect["estimate"] / effect["se"]) ** 2,
                        df1=1,
                        df2=df,
                        p=effect["p"],
                        test="High-minus-low moderator contrast in the full-income country-gradient regression",
                    )
                )
            if leave_one_out:
                X, _ = distribution.country_design(country, variable, adjusted, 2, center, gdpc)
                y = country.estimate.to_numpy()
                variance = country.variance.to_numpy()
                deleted = []
                for j, omitted in enumerate(country.country):
                    keep = np.arange(len(country)) != j
                    f = distribution.reml(y[keep], X[keep], variance[keep])
                    deleted.append(f["beta"])
                    rows["loco"].append(
                        dict(
                            variable=variable,
                            family="Country",
                            band=band,
                            condition=conditions[-1][0],
                            weighting=common["weighting"],
                            omitted=omitted,
                            estimate=float(difference @ f["beta"]),
                        )
                    )
                deleted = np.array(deleted)
                centered = deleted - deleted.mean(axis=0)
                jc = centered.T @ centered * (len(country) - 1) / len(country)
                rows["jackknife"].append(
                    dict(
                        variable=variable,
                        family="Country",
                        band=band,
                        condition=conditions[-1][0],
                        **CountryModeration.contrast(beta, jc, difference, df),
                    )
                )
            coefficients_by_band.append(beta)
            covariance_by_band.append(cov)
            df_by_band.append(df)
            tau_by_band.append(result["tau2"])
        low = gradients.loc[gradients.band.eq("Income 1-5")].set_index("country")
        high = gradients.loc[gradients.band.eq("Income 6-10")].set_index("country").loc[low.index]
        cv = (
            crosscov.loc[crosscov.band1.eq("Income 1-5") & crosscov.band2.eq("Income 6-10")]
            .set_index("country")
            .loc[low.index]
        )
        paired = low.copy()
        paired["estimate"] = low.estimate - high.estimate
        paired["variance"] = low.variance + high.variance - 2 * cv.covariance
        paired["band"] = "Income 1-5 minus Income 6-10"
        result, beta, cov, _, _ = distribution.fit_country(
            paired.reset_index(),
            variable,
            adjust_gdp=variable != "log_gdp",
            moderator_term="moderator_per_5",
            unit="Per 5 original moderator units",
        )
        L = np.zeros(len(beta))
        L[1] = (targets[conditions[-1][0]] - targets[conditions[0][0]]) / 5.0
        if variable == "log_gdp":
            gc = result["log_gdp_center"]
            L[-1] = (targets[conditions[-1][0]] - gc) ** 2 - (targets[conditions[0][0]] - gc) ** 2
        rows["between"].append(
            dict(
                **common,
                condition=conditions[-1][0],
                comparison=conditions[-1][0] + " vs " + conditions[0][0],
                test="Meta-regression of the paired lower-minus-upper country gradient",
                **CountryModeration.contrast(beta, cov, L, result["df"]),
            )
        )
        np.savez_compressed(
            output / "models" / ("country_" + variable + ".npz"),
            terms=np.array(
                ["Intercept", "moderator_per_5"]
                + (["log_gdp"] if variable != "log_gdp" else [])
                + ["log_gdp_squared"]
            ),
            bands=np.array(list(distribution.BANDS)),
            beta=np.array(coefficients_by_band),
            covariance=np.array(covariance_by_band),
            df=np.array(df_by_band),
            tau2=np.array(tau_by_band),
            estimator="Two-stage REML",
            weighting=common["weighting"],
            moderator_sd=sd,
            moderator_center=mean,
            countries=np.array(sorted(cm.index)),
        )
        print(f"Country {variable:29s} N={len(q):6d} G={len(cm):2d}", flush=True)
        return rows


class PersonalModeration:
    """Personal moderation of the adjusted income relationship."""

    @staticmethod
    def analyze(d, variable, label, section, output, levels=None, equal=False, min_countries=20):
        controls = u.study_controls()
        if variable == "ideology":
            controls.remove("ideology_c")
        q = u.study_complete(d, [variable])
        terms = u.RB + controls
        rows = {
            name: []
            for name in [
                "models",
                "coefs",
                "omnibus",
                "countries",
                "effects",
                "contrasts",
                "between",
                "weights",
                "support",
            ]
        }
        scalars = {}
        interaction = []
        if levels is None:
            q["moderator"], support = u.within_z(q, variable)
            rows["support"].extend((dict(variable=variable, **r) for r in support))
            terms.append("moderator")
            for b in u.RB:
                name = b + "_moderator"
                q[name] = q[b] * q.moderator
                terms.append(name)
                interaction.append(name)
            sup = pd.DataFrame(support).set_index("country")
            cw = (
                pd.Series(1.0, index=sup.index)
                if equal
                else q.groupby("country").weight.sum().reindex(sup.index)
            )
            valid = sup.sd.gt(1e-08)
            lower = np.maximum(-1.0, (sup.observed_min - sup["mean"]) / sup.sd)
            upper = np.minimum(1.0, (sup.observed_max - sup["mean"]) / sup.sd)
            low = float(np.average(lower[valid], weights=cw[valid]))
            high = float(np.average(upper[valid], weights=cw[valid]))
            scalars.update(
                low_target_z=low,
                high_target_z=high,
                target_truncated_countries=int((sup.minus1_outside | sup.plus1_outside).sum()),
            )
            conditions = [("-1 SD", low), ("+1 SD", high)]
        else:
            for j, level in enumerate(levels[1:], 1):
                name = "level_" + str(j)
                q[name] = q[variable].eq(level).astype(float)
                if variable not in [
                    "sex_group",
                    "education_group",
                    "employment_group",
                    "marital_group",
                ]:
                    terms.append(name)
                for b in u.RB:
                    term = b + "_" + name
                    q[term] = q[b] * q[name]
                    terms.append(term)
                    interaction.append(term)
            conditions = [(level, j) for j, level in enumerate(levels)]
        q = q.dropna(subset=terms)
        f = u.study_fit(q, terms, equal=equal, min_countries=min_countries)
        terms = f["terms"]
        weighting = "Equal country totals" if equal else "Survey weights"
        common = dict(
            variable=variable, label=label, family="Personal", section=section, weighting=weighting
        )
        totals = np.bincount(f["c"], weights=f["w"])
        counts = np.bincount(f["c"])
        for j, country in enumerate(f["countries"]):
            rows["weights"].append(
                dict(
                    variable=variable,
                    family="Personal",
                    country=country,
                    n=int(counts[j]),
                    weighting=weighting,
                    total_model_weight=float(totals[j]),
                    proportion_model_weight=float(totals[j] / totals.sum()),
                    original_survey_weight=float(f["q"].loc[f["c"] == j, "weight"].sum()),
                )
            )
        rows["models"].append(
            dict(
                **common,
                n=f["n"],
                countries=f["g"],
                reference=conditions[0][0],
                country_weight_min=float(totals.min()),
                country_weight_max=float(totals.max()),
                lower_condition=conditions[0][0],
                upper_condition=conditions[-1][0],
                r2=f["r2"],
                adjusted_r2=f["adjusted_r2"],
                within_r2=f["within_r2"],
                adjusted_within_r2=f["adjusted_within_r2"],
                rmse=f["rmse"],
                parameter_count=len(terms) + f["g"],
                control_slopes="Shared",
                moderator_interactions="RCS",
                gradient="Average adjacent-category change",
                estimator="Survey-weighted fixed-effects WLS",
                **scalars,
            )
        )
        for j, term in enumerate(terms):
            L = np.zeros(len(terms))
            L[j] = 1
            rows["coefs"].append(
                dict(
                    variable=variable,
                    family="Personal",
                    weighting=weighting,
                    term=term,
                    **u.estimate(f, L),
                )
            )
        rows["omnibus"].append(
            dict(**common, **u.joint(f, interaction), test="Joint income RCS interactions")
        )
        rows["countries"].append(
            dict(variable=variable, family="Personal", countries=";".join(f["countries"]))
        )
        differences = {}
        for band, (lo, hi) in PersonalModeration.BANDS.items():
            change = (u.spline(hi) - u.spline(lo)) / (hi - lo)
            vectors = {}
            for name, value in conditions:
                L = np.zeros(len(terms))
                for j, b in enumerate(u.RB):
                    L[terms.index(b)] = change[j]
                    if levels is None:
                        L[terms.index(b + "_moderator")] = change[j] * value
                    elif value > 0:
                        L[terms.index(b + "_level_" + str(value))] = change[j]
                vectors[name] = L
                rows["effects"].append(
                    dict(
                        **common,
                        band=band,
                        condition=name,
                        condition_order=value,
                        n=f["n"],
                        countries=f["g"],
                        **u.estimate(f, L),
                    )
                )
            for name, value in conditions[1:]:
                L = vectors[name] - vectors[conditions[0][0]]
                differences[band, name] = L
                rows["contrasts"].append(
                    dict(
                        **common,
                        band=band,
                        condition=name,
                        comparison=name + " vs " + conditions[0][0],
                        n=f["n"],
                        countries=f["g"],
                        **u.estimate(f, L),
                    )
                )
        for name, value in conditions[1:]:
            L = differences["Income 1-5", name] - differences["Income 6-10", name]
            rows["between"].append(
                dict(
                    **common,
                    condition=name,
                    comparison=name + " vs " + conditions[0][0],
                    **u.estimate(f, L),
                )
            )
        np.savez_compressed(
            output / "models" / ("personal_" + variable + ".npz"),
            terms=np.array(terms),
            beta=f["b"],
            covariance=f["V"],
            df=f["df"],
            weighting=weighting,
        )
        print(f"Personal {variable:28s} N={f['n']:6d} G={f['g']:2d}", flush=True)
        return rows


PersonalModeration.BANDS = BANDS

"""Individual moderation and two-stage country-gradient meta-regression."""

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Results" / "Moderators"
COUNTRY = [
    ("log_gdp", "Log GDP per capita", "Economy", None),
    ("gini_mkt", "Market-income Gini", "Economy", None),
    ("gini_disp", "Disposable-income Gini", "Economy", None),
    ("abs_red", "Absolute redistribution", "Economy", None),
    ("unemployment", "Unemployment rate", "Labour markets", None),
    ("urbanization", "Urban population share", "Economy", None),
    ("v2xcl_disc", "Freedom of political discussion", "Politics", None),
    ("v2mecenefm", "Freedom from media censorship", "Politics", None),
    ("polity2", "Democracy (Polity2)", "Politics", None),
    ("national_trust", "Interpersonal trust", "Social climate", "trust"),
    ("national_gov_confidence", "Confidence in government", "Social climate", "gov_confidence"),
    ("national_civic_active", "Active civic participation", "Social climate", "civic_active"),
    ("national_competition", "Competition endorsement", "Economic beliefs", "competition"),
    ("national_ideology", "Right-wing self-placement", "Economic beliefs", "ideology"),
    ("national_pei", "Perceived effort inefficacy", "Economic beliefs", "pei"),
    ("national_fd", "Financial dissatisfaction", "Economic beliefs", "fd"),
    ("national_religion", "Importance of religion", "Culture and preferences", "religion"),
    (
        "national_rich_importance",
        "Importance of being wealthy",
        "Culture and preferences",
        "rich_importance",
    ),
    (
        "national_work_leisure",
        "Work relative to leisure",
        "Culture and preferences",
        "work_leisure",
    ),
    (
        "national_friends_family",
        "Friends relative to family",
        "Culture and preferences",
        "friends_family",
    ),
    ("national_materialism", "Materialist orientation", "Culture and preferences", "materialism"),
]
COUNTRY += [
    (variable, label, "Financial access and buffers", None)
    for variable, label, source, year, group, group2 in u.FINDEX_SPECS
]
COUNTRY += CountryContexts.NEW_COUNTRY
PERSONAL = [
    ("fd", "Financial dissatisfaction", "Economic circumstances"),
    ("pei", "Perceived effort inefficacy", "Economic beliefs"),
    ("ideology", "Right-wing self-placement", "Economic beliefs"),
    ("competition", "Competition endorsement", "Economic beliefs"),
    ("inequality_acceptance", "Acceptance of income inequality", "Economic beliefs"),
    ("individual_responsibility", "Individual responsibility", "Economic beliefs"),
    ("agency", "Perceived freedom and control", "Social / psychological"),
    ("fairness", "Others perceived as fair", "Social / psychological"),
    ("gov_confidence", "Confidence in government", "Social / psychological"),
    ("religion", "Importance of religion", "Values"),
    ("rich_importance", "Importance of being wealthy", "Values"),
    ("security_importance", "Importance of safe surroundings", "Values"),
    ("work_leisure", "Work relative to leisure", "Values"),
    ("materialism", "Materialist orientation", "Values"),
    ("poor_health", "Poor self-rated health", "Economic circumstances"),
    ("food", "Food-shortage severity", "Economic circumstances"),
    ("medical", "Medical-shortage severity", "Economic circumstances"),
    ("cash", "Cash-shortage severity", "Economic circumstances"),
    ("savings", "Savings depletion / borrowing", "Economic circumstances"),
]
CAT = [
    ("age_group", "Age", ["15-29", "30-44", "45-59", "60+"], "Demographics"),
    ("sex_group", "Sex", ["Male", "Female"], "Demographics"),
    ("education_group", "Education", ["Low", "Middle", "High"], "Demographics"),
    (
        "employment_group",
        "Employment",
        [
            "Full-time",
            "Part-time",
            "Self-employed",
            "Retired",
            "Homemaker",
            "Student",
            "Unemployed",
            "Other",
        ],
        "Demographics",
    ),
    (
        "marital_group",
        "Marital status",
        ["Married / cohabiting", "Single", "Previously married"],
        "Demographics",
    ),
    (
        "children_group",
        "Number of children",
        ["0 children", "1 child", "2 children", "3+ children"],
        "Demographics",
    ),
    (
        "settlement_group",
        "Settlement size",
        ["Under 10,000", "10,000-99,999", "100,000+"],
        "Demographics",
    ),
    (
        "trust_group",
        "Interpersonal trust",
        ["Need to be careful", "Most people can be trusted"],
        "Social attitudes",
    ),
    (
        "civic_group",
        "Civic participation",
        ["No active membership", "Active membership"],
        "Social attitudes",
    ),
]


def prepare_categories(d):
    levels = {variable: categories for variable, label, categories, section in CAT}
    d["age_group"] = pd.cut(d.age, [14, 29, 44, 59, 111], labels=levels["age_group"]).astype(object)
    d["sex_group"] = d.female.map({0: "Male", 1: "Female"})
    d["education_group"] = d.education.map({1: "Low", 2: "Middle", 3: "High"})
    d["employment_group"] = d.employment.map(dict(enumerate(levels["employment_group"], 1)))
    d["marital_group"] = d.marital.map(
        {
            1: "Married / cohabiting",
            2: "Married / cohabiting",
            3: "Previously married",
            4: "Previously married",
            5: "Previously married",
            6: "Single",
        }
    )
    d["children_group"] = pd.cut(
        d.children, [-0.5, 0.5, 1.5, 2.5, 8.5], labels=levels["children_group"]
    ).astype(object)
    d["settlement_group"] = pd.cut(
        d.town_size, [0, 3, 6, 8], labels=levels["settlement_group"]
    ).astype(object)
    d["trust_group"] = d.trust.map({0: "Need to be careful", 1: "Most people can be trusted"})
    d["civic_group"] = d.civic_active.map({0: "No active membership", 1: "Active membership"})
    return d


def write_country_summary(tables):
    a = pd.read_csv(OUT / "moderator_contrasts.csv")
    a = a.loc[a.family.eq("Country")].copy()
    models = pd.DataFrame(tables["models"])
    a = a.merge(
        models[["variable", "comparison_type", "lower_condition", "upper_condition"]],
        on="variable",
        validate="many_to_one",
    )
    loco = pd.DataFrame(tables["loco"])
    if len(loco):
        extremes = (
            loco.groupby(["variable", "band"])
            .estimate.agg(loco_min="min", loco_max="max")
            .reset_index()
        )
        a = a.merge(extremes, on=["variable", "band"], validate="one_to_one")
        a["loco_consistent_sign"] = a.loco_max.lt(0) & a.estimate.lt(0) | a.loco_min.gt(
            0
        ) & a.estimate.gt(0)
    jack = pd.DataFrame(tables["jackknife"])
    if len(jack):
        jack = jack[["variable", "band", "se", "lo", "hi", "p"]].rename(
            columns={k: "cv3j_" + k for k in ["se", "lo", "hi", "p"]}
        )
        a = a.merge(jack, on=["variable", "band"], validate="one_to_one")
    focused = a.variable.isin(["gini_disp", "abs_red"])
    a["q_fdr_distribution_six_tests"] = np.nan
    a.loc[focused, "q_fdr_distribution_six_tests"] = u.bh(a.loc[focused, "p"])
    a.to_csv(OUT / "country_moderator_summary.csv", index=False)
    raw = pd.DataFrame(tables["meta_models"])
    aligned = raw.loc[raw.variable.isin(["gini_disp", "abs_red"])].merge(
        a[["variable", "band", "estimate", "q_fdr", "q_fdr_distribution_six_tests"]].rename(
            columns={"estimate": "plus1SD_minus1SD_estimate", "q_fdr": "q_fdr_country_168"}
        ),
        on=["variable", "band"],
        validate="one_to_one",
    )
    aligned.to_csv(OUT / "focused_country_alignment.csv", index=False)
    lines = [
        "# Country moderator comparison",
        "",
        "Each country first receives an independent, original-survey-weighted income RCS (knots 1, 4, 6, 8), individual controls and HC1 sampling covariance. Income gradients are OLS slopes through all integer-position predictions in 1-10, 1-5 and 6-10.",
        "",
        "Each moderator then explains country gradients through random-effects meta-regression with REML heterogeneity and modified Knapp-Hartung t(K-p) intervals. Centered log GDP and its square adjust development; the GDP row retains its own quadratic relationship. These are the same country-gradient estimator, country-weight formula and inference used in the distributional regressions.",
        "",
        "Continuous contrasts compare country mean plus and minus one SD, bounded to observed support; executive-party contrasts compare left with right/center. National-attitude models also adjust for the corresponding personal item and its income interactions within each country.",
        "",
        f"Indicators: {a.variable.nunique()}; income-range contrasts: {len(a)}. All 168 contrasts share one BH family across both country figures. The six dedicated distributional tests retain their separate, explicitly labeled correction. Identical unadjusted estimates are not independent replications.",
        "",
        "Between-band tests meta-regress each country’s paired lower-minus-upper gradient, preserving its first-stage covariance. Because REML weights can differ, that paired estimate need not equal the difference of coefficients from two separately weighted meta-regressions.",
        "",
        f"Nominal p < .05: {int(a.p.lt(0.05).sum())}; BH q < .05: {int(a.q_fdr.lt(0.05).sum())}.",
        "",
        "| Indicator | Income range | Higher-minus-lower difference | 95% CI | p | q | Countries | N |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for _, r in a.iterrows():
        lines.append(
            f"| {r.label} | {r.band} | {r.estimate:.3f} | [{r.lo:.3f}, {r.hi:.3f}] | {r.p:.6f} | {r.q_fdr:.4f} | {int(r.countries)} | {int(r.n):,} |"
        )
    (OUT / "country_moderator_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    d = prepare_categories(
        CountryContexts.attach_country_data(u.load_data(), rebuild=REBUILD_COUNTRY_CONTEXTS).copy()
    )
    tables = {
        k: []
        for k in [
            "models",
            "coefs",
            "omnibus",
            "countries",
            "effects",
            "contrasts",
            "between",
            "loco",
            "weights",
            "controls",
            "jackknife",
            "gradients",
            "gradient_covariances",
            "meta_models",
            "meta_weights",
            "country_fits",
            "exclusions",
            "support",
        ]
    }
    failures = []

    def collect(result):
        for key, rows in result.items():
            tables[key].extend(rows)

    for variable, label, section, own in COUNTRY:
        try:
            collect(
                CountryModeration.analyze(
                    d,
                    variable,
                    label,
                    section,
                    OUT,
                    own=own,
                    binary=variable == "dpi_left_executive",
                    min_countries=MIN_COUNTRIES,
                    min_n=COUNTRY_MIN_N,
                    min_categories=COUNTRY_MIN_INCOME_CATEGORIES,
                    leave_one_out=RUN_LEAVE_ONE_COUNTRY_OUT,
                )
            )
        except Exception as error:
            failures.append(dict(variable=variable, family="Country", error=str(error)))
            print("ERROR", variable, error, flush=True)
    for variable, label, section in PERSONAL:
        try:
            collect(
                PersonalModeration.analyze(
                    d,
                    variable,
                    label,
                    section,
                    OUT,
                    equal=PERSONAL_EQUAL_COUNTRY_WEIGHT,
                    min_countries=MIN_COUNTRIES,
                )
            )
        except Exception as error:
            failures.append(dict(variable=variable, family="Personal", error=str(error)))
    for variable, label, levels, section in CAT:
        try:
            collect(
                PersonalModeration.analyze(
                    d,
                    variable,
                    label,
                    section,
                    OUT,
                    levels=levels,
                    equal=PERSONAL_EQUAL_COUNTRY_WEIGHT,
                    min_countries=MIN_COUNTRIES,
                )
            )
        except Exception as error:
            failures.append(dict(variable=variable, family="Personal", error=str(error)))
    names = {
        "models": "model_summary",
        "coefs": "regression_coefficients",
        "omnibus": "omnibus_interactions",
        "countries": "model_countries",
        "effects": "marginal_associations",
        "contrasts": "moderator_contrasts",
        "between": "between_band_moderation",
        "loco": "leave_one_country_out",
        "weights": "country_weight_diagnostics",
        "controls": "country_control_coefficients",
        "jackknife": "country_jackknife_intervals",
        "gradients": "country_gradients",
        "gradient_covariances": "country_gradient_covariances",
        "meta_models": "country_meta_regressions",
        "meta_weights": "country_meta_weights",
        "country_fits": "country_first_stage_model_fit",
        "exclusions": "country_support_exclusions",
        "support": "personal_standardization",
    }
    for key, filename in names.items():
        frame = pd.DataFrame(tables[key])
        if key == "exclusions" and frame.empty:
            frame = pd.DataFrame(
                columns=["variable", "family", "country", "n", "categories", "reason"]
            )
        if key in ["omnibus", "contrasts", "between"]:
            frame["q_fdr"] = frame.groupby("family").p.transform(u.bh)
        frame.to_csv(OUT / (filename + ".csv"), index=False)
        if "variable" in frame:
            subset = frame.loc[frame.variable.str.startswith("findex_")]
            if len(subset):
                subset.to_csv(OUT / ("findex_" + filename + ".csv"), index=False)
    pd.DataFrame(
        columns=["variable", "family", "band", "variant", "estimate", "se", "lo", "hi", "p"]
    ).to_csv(OUT / "robustness.csv", index=False)
    (OUT / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    design = dict(
        outcome="Reversed WVS6 V101, 1-10",
        income="Reported income category, not monetary income or population decile",
        country_moderators=len(COUNTRY),
        personal_moderators=len(PERSONAL) + len(CAT),
        rcs_knots=list(u.KNOTS),
        country_model="Two-stage country-gradient REML meta-regression",
        first_stage="Original survey-weighted RCS, independent country income and individual-control coefficients; HC1 covariance",
        first_stage_min_n=COUNTRY_MIN_N,
        first_stage_min_income_categories=COUNTRY_MIN_INCOME_CATEGORIES,
        second_stage="Moderator plus centered log GDP and its square; GDP row uses its own quadratic relationship",
        country_weight_formula="1/(country gradient sampling variance + REML residual heterogeneity)",
        inference="Country: modified Knapp-Hartung t(K-p); personal: country-clustered CR1 t/F(K-1)",
        personal_country_exclusions=list(u.IDEOLOGY_UNAVAILABLE_COUNTRIES),
        country_control_policy="Omit at most two wholly unavailable domains in that country; complete cases on retained controls",
        individual_controls=u.study_controls(),
        country_scaling="Equal-country mean and SD; mean +/-1 SD bounded to observed support; binary executive-party contrast",
        personal_scaling="Survey-weighted within-country SD",
        personal_model_weighting="Original V258 survey weights",
        income_ranges=BANDS,
        gradient=dict(
            country="OLS slope through integer-position RCS predictions",
            personal="Average adjacent-category change",
        ),
        fdr="Country 168 contrasts; personal separate family; full-income and paired between-band tests each have separate country-family corrections",
        between_band="REML regression of paired country-gradient differences using within-country covariance",
        robustness=dict(
            country_leave_one_out=RUN_LEAVE_ONE_COUNTRY_OUT, leave_one_out_reestimates_REML=True
        ),
        external_matching="Existing documented country-year links retained; no historical backcast",
        country_model_weighting="Original survey weights in stage one; inverse-total-variance REML weights in stage two",
    )
    (OUT / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    write_country_summary(tables)
    if failures:
        raise RuntimeError(f"{len(failures)} moderator models failed; inspect failures.json.")
    print("Complete. All 56 country and 28 personal models succeeded.", flush=True)


if __name__ == "__main__":
    main()
