base_dir <- here()
tab_dir <- here("results", "tables")
fig_dir <- here("results", "figures")

source(here("code", "libraries.R"))

conflicts_prefer(
  dplyr::select,
  dplyr::count,
  dplyr::first,
  dplyr::filter,
  dplyr::summarize,
  dplyr::lag
)

options(knitr.kable.NA = "")
bar_color <- "#648FFF"

linesep <- function(x, y = character()) {
  if (!length(x))
    return(y)
  linesep(x[-length(x)], c(rep('', x[length(x)] - 1), "\\addlinespace", y))
}


fitstat_register("sd_y",
                 function(x)
                   sd(x$residuals + x$fitted.values),
                 "Dependent variable std. dev.")

fitstat_register("ncluster", function(x)
  attr(x$cov.scaled, "G"), "Num. clusters")

setFixest_etable(
  drop.section = "fixef",
  fitstat = ~ n + r2 + my + sd_y,
  digits.stats = 3,
  depvar = TRUE,
  meta.time = TRUE,
  style.tex = style.tex(
    main = "aer",
    fixef.suffix = "",
    fixef.where = "var"
  )
)

# Include number of clusters in fit statistics
set_etable_ncluster <- function() {
  setFixest_etable(
    drop.section = "fixef",
    fitstat = ~ n + r2 + ncluster + my + sd_y,
    digits.stats = 3,
    depvar = TRUE,
    meta.time = TRUE,
    style.tex = style.tex(
      main = "aer",
      fixef.suffix = "",
      fixef.where = "var"
    )
  )
}

setFixest_dict(
  c(
    "zs4_unif" = "Zero-sum index (0 to 1)",
    "zs4_hq_unif" = "Zero-sum index (0 to 1)",
    "zs4_hq1_unif" = "Zero-sum index (0 to 1)",
    "zs4_hq2_unif" = "Zero-sum index (0 to 1)",
    "zs_2statement_con_unif" = "Zero-sum index (0 to 1)",
    "trump2016" = "Voted for Trump in 2016",
    "immig_index_unif" = "Anti-immigration index",
    "redist_index_unif" = "Pro-redistribution index",
    "race_index_unif" = "Race attitudes index",
    "zs_minus_income_unif" = "Zero-sum index (0 to 1) excl. mechanical component",
    "zs_minus_ethnic_unif" = "Zero-sum index (0 to 1) excl. mechanical component",
    "zs_minus_citizen_unif" = "Zero-sum index (0 to 1) excl. mechanical component",
    "slave_dumTRUE" = "Enslaved ancestor",
    "self_mobility" = "Parents to respondent mobility",
    "dad_mobility" = "Grandparents to parents mobility",
    "mum_mobility" = "Grandparents to parents mobility",
    "pgdad_mobility" = "Great-grandpar. to grandparents mobility",
    "self_pgdad_mobility" = "Great-grandpar. to respondent mobility",
    "mgmum_mobility" = "Great-grandpar. to grandparents mobility",
    "self_mgmum_mobility" = "Great-grandpar. to respondent mobility",
    "first_genTRUE" = "Respondent immigrated",
    "second_genTRUE" = "Parent immigrated",
    "third_genTRUE" = "Grandparent immigrated",
    "occscore_b_resp_dad" = "Father to resp. occ. mobility",
    "occscore_b_dad_pgdad" = "Grandfather to father occ. mobility",
    "occscore_b_resp_pgdad" = "Grandfather to resp. occ. mobility", 
    "pc_b_resp_dad" = "Father to resp. occ. mobility (PC)",
    "pc_b_dad_pgdad" = "Grandfather to father occ. mobility (PC)",
    "pc_b_resp_pgdad" = "Grandfather to resp. occ. mobility (PC)",
    "slave_sh_1860_u19" = "Respondent's county enslaved share",
    "slave_sh_1860_dad" = "Father's county enslaved share",
    "slave_sh_1860_pgdad" = "Grandfather's county enslaved share",
    "slave_sh_1860_parents" = "Parents' counties enslaved share",
    "slave_sh_1860_gparents" = "Grandparents' counties enslaved share",
    "foreign_sh_1860_1920_u19" = "Respondent's county foreign share",
    "foreign_sh_1860_1920_dad" = "Father's county foreign share",
    "foreign_sh_1860_1920_pgdad" = "Grandfather's county foreign share",
    "foreign_sh_1860_1920_parents" = "Parents' counties foreign share",
    "foreign_sh_1860_1920_gparents" = "Grandparents' counties foreign share",
    "foreign_sh_1920_u19" = "Respondent's county foreign share",
    "foreign_sh_1920_dad" = "Father's county foreign share",
    "foreign_sh_1920_pgdad" = "Grandfather's county foreign share",
    "south_wh_sh_1900_1940_u19" = "Respondent's county southern white share",
    "south_wh_sh_1900_1940_dad" = "Father's county southern white share",
    "south_wh_sh_1900_1940_pgdad" = "Grandfather's county southern white share",
    "south_wh_sh_1900_1940_parents" = "Parents' counties southern white share",
    "south_wh_sh_1900_1940_gparents" = "Grandparents' counties southern white share",
    "south_bl_sh_1900_1940_u19" = "Respondent's county southern Black share",
    "south_bl_sh_1900_1940_parents" = "Parents' counties southern Black share",
    "south_bl_sh_1900_1940_gparents" = "Grandparents' counties southern Black share",
    "cci_u19" = "Respondent's county CCI (0 to 4)",
    "cci_dad" = "Father's county CCI (0 to 4)",
    "cci_parents" = "Parents' counties CCI (0 to 4)",
    "cci_gparents" = "Grandparents' counties CCI (0 to 4)",
    "cci_pgdad" = "Grandfather's county CCI (0 to 4)",
    "1945" = "1945-1949",
    "1950" = "1950-1954",
    "1955" = "1955-1959",
    "1960" = "1960-1964",
    "1965" = "1965-1969",
    "1970" = "1970-1974",
    "1975" = "1975-1979",
    "1980" = "1980-1984",
    "1985" = "1985-1989",
    "1990" = "1990-1994",
    "1995" = "1995-1999",
    "2000" = "2000-2004",
    "year_bin" = "Birth cohorts",
    "zs_incentivized_someTRUE" = "Correct on incentivized ZS question",
    "petitionyesTRUE" = "Supports petition",
    "donation_1000" = "Donation amount ($1000s)",
    "donation_anyTRUE" = "Donated"
  )
)

get_sub_dir <- function(zs_focal) {
  if (zs_focal %in% c("zs4_unif", "zs4_z")) {
    sub_dir <- "baseline"
  } else if (zs_focal %in% c("zs4_hq1_unif", "zs4_hq1_z")) {
    sub_dir <- "hq1"
  } else if (zs_focal %in% c("zs4_hq2_unif", "zs4_hq2_z")) {
    sub_dir <- "hq2"
  } else if (zs_focal %in% c("zs_2statement_con_unif", "zs_2statement_con_z")) {
    sub_dir <- "2statement"
  }
  
  return(sub_dir)
}
