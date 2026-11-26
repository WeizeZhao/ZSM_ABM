rm(list = ls())

here::i_am(file.path("code", "11_county_foreign_share.R"))
library(here)
source(here("code", "config.R"))

# Include number of clusters in fit statistics
set_etable_ncluster()

################################################################################
# Load survey data

est_df <- read_parquet(here("data", "analysis", "analysis_county.parquet")) |>
  mutate(
    pgdad_yob = coalesce(pgdad_yob_d, pgdad_yob_a, pgdad_yod - pgdad_aod,2020-pgdad_age),
    mgdad_yob = coalesce(mgdad_yob_d, mgdad_yob_a, mgdad_yod - mgdad_aod,2020-mgdad_age),
    pgmum_yob = coalesce(pgmum_yob_d, pgmum_yob_a, pgmum_yod - pgmum_aod,2020-pgmum_age),
    mgmum_yob = coalesce(mgmum_yob_d, mgmum_yob_a, mgmum_yod - mgmum_aod,2020-mgmum_age),
    pgdad_grownup_1870_1920 = pgdad_yob > 1870 & pgdad_yob < 1920,
    mgdad_grownup_1870_1920 = mgdad_yob > 1870 & mgdad_yob < 1920,
    pgmum_grownup_1870_1920 = pgmum_yob > 1870 & pgmum_yob < 1920,
    mgmum_grownup_1870_1920 = mgmum_yob > 1870 & mgmum_yob < 1920
  )

################################################################################
# Loop over ZS measures

for (zs_focal in c("zs4_unif", "zs4_hq1_unif", "zs4_hq2_unif")) {
  
  sub_dir <- get_sub_dir(zs_focal)
  
  ################################################################################
  # Parents and grandparents averages, with controls for vertical transmission
  
  res1 <- feols(
    .[zs_focal] ~ foreign_sh_1860_1920_u19 + 
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + race + born_us + democrat + hhincome + education + current_state + csw0(second_gen, third_gen),
    data = est_df,
    vcov = cluster ~ u19_fips
  )
  
  res2 <- feols(
    .[zs_focal] ~ foreign_sh_1860_1920_parents + 
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + race + born_us + democrat + hhincome + education + current_state + csw0(second_gen, third_gen),
    data = est_df,
    vcov = twoway ~ dadu17_fips + mumu17_fips
  )
  
  res3 <- feols(
    .[zs_focal] ~ foreign_sh_1860_1920_gparents + 
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + race + born_us + democrat + hhincome + education + current_state + csw0(second_gen, third_gen),
    data = est_df,
    vcov = fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips
  )
  
  mean_x <-
    c(res1 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_u19)),
      res2 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_parents)),
      res3 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_gparents))) |>
    as.numeric() |>
    sprintf(fmt = "%.03f")
  
  sd_x <-
    c(res1 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_u19)),
      res2 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_parents)),
      res3 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_gparents))) |>
    as.numeric() |>
    sprintf(fmt = "%.03f")
  
  etable(
    res1, res2, res3,
    keep = c("foreign share"),
    extralines = list(
      "-Demographic controls" = rep("\\checkmark", 9),
      "-Wave fixed effects" = rep("\\checkmark", 9),
      "-State fixed effects" = rep("\\checkmark", 9),
      "-Race fixed effects" = rep("\\checkmark", 9),
      "-Child of immigrant" = rep(c("", "\\checkmark", "\\checkmark"), 3),
      "-Grandchild of immigrant" = rep(c("", "", "\\checkmark"), 3),
      "_Indep. variable mean" = mean_x,
      "_Indep. variable std. dev." = sd_x
    ),
    file = file.path(tab_dir, sub_dir, "foreign_share_1860_1920_self_parents_gparents_immigrant_control.tex"),
    # Common args
    tex = TRUE,
    signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
    se.row = FALSE,
    replace = TRUE
  )
  
  if (zs_focal == "zs4_unif") {
  
    #################################################################################
    # Only respondents whose grandparents grew up between 1870 - 1920
    
    est_df_grownup <- est_df |>
      filter(
        pgdad_grownup_1870_1920 | 
        mgdad_grownup_1870_1920 | 
        pgmum_grownup_1870_1920 | 
        mgmum_grownup_1870_1920
      )
    
    res1 <- feols(
      zs4_unif ~ foreign_sh_1860_1920_u19 +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + race + born_us + democrat + hhincome + education + current_state + csw0(second_gen, third_gen),
      data = est_df_grownup,
      vcov = cluster ~ u19_fips
    )
  
    res2 <- feols(
      zs4_unif ~ foreign_sh_1860_1920_parents +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + race + born_us + democrat + hhincome + education + current_state + csw0(second_gen, third_gen),
      data = est_df_grownup,
      vcov = twoway ~ dadu17_fips + mumu17_fips
    )
  
    res3 <- feols(
      zs4_unif ~ foreign_sh_1860_1920_gparents +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + race + born_us + democrat + hhincome + education + current_state + csw0(second_gen, third_gen),
      data = est_df_grownup,
      vcov = fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips
    )
  
    mean_x <-
      c(res1 |> sapply(\(x) mean(est_df_grownup[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_u19)),
        res2 |> sapply(\(x) mean(est_df_grownup[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_parents)),
        res3 |> sapply(\(x) mean(est_df_grownup[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_gparents))) |>
      as.numeric() |>
      sprintf(fmt = "%.03f")
  
    sd_x <-
      c(res1 |> sapply(\(x) sd(est_df_grownup[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_u19)),
        res2 |> sapply(\(x) sd(est_df_grownup[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_parents)),
        res3 |> sapply(\(x) sd(est_df_grownup[x$obs_selection$obsRemoved,]$foreign_sh_1860_1920_gparents))) |>
      as.numeric() |>
      sprintf(fmt = "%.03f")
  
    etable(
      res1, res2, res3,
      keep = c("foreign share"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 9),
        "-Wave fixed effects" = rep("\\checkmark", 9),
        "-State fixed effects" = rep("\\checkmark", 9),
        "-Race fixed effects" = rep("\\checkmark", 9),
        "-Child of immigrant" = rep(c("", "\\checkmark", "\\checkmark"), 3),
        "-Grandchild of immigrant" = rep(c("", "", "\\checkmark"), 3),
        "_Indep. variable mean" = mean_x,
        "_Indep. variable std. dev." = sd_x
      ),
      file = file.path(tab_dir, sub_dir, "foreign_share_1860_1920_self_parents_gparents_grownup18701920.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
  }
}
