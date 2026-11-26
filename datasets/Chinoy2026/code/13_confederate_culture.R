rm(list = ls())

here::i_am(file.path("code", "13_confederate_culture.R"))
library(here)
source(here("code", "config.R"))

# Include number of clusters in fit statistics
set_etable_ncluster()

################################################################################
# Load survey data

est_df <- read_parquet(here("data", "analysis", "analysis_county.parquet"))

################################################################################
# Loop over ZS measures

for (zs_focal in c("zs4_unif", "zs4_hq1_unif", "zs4_hq2_unif")) {
  
  sub_dir <- get_sub_dir(zs_focal)
  
  ##############################################################################
  # Parents and grandparents averages
  
  res1 <- feols(
    .[zs_focal] ~ cci_u19 + 
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + csw0(current_state, race),
    data = est_df,
    vcov = cluster ~ u19_fips
  )
  
  res2 <- feols(
    .[zs_focal] ~ cci_parents +
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + csw0(current_state, race),
    data = est_df,
    vcov = twoway ~ dadu17_fips + mumu17_fips
  )
  
  res3 <- feols(
    .[zs_focal] ~ cci_gparents + 
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + csw0(current_state, race),
    data = est_df,
    vcov = fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips
  )
  
  mean_x <-
    c(res1 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$cci_u19)),
      res2 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$cci_parents)),
      res3 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$cci_gparents))) |>
    as.numeric() |>
    sprintf(fmt = "%.03f")
  
  sd_x <-
    c(res1 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$cci_u19)),
      res2 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$cci_parents)),
      res3 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$cci_gparents))) |>
    as.numeric() |>
    sprintf(fmt = "%.03f")
  
  etable(
    res1,
    res2,
    res3,
    keep = "CCI",
    extralines = list(
      "-Demographic controls" = rep("\\checkmark", 9),
      "-Wave fixed effects" = rep("\\checkmark", 9),
      "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 3),
      "-Race fixed effects" = rep(c("", "", "\\checkmark"), 3),
      "_Indep. variable mean" = mean_x,
      "_Indep. variable std. dev." = sd_x
    ),
    file = file.path(
      tab_dir,
      sub_dir,
      "cci_self_parents_gparents.tex"
    ),
    # Common args
    tex = TRUE,
    signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
    se.row = FALSE,
    replace = TRUE
  )
  
  if (zs_focal == "zs4_unif") {
    ############################################################################
    # Fathers and grandfathers
    
    res1 <- feols(
      .[zs_focal] ~ cci_u19 +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race),
      data = est_df,
      vcov = cluster ~ u19_fips
    )
    
    res2 <- feols(
      .[zs_focal] ~ cci_dad +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race),
      data = est_df,
      cluster = ~ dadu17_fips
    )
    
    res3 <- feols(
      .[zs_focal] ~ cci_pgdad +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race),
      data = est_df,
      cluster = ~ pgdad_fips
    )
    
    etable(
      res1,
      res2,
      res3,
      keep = "CCI",
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 9),
        "-Wave fixed effects" = rep("\\checkmark", 9),
        "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 3),
        "-Race fixed effects" = rep(c("", "", "\\checkmark"), 3)
      ),
      file = file.path(
        tab_dir,
        sub_dir,
        "cci_self_dad_pgdad.tex"
      ),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
    
    ############################################################################
    # White and Black respondents separately
    
    res1 <- feols(
      .[zs_focal] ~ cci_u19 +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + current_state,
      data = est_df |> filter(race == 4 | race == 1),
      split = ~ race,
      vcov = cluster ~ u19_fips
    )
    
    res2 <- feols(
      .[zs_focal] ~ cci_parents +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + current_state,
      data = est_df |> filter(race == 4 | race == 1),
      split = ~ race,
      vcov = twoway ~ dadu17_fips + mumu17_fips
    )
    
    res3 <- feols(
      .[zs_focal] ~ cci_gparents +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + current_state,
      data = est_df |> filter(race == 4 | race == 1),
      split = ~ race,
      vcov = fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips
    )
    
    etable(
      res1[1],
      res2[1],
      res3[1],
      res1[2],
      res2[2],
      res3[2],
      headers = list(
        ":_:" = list("Black" = 3, "White" = 3)
      ),
      keep = "CCI",
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 6),
        "-Wave fixed effects" = rep("\\checkmark", 6),
        "-State fixed effects" = rep("\\checkmark", 6)
      ),
      file = file.path(
        tab_dir,
        sub_dir,
        "cci_race.tex"
      ),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE,
      fitstat = ~ n + r2
    )
    
    ############################################################################
    # Parents and grandparents with enslaved ancestor control
    
    res1 <- feols(
      .[zs_focal] ~ cci_u19 +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race, slave_dum),
      data = est_df,
      vcov = cluster ~ u19_fips
    )
    
    res2 <- feols(
      .[zs_focal] ~ cci_parents +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race, slave_dum),
      data = est_df,
      vcov = twoway ~ dadu17_fips + mumu17_fips
    )
    
    res3 <- feols(
      .[zs_focal] ~ cci_gparents +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race, slave_dum),
      data = est_df,
      vcov = fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips
    )
    
    etable(
      res1,
      res2,
      res3,
      keep = "CCI",
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 12),
        "-Wave fixed effects" = rep("\\checkmark", 12),
        "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark", "\\checkmark"), 3),
        "-Race fixed effects" = rep(c("", "", "\\checkmark", "\\checkmark"), 3),
        "-Enslaved ancestor" = rep(c("", "", "", "\\checkmark"), 3)
      ),
      file = file.path(
        tab_dir,
        sub_dir,
        "cci_self_parents_gparents_enslaved_control.tex"
      ),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
  }
}
