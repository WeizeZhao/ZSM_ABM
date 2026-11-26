rm(list = ls())

here::i_am(file.path("code", "12_southern_whites.R"))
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
    .[zs_focal] ~ south_wh_sh_1900_1940_u19 + 
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + current_state + race + csw0(second_gen, third_gen),
    data = est_df,
    vcov = cluster ~ u19_fips
  )
  
  res2 <- feols(
    .[zs_focal] ~ south_wh_sh_1900_1940_parents + 
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + current_state + race + csw0(second_gen, third_gen),
    data = est_df,
    vcov = twoway ~ dadu17_fips + mumu17_fips
  )
  
  res3 <- feols(
    .[zs_focal] ~ south_wh_sh_1900_1940_gparents +
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + current_state + race + csw0(second_gen, third_gen),
    data = est_df,
    vcov = fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips
  )
  
  mean_x <-
    c(res1 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$south_wh_sh_1900_1940_u19)),
      res2 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$south_wh_sh_1900_1940_parents)),
      res3 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$south_wh_sh_1900_1940_gparents))) |>
    as.numeric() |>
    sprintf(fmt = "%.03f")
  
  sd_x <-
    c(res1 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$south_wh_sh_1900_1940_u19)),
      res2 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$south_wh_sh_1900_1940_parents)),
      res3 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$south_wh_sh_1900_1940_gparents))) |>
    as.numeric() |>
    sprintf(fmt = "%.03f")
  
  etable(
    res1,
    res2,
    res3,
    keep = "share",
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
      "sw_share_self_parents_gparents.tex"
    ),
    # Common args
    tex = TRUE,
    signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
    se.row = FALSE,
    replace = TRUE
  )
  
  if (zs_focal == "zs4_unif") {
  
    ##############################################################################
    # Fathers and grandfathers
    
    res1 <- feols(
      .[zs_focal] ~ south_wh_sh_1900_1940_u19 +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race),
      data = est_df,
      vcov = cluster ~ u19_fips
    )
    
    res2 <- feols(
      .[zs_focal] ~ south_wh_sh_1900_1940_dad +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race),
      data = est_df,
      vcov = cluster ~ dadu17_fips
    )
    
    res3 <- feols(
      .[zs_focal] ~ south_wh_sh_1900_1940_pgdad +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race),
      data = est_df,
      vcov = cluster ~ pgdad_fips
    )
    
    etable(
      res1,
      res2,
      res3,
      keep = "share",
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 9),
        "-Wave fixed effects" = rep("\\checkmark", 9),
        "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 3),
        "-Race fixed effects" = rep(c("", "", "\\checkmark"), 3)
      ),
      file = file.path(
        tab_dir,
        sub_dir,
        "sw_share_self_dad_pgdad.tex"
      ),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
    
    
    ##############################################################################
    # Parents and grandparents averages with controls for share of Southern Blacks and enslavement
    
    res1 <- feols(
      .[zs_focal] ~ south_wh_sh_1900_1940_u19 + south_bl_sh_1900_1940_u19 +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race, slave_dum),
      data = est_df,
      vcov = cluster ~ u19_fips
    )
    
    res2 <- feols(
      .[zs_focal] ~ south_wh_sh_1900_1940_parents + south_bl_sh_1900_1940_parents +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race, slave_dum),
      data = est_df,
      vcov = twoway ~ dadu17_fips + mumu17_fips
    )
    
    res3 <- feols(
      .[zs_focal] ~ south_wh_sh_1900_1940_gparents + south_bl_sh_1900_1940_gparents + 
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race, slave_dum),
      data = est_df,
      vcov = fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips
    )
    
    etable(
      res1,
      res2,
      res3,
      keep = "share",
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
        "sw_share_self_parents_gparents_sb_enslaved_control.tex"
      ),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
  }
}
