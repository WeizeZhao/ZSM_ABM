rm(list = ls())

here::i_am(file.path("code", "06_race_enslavement.R"))
library(here)
source(here("code", "config.R"))

################################################################################
# Load survey data

df <- read_parquet(here("data", "analysis", "analysis.parquet"))

################################################################################
# Loop over ZS measures

for (zs_focal in c("zs4_unif", "zs4_hq1_unif", "zs4_hq2_unif")) {
  
  sub_dir <- get_sub_dir(zs_focal)
  
  ##############################################################################
  # Table: Race
  
  res <- feols(
    .[zs_focal] ~ i(race, ref = "European American/White")
    + female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + csw0(current_state, born_town^born_state),
    data = df |>
      mutate(
        race = as_factor(race),
        born_town = na_if(born_town, "")
      ),
    vcov = "hetero"
  )
  
  etable(
    res,
    drop = c("age", "female"),
    dict = c(
      "race$=$AfricanAmerican/Black" = "African American/Black",
      "race$=$AmericanIndianorAlaskaNative" = "American Indian or Alaska Native",
      "race$=$Asian/AsianAmerican" = "Asian/Asian American",
      "race$=$Hispanic/Latino" = "Hispanic/Latino",
      "race$=$NativeHawaiianorOtherPacificIslander" = "Native Hawaiian or Other Pacific Islander",
      "race$=$Other" = "Other race"
    ),
    extralines = list(
      "-Demographic controls" = rep("\\checkmark", 3),
      "-Wave fixed effects" = rep("\\checkmark", 3),
      "-State fixed effects" = c("", rep("\\checkmark", 2)),
      "-Birth town fixed effects" = c(rep("", 2), rep("\\checkmark", 1))
    ),
    file = file.path(tab_dir, sub_dir, "race.tex"),
    # Common args
    tex = TRUE,
    signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
    se.row = FALSE,
    replace = TRUE
  )
  
  ##############################################################################
  # Table: enslavement, all races
  
  est_df <- df |>
    filter(!is.na(get(zs_focal))) |>
    mutate(
      race3 = case_when(
        race == 1 ~ "Black only",
        race == 4 ~ "White only",
        race != 4 & race != 1 ~ "Latino, Indig., Asian, other"
      )
    )
  
  indep_vars <- c("slave_dum")
  
  res <- feols(
    .[zs_focal] ~ .[indep_vars] + female*age + female*age^2 +
      i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + race + born_us + democrat + hhincome + education + csw0(current_state),
    data = est_df,
    vcov = "hetero",
    fsplit = ~ race3
  )
  
  mean_x <- c(
    est_df |> filter(race3 == "Black only") |> summarize(mean(slave_dum, na.rm = T)),
    est_df |> filter(race3 == "Latino, Indig., Asian, other") |> summarize(mean(slave_dum, na.rm = T)),
    est_df |> filter(race3 == "White only") |> summarize(mean(slave_dum, na.rm = T)),
    est_df |> summarize(mean(slave_dum, na.rm = T))
  ) |>
    as.numeric() |>
    sprintf(fmt = "%.03f")
  
  sd_x <- c(
    est_df |> filter(race3 == "Black only") |> summarize(sd(slave_dum, na.rm = T)),
    est_df |> filter(race3 == "Latino, Indig., Asian, other") |> summarize(sd(slave_dum, na.rm = T)),
    est_df |> filter(race3 == "White only") |> summarize(sd(slave_dum, na.rm = T)),
    est_df |> summarize(sd(slave_dum, na.rm = T))
  ) |>
    as.numeric() |>
    sprintf(fmt = "%.03f")
  
  etable(
    res[3:8], res[1:2],
    keep = c("Enslaved"),
    extralines = list(
      "-Demographic controls" = rep("\\checkmark", 8),
      "-Wave fixed effects" = rep("\\checkmark", 8),
      "-Race fixed effects" = c(rep("--", 2), c("\\checkmark", "\\checkmark"), rep("--", 2), c("\\checkmark", "\\checkmark")),
      "-State fixed effects" = rep(c("", "\\checkmark"), 4),
      "_Indep. variable mean" = rep(mean_x, each = 2),
      "_Indep. variable std. dev." = rep(sd_x, each = 2)
    ),
    headers = list(
      ":_:" = list(
        "Black only" = 2,
        "Latino, Indig., Asian, other" = 2,
        "White only" = 2,
        "Full sample" = 2
      )
    ),
    file = file.path(tab_dir, sub_dir, "enslaved.tex"),
    # Common args
    tex = TRUE,
    signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
    se.row = FALSE,
    replace = TRUE
  )
  
  if (zs_focal == "zs4_unif") {
  
    ##############################################################################
    # Table: Race with enslavement controls
    
    res1 <- feols(
      .[zs_focal] ~ i(race, ref = "European American/White") +
        sw0(slave_dum) +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + current_state,
      data = df |>
        mutate(
          race = as_factor(race),
          born_town = na_if(born_town, ""),
          slave_episode_other = slave_episode_oth != ""
        ) |>
        filter(!is.na(slave)),
      vcov = "hetero"
    )
    
    res2 <- feols(
      .[zs_focal] ~ i(race, ref = "European American/White") +
        sw0(slave_dum, slave_episode_african) +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + current_state,
      data = df |>
        mutate(
          race = as_factor(race),
          born_town = na_if(born_town, ""),
          slave_episode_other = slave_episode_oth != ""
        ) |>
        filter(!is.na(slave), wave >= 5),
      vcov = "hetero"
    )
    
    etable(
      res1[[1]],
      res1[[2]],
      res2[[1]],
      res2[[2]],
      res2[[3]],
      drop = c("age", "female"),
      dict = c(
        "race$=$AfricanAmerican/Black" = "African American/Black",
        "race$=$AmericanIndianorAlaskaNative" = "American Indian or Alaska Native",
        "race$=$Asian/AsianAmerican" = "Asian/Asian American",
        "race$=$Hispanic/Latino" = "Hispanic/Latino",
        "race$=$NativeHawaiianorOtherPacificIslander" = "Native Hawaiian or Other Pacific Islander",
        "race$=$Other" = "Other race",
        "slave_episode_african" = "Enslavement of African descendants",
        "slave_episode_holocaust" = "Holocaust",
        "slave_episode_indentured" = "Indentured servants",
        "slave_episode_internment" = "Internment of Japanese-Americans",
        "slave_episode_native" = "Native American enslavement",
        "slave_episode_war" = "War prisoner",
        "slave_episode_none" = "No enslavement",
        "slave_episode_otherTRUE" = "Other enslavement episode",
        "slave_episode_notknow" = "Don't know"
      ),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 5),
        "-Wave fixed effects" = rep("\\checkmark", 5),
        "-State fixed effects" = rep("\\checkmark", 5)
      ),
      file = file.path(tab_dir, sub_dir, "race_enslaved_control.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
    
    ##############################################################################
    # Table: by episode of slavery
    
    est_df <- df |> filter(!is.na(get(zs_focal)))
    indep_vars <- c("slave_episode_african", "slave_episode_holocaust", "slave_episode_indentured",
                    "slave_episode_internment", "slave_episode_native", "slave_episode_war")
    
    res <- feols(
      .[zs_focal] ~ sw(.[paste0(indep_vars, collapse = ",")]) + female*age + female*age^2 +
        i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + race + born_us + democrat + hhincome + education + current_state,
      data = est_df,
      vcov = "hetero"
    )
    
    mean_x <- est_df |>
      summarize(
        across(all_of(indep_vars), \(x) mean(x, na.rm = T))
      ) |>
      as.numeric() |>
      sprintf(fmt = "%.03f")
    
    sd_x <- est_df |>
      summarize(
        across(all_of(indep_vars), \(x) sd(x, na.rm = T))
      ) |>
      as.numeric() |>
      sprintf(fmt = "%.03f")
    
    etable(
      res,
      keep = c("African", "Holocaust", "Indentured", "Internment", "Native", "War"),
      dict = c(
        "slave_episode_african" = "Enslavement of African descendants",
        "slave_episode_holocaust" = "Holocaust",
        "slave_episode_indentured" = "Indentured servants",
        "slave_episode_internment" = "Internment of Japanese-Americans",
        "slave_episode_native" = "Native American enslavement",
        "slave_episode_war" = "War prisoner"
      ),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 6),
        "-Wave fixed effects" = rep("\\checkmark", 6),
        "-Race fixed effects" =  rep("\\checkmark", 6),
        "-State fixed effects" = rep("\\checkmark", 6),
        "_Indep. variable mean" = mean_x,
        "_Indep. variable std. dev." = sd_x
      ),
      file = file.path(tab_dir, sub_dir, "enslaved_episode.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
  }
}
