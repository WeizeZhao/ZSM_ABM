rm(list = ls())

here::i_am(file.path("code", "00_make_analysis_data.R"))
library(here)
source(here("code", "config.R"))

################################################################################
# Read data and define some variables

df <- read_dta(here("data", "raw", "zs_survey_aer.dta")) |>
  # Sample restriction
  filter(
    complete == 1,
    duration >= 600
  ) |>
  mutate(
    female = male == 0,
    attention_correct = replace_na(attention_correct, 0),
    attcheck = replace_na(attcheck, 0),
    accumulation_rev = 6 - accumulation,
    increase_immig_rev = 6 - increase_immig,
    success_control = 6 - success_nocontrol,
    wvs_0s_rev = 11 - wvs_0s,
    tax_rich_minus_poor = tax_rich - tax_poor,
    
    # Define immigrant and ancestor foreign born variables
    first_gen = born_us == 0,
    
    dad_us = ifelse(wave < 5, dadborn_us, dadu17_us),
    mum_us = ifelse(wave < 5, mumborn_us, mumu17_us),
    dad_us_dk = dad_us == 99,
    mum_us_dk = mum_us == 99,
    pgdad_us_dk = pgdad_us == 99,
    pgmum_us_dk = pgmum_us == 99,
    mgdad_us_dk = mgdad_us == 99,
    mgmum_us_dk = mgmum_us == 99,
    dad_immigrated = ifelse(dad_us == 99, NA, first_gen == FALSE & dad_us == 0),
    mum_immigrated = ifelse(mum_us == 99, NA, first_gen == FALSE & mum_us == 0),
    pgdad_immigrated = ifelse(pgdad_us == 99, NA, first_gen == FALSE & dad_immigrated == FALSE & pgdad_us == 0),
    pgmum_immigrated = ifelse(pgmum_us == 99, NA, first_gen == FALSE & dad_immigrated == FALSE & pgmum_us == 0),
    mgdad_immigrated = ifelse(mgdad_us == 99, NA, first_gen == FALSE & mum_immigrated == FALSE & mgdad_us == 0),
    mgmum_immigrated = ifelse(mgmum_us == 99, NA, first_gen == FALSE & mum_immigrated == FALSE & mgmum_us == 0),
    share_foreign_parents = ifelse(
      dad_us == 99 & mum_us == 99,
      NA,
      ((dad_us == 0) + (mum_us == 0)) / ((dad_us != 99) + (mum_us != 99))
    ),
    share_foreign_gparents = ifelse(
      pgdad_us == 99 & pgmum_us == 99 & mgdad_us == 99 & mgmum_us == 99,
      NA,
      ((pgdad_us == 0) + (pgmum_us == 0) + (mgdad_us == 0) + (mgmum_us == 0)) / ((pgdad_us != 99) + (pgmum_us != 99) + (mgdad_us != 99) + (mgmum_us != 99)
      )
    ),
    
    slave_dum = slave == 1,
    trust_dum = ifelse(trust == 3, NA, trust == 1),
    
    across(ends_with("relincome"), \(x) na_if(x, 99)),
    self_mobility = now_relincome - u18_relincome,
    dad_mobility = u18_relincome - dad_relincome,
    mum_mobility = u18_relincome - mum_relincome,
    pgdad_mobility = dad_relincome - pgdad_relincome,
    mgmum_mobility = mum_relincome - mgmum_relincome,
    self_dad_mobility = now_relincome - dad_relincome,
    self_pgdad_mobility = now_relincome - pgdad_relincome,
    self_mgmum_mobility = now_relincome - mgmum_relincome
  ) |>
  rowwise() |>
  mutate(
    second_gen = ifelse(is.na(dad_immigrated) & is.na(mum_immigrated), NA, any(dad_immigrated, mum_immigrated, na.rm = TRUE)),
    share_immigrated_parents = ifelse(
      is.na(dad_immigrated) & is.na(mum_immigrated),
      NA,
      sum(dad_immigrated, mum_immigrated, na.rm = T) / sum(!is.na(dad_immigrated), !is.na(mum_immigrated))
    ),
    third_gen = ifelse(
      is.na(pgdad_immigrated) & is.na(pgmum_immigrated) & is.na(mgdad_immigrated) & is.na(mgmum_immigrated),
      NA,
      !second_gen & any(pgdad_immigrated, pgmum_immigrated, mgdad_immigrated, mgmum_immigrated, na.rm = TRUE)
    ),
    share_immigrated_gparents = ifelse(
      is.na(pgdad_immigrated) & is.na(pgmum_immigrated) & is.na(mgdad_immigrated) & is.na(mgmum_immigrated),
      NA,
      sum(pgdad_immigrated, pgmum_immigrated, mgdad_immigrated, mgmum_immigrated, na.rm = T) / sum(!is.na(pgdad_immigrated), !is.na(pgmum_immigrated), !is.na(mgdad_immigrated), !is.na(mgmum_immigrated))
    )
  ) |>
  ungroup() |>
  # in wave 7, we kicked out those failing the attention trap
  filter(wave != 7 | attention_correct)

################################################################################
# Flag "inconsistent" respondents

df <- df |>
  # If we have the 2-statement versions of the questions, define some
  # variables for being "inconsistent" across the two formulations of the question
  mutate(
    ethnic_inconsistent = ((ethnic_0s == 5) & (ethnic_0s_2statement == 1)) | ((ethnic_0s == 1) & (ethnic_0s_2statement == 4)),
    trade_inconsistent = ((trade_0s == 5) & (trade_0s_2statement == 1)) | ((trade_0s == 1) & (trade_0s_2statement == 4)),
    citizen_inconsistent = ((citizen_0s == 5) & (citizen_0s_2statement == 1)) | ((citizen_0s == 1) & (citizen_0s_2statement == 4)),
    income_inconsistent = ((income_0s == 5) & (wealth_0s_2statement == 1)) | ((income_0s == 1) & (wealth_0s_2statement == 4)),
    any_2statement_inconsistent = ethnic_inconsistent | trade_inconsistent | citizen_inconsistent | income_inconsistent,
    
    across(
      c(ethnic_0s_2statement, trade_0s_2statement, citizen_0s_2statement, wealth_0s_2statement),
      list(consistent = \(x) ifelse(any_2statement_inconsistent, NA, x))
    )
  )

################################################################################
# Flag inattentive respondents

df <- df |>
  group_by(wave) |>
  mutate(
    # > 90th percentile in extreme or middle responses
    extreme_response_flag = ifelse(
      is.na(extreme_response_score), TRUE, extreme_response_score > quantile(extreme_response_score, .9, na.rm = T)),
    middle_response_flag = ifelse(
      is.na(middle_response_score), TRUE, middle_response_score > quantile(middle_response_score, .9, na.rm = T))
  ) |>
  ungroup()

df <- df |>
  mutate(
    lq1 = (attcheck == 0) | extreme_response_flag | middle_response_flag,
    lq2 = (attcheck == 0) | (attention_correct == 0) | extreme_response_flag | middle_response_flag,
    ethnic_0s_hq1 = ifelse(lq1, NA, ethnic_0s),
    trade_0s_hq1 = ifelse(lq1, NA, trade_0s),
    citizen_0s_hq1 = ifelse(lq1, NA, citizen_0s),
    income_0s_hq1 = ifelse(lq1, NA, income_0s),
    ethnic_0s_hq2 = ifelse(lq2, NA, ethnic_0s),
    trade_0s_hq2 = ifelse(lq2, NA, trade_0s),
    citizen_0s_hq2 = ifelse(lq2, NA, citizen_0s),
    income_0s_hq2 = ifelse(lq2, NA, income_0s)
  )

mean(df$lq1)
mean(df$lq2)

################################################################################
# Make index measures using PCA

index_definitions <- list(
  "zs4" = c("ethnic_0s", "trade_0s","citizen_0s", "income_0s"),
  "zs4_hq1" = c("ethnic_0s_hq1", "trade_0s_hq1","citizen_0s_hq1", "income_0s_hq1"),
  "zs4_hq2" = c("ethnic_0s_hq2", "trade_0s_hq2","citizen_0s_hq2", "income_0s_hq2"),
  
  "zs_minus_ethnic" = c("trade_0s", "citizen_0s", "income_0s"),
  "zs_minus_citizen" = c("ethnic_0s", "trade_0s", "income_0s"),
  "zs_minus_income" = c("ethnic_0s", "trade_0s", "citizen_0s"),
  
  "zs_hq1_minus_ethnic" = c("trade_0s_hq1", "citizen_0s_hq1", "income_0s_hq1"),
  "zs_hq1_minus_citizen" = c("ethnic_0s_hq1", "trade_0s_hq1", "income_0s_hq1"),
  "zs_hq1_minus_income" = c("ethnic_0s_hq1", "trade_0s_hq1", "citizen_0s_hq1"),
  
  "zs_hq2_minus_ethnic" = c("trade_0s_hq2", "citizen_0s_hq2", "income_0s_hq2"),
  "zs_hq2_minus_citizen" = c("ethnic_0s_hq2", "trade_0s_hq2", "income_0s_hq2"),
  "zs_hq2_minus_income" = c("ethnic_0s_hq2", "trade_0s_hq2", "citizen_0s_hq2"),
  
  "zs_2statement" = c("ethnic_0s_2statement",
                      "trade_0s_2statement",
                      "citizen_0s_2statement",
                      "wealth_0s_2statement"),
  
  "zs_2statement_con" = c("ethnic_0s_2statement_consistent",
                          "trade_0s_2statement_consistent",
                          "citizen_0s_2statement_consistent",
                          "wealth_0s_2statement_consistent"),
  
  "zs_2statement_minus_ethnic" = c("trade_0s_2statement_consistent",
                                  "citizen_0s_2statement_consistent",
                                   "wealth_0s_2statement_consistent"),
  "zs_2statement_minus_citizen" = c("ethnic_0s_2statement_consistent",
                                    "trade_0s_2statement_consistent",
                                    "wealth_0s_2statement_consistent"),
  "zs_2statement_minus_income" = c("ethnic_0s_2statement_consistent",
                                   "trade_0s_2statement_consistent",
                                   "citizen_0s_2statement_consistent"),
  
  "mobility" = c("poor_1qt", "poor_2qt", "poor_3qt", "poor_4qt", "poor_5qt"),
  "redist_index" = c("tax_rich_minus_poor", "uni_health", "accumulation_rev", "gov_incomepoor", "gov_outcome", "gov_opportunity"),
  "race_index" = c("racism", "poc_slavery"),
  "immig_index" = c("increase_immig_rev", "am_born"),
  "women_index" = c("women_hire", "women_discrimination"),
  "luck_effort" = c("chance_success", "effort_past", "success_control"),
  "universalism"= c("universalism_org_close", "universalism_us_close")
)

pca_res <- tibble()

for (name in names(index_definitions)) {
  vars <- index_definitions[[name]]
  fml <- as.formula(paste0("~ ", paste0(vars, collapse = "+")))
  
  res <- prcomp(
    fml,
    center = TRUE,
    scale = TRUE,
    data = df
  )
  
  if (
    all(res$rotation[, 1] < 0)) {
    df[[name]] <- -1*predict(res, df |> select(all_of(vars)))[, 1]
    res$rotation <- -1*res$rotation
  } else {
    df[[name]] <- predict(res, df |> select(all_of(vars)))[, 1]
  }
  
  res$rotation |>
    as_tibble(rownames = "variable") |>
    mutate(
      name = name,
      eigen1 = factoextra::get_eigenvalue(res)[1, 1],
      eigen2 = factoextra::get_eigenvalue(res)[2, 1],
      var1 = factoextra::get_eigenvalue(res)[1, 2],
      var2 = factoextra::get_eigenvalue(res)[2, 2],
      kmo  = ifelse(name == "mobility",NA, df |> select(all_of(vars)) |> drop_na() |> KMO() |> pluck("KMO")),
      cronbach = ifelse(name == "mobility",NA, df |> select(all_of(vars)) |> drop_na() |> cronbach.alpha() |> pluck("alpha"))
    ) |>
    bind_rows(pca_res) -> pca_res
}

# Make sure the PC measures are oriented the right way
if (cor(df$mobility, df$poor_5qt, use = "pairwise.complete.obs") < 0) {
  df$mobility <- df$mobility * -1
  pca_res[pca_res$name == "mobility", c("PC1", "PC2", "PC3", "PC4")] <-
    pca_res[pca_res$name == "mobility", c("PC1", "PC2", "PC3", "PC4")] * -1
}

if (cor(df$universalism, df$universalism_us_far, use = "pairwise.complete.obs") < 0) {
  df$universalism <- df$universalism * -1
}

stopifnot(cor(df$zs4, df$income_0s, use = "pairwise.complete.obs") > 0)
stopifnot(cor(df$zs_minus_ethnic, df$income_0s, use = "pairwise.complete.obs") > 0)
stopifnot(cor(df$zs_minus_citizen, df$income_0s, use = "pairwise.complete.obs") > 0)
stopifnot(cor(df$zs_minus_income, df$income_0s, use = "pairwise.complete.obs") > 0)
stopifnot(cor(df$redist_index, df$uni_health, use = "pairwise.complete.obs") > 0)
stopifnot(cor(df$race_index, df$racism, use = "pairwise.complete.obs") > 0)
stopifnot(cor(df$immig_index, df$increase_immig_rev, use = "pairwise.complete.obs") > 0)
stopifnot(cor(df$women_index, df$women_hire, use = "pairwise.complete.obs") > 0)
stopifnot(cor(df$universalism, df$universalism_us_far, use = "pairwise.complete.obs") > 0)

variable_dict <- c(
  "Women experience discrimination" = "women_discrimination",
  "Women should be given hiring preference" = "women_hire",
  "Important for being American: Born in U.S." = "am_born",
  "Disagree with increasing immigration" = "increase_immig_rev",
  "Rich pay too little tax minus poor pay too little" = "tax_rich_minus_poor",
  "Universal healthcare" = "uni_health",
  "Disagree with allowing wealth accumulation" = "accumulation_rev",
  "Gov. should spend on income support for poor" = "gov_incomepoor",
  "Gov. should equalize outcome" = "gov_outcome",
  "Gov. should equalize opportunity" = "gov_opportunity",
  "Racism is a problem" = "racism",
  "Slavery makes it hard for Blacks to escape poverty" = "poc_slavery",
  "Disagree with success in life is outside one's control" = "success_control",
  "In the U.S. everybody can be economically successful" = "chance_success",
  "Hard work and effort have paid off" = "effort_past",
  "Poor family to 1st quintile" = "poor_1qt",
  "Poor family to 2nd quintile" = "poor_2qt",
  "Poor family to 3rd quintile" = "poor_3qt",
  "Poor family to 4th quintile" = "poor_4qt",
  "Poor family to 5th quintile" = "poor_5qt",
  "Money to member of organization" = "universalism_org_close",
  "Money to U.S. person" = "universalism_us_close",
  "If an ethnic group becomes richer, this comes at the expense of other groups" = "ethnic_0s",
  "In international trade, if one country makes more money, then the other makes less" = "trade_0s",
  "If one income class becomes wealthier, it is at the expense of others" = "income_0s",
  "If non-U.S. citizens do better economically, this is at the expense of citizens" = "citizen_0s"
)

name_dict <- c(
  "Zero-sum index" = "zs4",
  "Adjusted zero-sum index (income)" = "zs_minus_income",
  "Adjusted zero-sum index (ethnic)" = "zs_minus_ethnic",
  "Adjusted zero-sum index (citizen)" = "zs_minus_citizen",
  "Pro-redistribution index" = "redist_index",
  "Race attitudes index" = "race_index",
  "Anti-immigration index" = "immig_index",
  "Gender attitudes index" = "women_index",
  "Luck more important than effort" = "luck_effort",
  "Perceived mobility" = "mobility",
  "Universalist morals" = "universalism"
)

#################################################################

# Prepare PCA results
pca_res <- tibble()

for (name in names(index_definitions)) {
  vars <- index_definitions[[name]]
  fml <- as.formula(paste0("~ ", paste0(vars, collapse = "+")))
  
  res <- prcomp(
    fml,
    center = TRUE,
    scale = TRUE,
    data = df
  )
  
  if (all(res$rotation[, 1] < 0)) {
    df[[name]] <- -1 * predict(res, df |> select(all_of(vars)))[, 1]
    res$rotation <- -1 * res$rotation
  } else {
    df[[name]] <- predict(res, df |> select(all_of(vars)))[, 1]
  }
  
  eigenvalues <- factoextra::get_eigenvalue(res)
  kmo <- ifelse(name == "mobility", NA, df |> select(all_of(vars)) |> drop_na() |> KMO() |> pluck("KMO"))
  cronbach <- ifelse(name == "mobility", NA, df |> select(all_of(vars)) |> drop_na() |> cronbach.alpha() |> pluck("alpha"))
  
  loadings <- res$rotation |>
    as_tibble(rownames = "variable") |>
    mutate(
      name = name,
      eigen1 = NA,
      eigen2 = NA,
      var1 = NA,
      var2 = NA,
      cronbach = NA,
      kmo = NA,
      PC1 = sprintf("%.2f", PC1),
      PC2 = sprintf("%.2f", PC2)
    )
  
  summary_row <- tibble(
    variable = "",
    name = name,
    eigen1 = sprintf("%.2f", eigenvalues[1, "eigenvalue"]),
    eigen2 = sprintf("%.2f", eigenvalues[2, "eigenvalue"]),
    PC1 = NA,
    PC2 = NA,
    cronbach = ifelse(is.na(cronbach), "", sprintf("%.2f", cronbach)),
    kmo = ifelse(is.na(kmo), "", sprintf("%.2f", kmo))
  )
  
  pca_res <- bind_rows(pca_res, summary_row, loadings)
}

pca_res |>
  filter(name %in% name_dict) |>
  mutate(
    variable = fct_recode(variable, !!!variable_dict),
    name = fct_recode(name, !!!name_dict)
  ) |>
  filter(!grepl("minus", name), !grepl("zs", name)) |>
  arrange(match(name, names(name_dict)), variable) |>
  select(name, variable, eigen1, eigen2, PC1, PC2, cronbach, kmo) |>
  group_by(name) |>
  mutate(
    name = ifelse(row_number() == 1, as.character(name), ""),
    eigen1 = ifelse(is.na(eigen1), "",eigen1),
    eigen2 = ifelse(is.na(eigen2), "",  eigen2),
    PC1 = ifelse(is.na(PC1), "", PC1),
    PC2 = ifelse(is.na(PC2), "", PC2),
    cronbach = ifelse(is.na(cronbach), "", cronbach),
    kmo = ifelse(is.na(kmo), "", kmo)
  ) |>
  knitr::kable(
    col.names = c("Index", "Variable", "1st PC", "2nd PC", "1st PC", "2nd PC", "Cronbach's $\\alpha$", "KMO"),
    align = c("l", "l", "c", "c", "c", "c", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    linesep = linesep(c(5, 4, 4, 4, 7, 3, 3, 4, 4, 6, 3)),
    format = "latex",
    escape = FALSE
  ) |>
  kableExtra::add_header_above(c(" " = 2,  "Eigenvalues" = 2,"Factor Loadings" = 2, " " = 2)) |>
  column_spec(2, width = "25em") |>
  save_kable(file.path(tab_dir, "baseline", "pca_loadings_other.tex"))

options(knitr.kable.NA = "-")

pca_res |>
  # First separate cronbach and kmo from the variable loadings
  group_by(name) |>
  mutate(
    cronbach = ifelse(variable == "", cronbach, NA_character_),
    kmo = ifelse(variable == "", kmo, NA_character_)
  ) |>
  fill(cronbach, kmo, .direction = "downup") |>
  ungroup() |>  filter(name == "zs4" | grepl("minus", name), !grepl("hq", name)) |>
  filter(variable != "") |>  
  mutate(
    name = factor(
      name,
      levels = c("zs4", "zs_minus_ethnic", "zs_minus_citizen", "zs_minus_income"),
      labels = c("Zero-sum index", "Adj. ZS index (ethnic)", "Adj. ZS index (citizen)", "Adj. ZS index (income)")
    )
  ) |>
  pivot_wider(id_cols = c(name, cronbach, kmo), names_from = "variable", values_from = "PC1") |>
  arrange(name) |>
  select(
    name, ethnic_0s, citizen_0s, income_0s, trade_0s, cronbach, kmo
  ) |>
  filter(!is.na(name))|>
  kable(
    col.names = linebreak(
      c("",  "Ethnic", "Citizen", "Income", "Trade", "Cronbach's $\\alpha$", "KMO"),
      align = "c"
    ),
    align = c("r", rep("c", 6)),
    booktabs = TRUE,
    digits = 2,
    format = "latex",
    escape = FALSE
  ) |>
  add_header_above(
    c(" ", "Factor loading" = 4, " " = 2) 
  ) |>
  save_kable(file.path(tab_dir, "baseline", "pca_loadings_zs.tex"))

e1 <- pca_res |> filter(name == "zs4") |> pull(eigen1) |> first() |> as.numeric()
e2 <- pca_res |> filter(name == "zs4") |> pull(eigen2) |> first() |> as.numeric()

pca_res |>
  filter(name == "zs4",!is.na(name)) |>
  select(variable, PC1, PC2) |>
  mutate(
    variable = factor(
      variable,
      levels = c("ethnic_0s", "citizen_0s", "trade_0s", "income_0s"),
      labels = c( "Ethnicity", "Citizenship", "Trade", "Income")
    )
  ) |>
  arrange(variable) |>
  filter(!is.na(variable)) |>
  knitr::kable(
    col.names = linebreak(
      c("Question",
        str_glue("1st PC\n(Eigenvalue: {sprintf('%.2f', e1)})"),
        str_glue("2nd PC\n(Eigenvalue: {sprintf('%.2f', e2)})")
      ),
      align = "c"
    ),
    align = c("l", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    format = "latex",
    escape = FALSE
  ) |>
  column_spec(1, width = "25em") |>
  save_kable(file.path(tab_dir, "baseline", "pca_zs_main.tex"))

e1 <- as.numeric(pca_res |> filter(name == "zs_2statement_con") |> pull(eigen1) |> first())
e2 <- as.numeric(pca_res |> filter(name == "zs_2statement_con") |> pull(eigen2) |> first())

pca_res |>
  filter(name == "zs_2statement_con") |>
  select(variable, PC1, PC2) |>
  mutate(
    variable = factor(
      variable,
      levels = c("ethnic_0s_2statement_consistent",
                 "citizen_0s_2statement_consistent",
                 "trade_0s_2statement_consistent",
                 "wealth_0s_2statement_consistent"),
      labels = c("Ethnicity", "Citizenship", "Trade", "Wealth")
    )
  ) |>
  arrange(variable)|>
  filter(!is.na(variable))|>
  knitr::kable(
    col.names = linebreak(
      c("Question",
        str_glue("1st PC\n(Eigenvalue: {e1})"),
        str_glue("2nd PC\n(Eigenvalue: {e2})")
      ),
      align = "c"
    ),
    align = c("l", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    format = "latex",
    escape = FALSE
  ) |>
  save_kable(file.path(tab_dir, "2statement", "pca_zs_main.tex"))

e1 <- round(as.numeric(pca_res |> filter(name == "zs4_hq1") |> pull(eigen1) |> first()), 2)
e2 <- round(as.numeric(pca_res |> filter(name == "zs4_hq1") |> pull(eigen2) |> first()), 2)

pca_res |>
  filter(name == "zs4_hq1", !is.na(name)) |>
  select(variable, PC1, PC2) |>
  mutate(
    variable = factor(
      variable,
      levels = c("ethnic_0s_hq1", "citizen_0s_hq1", "trade_0s_hq1", "income_0s_hq1"),
      labels = c("Ethnicity", "Citizenship", "Trade", "Income")
    )
  ) |>
  arrange(variable) |>
  filter(!is.na(variable))|>
  knitr::kable(
    col.names = linebreak(
      c("Question",
        str_glue("1st PC\n(Eigenvalue: {e1})"),
        str_glue("2nd PC\n(Eigenvalue: {e2})")
      ),
      align = "c"
    ),
    align = c("l", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    format = "latex",
    escape = FALSE
  )|>
  save_kable(file.path(tab_dir, "hq1", "pca_zs_main.tex"))

e1 <- round(as.numeric(pca_res |> filter(name == "zs4_hq2") |> pull(eigen1) |> first()), 2)
e2 <- round(as.numeric(pca_res |> filter(name == "zs4_hq2") |> pull(eigen2) |> first()), 2)

pca_res |>
  filter(name == "zs4_hq2", !is.na(name)) |>
  select(variable, PC1, PC2) |>
  mutate(
    variable = factor(
      variable,
      levels = c("ethnic_0s_hq2", "citizen_0s_hq2", "trade_0s_hq2", "income_0s_hq2"),
      labels = c("Ethnicity", "Citizenship", "Trade", "Income")
    )
  ) |>
  arrange(variable) |>
  filter(!is.na(variable))|>
  knitr::kable(
    col.names = linebreak(
      c("Question",
        str_glue("1st PC\n(Eigenvalue: {e1})"),
        str_glue("2nd PC\n(Eigenvalue: {e2})")
      ),
      align = "c"
    ),
    align = c("l", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    format = "latex",
    escape = FALSE
  )|>
  save_kable(file.path(tab_dir, "hq2", "pca_zs_main.tex"))

################################################################################
# Make uniform (0 to 1) and z-score version of some variables

df <- df |>
  mutate(
    across(
      c(
        zs4,
        zs4_hq1,
        zs4_hq2,
        zs_2statement_con,
        zs_minus_citizen,
        zs_minus_income,
        zs_minus_ethnic,
        wealth_0s_2statement,
        wvs_0s_rev,
        immig_index,
        race_index,
        redist_index,
        women_index,
        luck_effort,
        mobility,
        universalism,
        tradition,
        trust_dum,
        trust_gov,
        religion_imp
      ), 
      list(
        unif = \(x) (x - min(x, na.rm = T)) / (max(x, na.rm = T) - min(x, na.rm = T)),
        quartile = \(x) ntile(x, 4),
        z = \(x) scale(x)[,1]
      )
    )
  )

################################################################################
# Binscatter of baseline ZS index and 2-statement ZS index

res <- binsreg(
  df$zs_2statement_con_unif,
  df$zs4_unif, data = df, polyreg = 1)

res2 <- feols(
  zs_2statement_con_unif ~ zs4_unif,
  data = df
)

res$data.plot$`Group Full Sample`$data.dots |>
  ggplot(aes(x = x, y = fit)) +
  geom_point(color = "#333333") +
  geom_line(
    data = res$data.plot$`Group Full Sample`$data.poly,
    aes(x = x, y = fit),
    color = "#648FFF"
  ) +
  theme_minimal() +
  labs(
    x = "Baseline ZS index",
    y = "2-statement ZS index",
    caption = TeX(str_glue("N = {formatC(res2$nobs, big.mark = ',')}. ") +
                    str_glue("Slope = {formatC(res2$coefficients[2], digits = 3, format = 'f')} ") +
                    str_glue("({formatC(res2$se[2], digits = 3, format = 'f')})."))
  ) +
  theme(
    panel.grid.minor = element_blank()
  )
ggsave(file.path(fig_dir, "2statement", "2statement_binscatter.pdf"), width = 6, height = 3.5)

################################################################################

write_parquet(df, here("data", "analysis", "analysis.parquet"))
