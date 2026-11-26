rm(list = ls())

here::i_am(file.path("code", "02_sum_stats.R"))
library(here)
source(here("code", "config.R"))

demo_vars <- c(
  "Male" = "male",
  "18--29 years old" = "age1829",
  "30--39 years old" = "age3039",
  "40--49 years old" = "age4049",
  "50--59 years old" = "age5059",
  "60+ years old" = "age60plus",
  "$0--$24,999" = "hhinc0",
  "$25,000--$54,999" = "hhinc25K",
  "$55,000--$99,999" = "hhinc55K",
  "$100,000+" = "hhinc100K",
  "4-year college degree or more" = "collegeplus",
  "High school graduate or less" = "hsless",
  "Employed" = "employed",
  "Unemployed" = "unemployed",
  "Self-employed" = "selfemployed",
  "Married" = "ismarried",
  "White" = "white",
  "Black/African American" = "black",
  "Hispanic/Latino" = "hispanic",
  "Asian/Asian American" = "asian",
  "Democrat" = "dem",
  "Republican" = "rep",
  "Independent" = "indep",
  "Voted for Clinton in 2016" = "vot16clinton",
  "Voted for Trump in 2016" = "vot16trump",
  "Voted for Biden in 2020" = "vot20biden",
  "Voted for Trump in 2020" = "vot20trump"
)

################################################################################
# Load CPS ASEC data and make statistics about national population

cps <- read_csv(here("data", "raw", "cps", "cps_asec.csv")) |>
  mutate(
    male = SEX == 1,
    age1829 = AGE >= 18 & AGE <= 29,
    age3039 = AGE >= 30 & AGE <= 39,
    age4049 = AGE >= 40 & AGE <= 49,
    age5059 = AGE >= 50 & AGE <= 59,
    age60plus = AGE >= 60,
    black = RACE == 200 & HISPAN == 0,
    white = RACE == 100 & HISPAN == 0,
    asian = RACE == 651 & HISPAN == 0,
    hispanic = HISPAN != 0,
    hhinc0 =  FTOTVAL < 25000,
    hhinc25K = FTOTVAL >= 25000  & FTOTVAL < 55000,
    hhinc55K = FTOTVAL >= 55000  & FTOTVAL < 100000,
    hhinc100K = FTOTVAL >= 100000,
    hsless = EDUC <= 73 & EDUC != 0 & EDUC != 1,
    collegeplus = EDUC %in% c(111, 123, 124, 125),
    ismarried = MARST == 1 | MARST == 2,
    selfemployed = CLASSWKR %in% c(13, 14),
    employed = EMPSTAT %in% c(1, 10, 12) & CLASSWKR != 29,
    unemployed = EMPSTAT %in% c(20, 21) & !(CLASSWKR %in% c(13, 14, 29))
  )

national_sum <- cps |>
  filter(!is.na(ASECWT), AGE >= 18) |>
  summarize(
    across(c(
      male,
      age1829,
      age3039,
      age4049,
      age5059,
      age60plus,
      white,
      black,
      hispanic,
      asian,
      starts_with("hhinc"),
      hsless,
      collegeplus,
      ismarried,
      selfemployed,
      employed,
      unemployed
    ),
    list(
      mean = \(x) weighted.mean(x, ASECWT, na.rm = T),
      sd = \(x) sqrt(wtd.var(x, ASECWT, na.rm = T)),
      n = \(x) sum(!is.na(x))
    )))

################################################################################
# Load survey data

full_df <- read_dta(here("data", "raw", "zs_survey_aer.dta")) |>
  filter(
    is.na(age) | age >= 18,
    wave != 7 | attention_correct
  ) |>
  mutate(
    hhincome = case_when(
      hhincome %in% c(7000,20000) ~ 7000,
      hhincome %in% c(32500,47500) ~ 32500,
      hhincome %in% c(65000,87500) ~ 65000,
      hhincome %in% c(125000,200000) ~ 125000,
      TRUE ~ hhincome),
    
    in_final_sample = complete & (duration >= 600),
    male = ifelse(male == 99, NA, male),
    age1829 = age >= 18 & age <= 29,
    age3039 = age >= 30 & age <= 39,
    age4049 = age >= 40 & age <= 49,
    age5059 = age >= 50 & age <= 59,
    age60plus = age >= 60,
    hhinc0 = hhincome == 7000 ,
    hhinc25K = hhincome == 32500 ,
    hhinc55K = hhincome == 65000,
    hhinc100K = hhincome == 125000,
    collegeplus = education >= 16,
    hsless = education <= 12,
    employed = employment == 1 | employment == 2,
    unemployed = employment == 4,
    selfemployed = employment == 3,
    ismarried = married == 2,
    white = race == 4,
    black = race == 1,
    hispanic = race == 5,
    asian = race == 3,
    dem = democrat >= 4,
    rep = democrat <= 2,
    indep = democrat == 3,

    # Define vote shares only for people who report that they voted
    vot16clinton = case_when(
      clinton == 0 ~ 0,
      clinton == 1 ~ 1,
      clinton == 999 ~ NA,
      is.na(clinton) ~ 0
    ),
    vot16trump = case_when(
      clinton == 0 ~ 1,
      clinton == 1 ~ 0,
      clinton == 999 ~ NA,
      is.na(clinton) ~ 0
    ),
    vot20biden = case_when(
      wave < 4 ~ NA,
      biden == 0 ~ 0,
      biden == 1 ~ 1,
      biden == 999 ~ NA,
      is.na(biden) ~ 0
    ),
    vot20trump = case_when(
      wave < 4 ~ NA,
      biden == 0 ~ 1,
      biden == 1 ~ 0,
      biden == 999 ~ NA,
      is.na(biden) ~ 0
    )
  )

df <- read_parquet(here("data", "analysis", "analysis_county.parquet")) |>
  mutate(
    hhincome = case_when(
      hhincome %in% c(7000,20000) ~ 7000,
      hhincome %in% c(32500,47500) ~ 32500,
      hhincome %in% c(65000,87500) ~ 65000,
      hhincome %in% c(125000,200000) ~ 125000,
      TRUE ~ hhincome),
    male = ifelse(male == 99, NA, male),
    age1829 = age >= 18 & age <= 29,
    age3039 = age >= 30 & age <= 39,
    age4049 = age >= 40 & age <= 49,
    age5059 = age >= 50 & age <= 59,
    age60plus = age >= 60,
    hhinc0 = hhincome == 7000 ,
    hhinc25K = hhincome == 32500 ,
    hhinc55K = hhincome == 65000,
    hhinc100K = hhincome == 125000,
    collegeplus = education >= 16,
    hsless = education <= 12,
    employed = employment == 1 | employment == 2,
    unemployed = employment == 4,
    selfemployed = employment == 3,
    ismarried = married == 2,
    white = race == 4,
    black = race == 1,
    hispanic = race == 5,
    asian = race == 3,
    dem = democrat >= 4,
    rep = democrat <= 2,
    indep = democrat == 3,
    abortion_inverted =  ifelse(abortion == 1, 3, ifelse(abortion == 3, 1, abortion)),
    across(
      c(
        zs_minus_citizen,
        zs_minus_income,
        zs_minus_ethnic,
        abortion_inverted,
        less_gun,
        gov_infrastructure,
        gov_defense,
        tax_rich_minus_poor,
        uni_health,
        accumulation_rev,
        gov_incomepoor,
        gov_outcome,
        gov_opportunity,
        increase_immig_rev,
        am_born,
        racism,
        poc_slavery,
        women_hire,
        women_discrimination,
        women_index
        
      ), 
      list(
        z = ~ scale(.)[,1],
        unif = \(x) (x - min(x, na.rm = T)) / (max(x, na.rm = T) - min(x, na.rm = T))
      )),
    # Define vote shares only for people who report that they voted
    vot16clinton = case_when(
      clinton == 0 ~ 0,
      clinton == 1 ~ 1,
      clinton == 999 ~ NA,
      is.na(clinton) ~ 0
    ),
    vot16trump = case_when(
      clinton == 0 ~ 1,
      clinton == 1 ~ 0,
      clinton == 999 ~ NA,
      is.na(clinton) ~ 0
    ),
    vot20biden = case_when(
      wave < 4 ~ NA,
      biden == 0 ~ 0,
      biden == 1 ~ 1,
      biden == 999 ~ NA,
      is.na(biden) ~ 0
    ),
    vot20trump = case_when(
      wave < 4 ~ NA,
      biden == 0 ~ 1,
      biden == 1 ~ 0,
      biden == 999 ~ NA,
      is.na(biden) ~ 0
    )
  )

################################################################################
# Table: balance, survey vs. national

# estimate regression to get t-stats on difference
demo_vars_subset <- demo_vars[!(
  demo_vars %in% c(
    "dem",
    "rep",
    "indep",
    "vot16clinton",
    "vot16trump",
    "vot20biden",
    "vot20trump"
  )
)]

res <- feols(
  .[demo_vars_subset] ~ survey,
  data = bind_rows(
    df |> select(all_of(unname(demo_vars_subset))) |> mutate(survey = TRUE) |> mutate(ASECWT = 1),
    cps |>
      filter(!is.na(ASECWT), AGE >= 18) |>
      select(ASECWT, all_of(unname(demo_vars_subset))) |>
      mutate(survey = FALSE)
  ),
  weights = ~ ASECWT,
  vcov = "hetero"
)

survey_sum <- df |>
  summarize(
    across(
      all_of(unname(demo_vars_subset)),
      list(
        mean = \(x) mean(x, na.rm = T),
        sd = \(x) sd(x, na.rm = T),
        n = \(x) sum(!is.na(x))
      )
    )
  )

bind_rows(
  survey_sum |> mutate(sample = "survey"),
  national_sum |> mutate(sample = "national")
) |>
  pivot_longer(-sample) |>
  separate_wider_delim(name, "_", names = c("var", "stat"), too_few = "align_start") |>
  pivot_wider(id_cols = var, names_from = c(sample, stat), values_from = value) |>
  left_join(
    coeftable(res) |>
      filter(coefficient == "surveyTRUE") |>
      select(var = lhs, p = `Pr(>|t|)`),
    by = "var"
  ) |>
  filter(var %in% demo_vars_subset) |>
  mutate(
    diff = national_mean - survey_mean,
    p = sprintf("%.3f", p),
    p = ifelse(p == "NA", "--", p),
    var = recode(var, !!!setNames(names(demo_vars_subset), demo_vars_subset)),
    across(
      ends_with("mean"),
      \(x) sprintf("%.3f", x)
    ),
    across(
      ends_with("sd"),
      \(x) sprintf("%.3f", x)
    )
  ) |>
  select(var, survey_mean, survey_sd, national_mean, national_sd, diff, p) |>
  kable(
    col.names = c("", "Mean", "Std. dev.", "Mean", "Std. dev.", "Diff.", "p-value"),
    align = c("l", rep("c", 6)),
    booktabs = TRUE,
    digits = 2,
    linesep = linesep(c(1, 5, 4, 2, 3, 1, 4, 3, 2, 2)),
    format = "latex",
  ) |>
  add_header_above(
    tibble(
      name = c(
        "",
        str_glue("(1)\nSurvey sample\nN = {formatC(nrow(df), format='f', big.mark=',', digits = 0)}"),
        "(2)\nU.S. population\n\n",
        "(2) -- (1)"
      ),
      span = c(1, 2, 2, 2)
    ),
  ) |>
  save_kable(file.path(tab_dir, "summary", "balance_survey.tex"))

################################################################################
# Table: balance, didn't finish vs. finished

# estimate regression to get t-stats on difference
res <- feols(
  .[demo_vars] ~ in_final_sample,
  data = full_df,
  vcov = "hetero"
)

full_df |>
  group_by(in_final_sample) |>
  summarize(
    across(
      all_of(unname(demo_vars)),
      list(
        mean = \(x) mean(x, na.rm = T),
        sd = \(x) sd(x, na.rm = T),
        n = \(x) sum(!is.na(x))
      )
    )
  ) |>
  pivot_longer(-in_final_sample) |>
  separate_wider_delim(name, "_", names = c("var", "stat"), too_few = "align_start") |>
  pivot_wider(id_cols = var, names_from = c(in_final_sample, stat), values_from = value) |>
  left_join(
    coeftable(res) |>
      filter(coefficient == "in_final_sampleTRUE") |>
      select(var = lhs, p = `Pr(>|t|)`),
    by = "var"
  ) |>
  mutate(
    diff = TRUE_mean - FALSE_mean,
    p = sprintf("%.3f", p),
    var = recode(var, !!!setNames(names(demo_vars), demo_vars)),
    across(
      ends_with("mean"),
      \(x) sprintf("%.3f", x)
    ),
    across(
      ends_with("sd"),
      \(x) sprintf("%.3f", x)
    )
  ) |>
  select(var, FALSE_mean, FALSE_sd, TRUE_mean, TRUE_sd, diff, p) |>
  kable(
    col.names = c("", "Mean", "Std. dev.", "Mean", "Std. dev.", "Diff.", "p-value"),
    align = c("l", rep("c", 7)),
    booktabs = TRUE,
    digits = 2,
    linesep = linesep(c(1, 5, 4, 2, 3, 1, 4, 3, 2, 2)),
    format = "latex",
  ) |>
  add_header_above(
    tibble(
      name =c(
        "",
        str_glue("(1)\nDid not finish survey\nN = {formatC(sum(!full_df$in_final_sample), format='f', big.mark=',', digits = 0)}"),
        str_glue("(2)\nFinished survey\nN = {formatC(sum(full_df$in_final_sample), format='f', big.mark=',', digits = 0)}"),
        "(2) -- (1)"
      ),
      span = c(1, 2, 2, 2)
    ),
    escape = TRUE
  ) |>
  save_kable(file.path(tab_dir, "summary", "balance_attrition.tex"))

################################################################################
# Table: Demographic summary statistics

survey_sum <- df |>
  summarize(
    across(
      all_of(unname(demo_vars)),
      list(
        mean = \(x) mean(x, na.rm = T),
        sd = \(x) sd(x, na.rm = T),
        n = \(x) sum(!is.na(x))
      )
    )
  )

bind_rows(
  survey_sum |> mutate(sample = "survey"),
  national_sum |> mutate(sample = "national")
) |>
  pivot_longer(-sample) |>
  separate_wider_delim(name, "_", names = c("var", "stat"), too_few = "align_start") |>
  pivot_wider(id_cols = var, names_from = c(sample, stat), values_from = value) |>
  mutate(
    var = recode(var, !!!setNames(names(demo_vars), demo_vars)),
    across(
      ends_with("mean"),
      \(x) sprintf("%.3f", x)
    ),
    across(
      ends_with("sd"),
      \(x) sprintf("%.3f", x)
    )
  ) |>
  select(var, national_mean, survey_mean) |>
  bind_rows(
    tibble(var = "Sample size", national_mean = "", survey_mean = formatC(nrow(df), format="f", big.mark=",", digits = 0))
  ) |>
  kable(
    col.names = c("", "U.S. Population", "Survey Sample"),
    align = c("l", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    linesep = linesep(c(1, 5, 8, 2, 3, 1, 4, 3, 2, 2)),
    format = "latex",
  ) |>
  save_kable(file.path(tab_dir, "summary", "summary_stats.tex"))

################################################################################
# Figure: Duration histograms

df |>
  mutate(
    duration_min = duration / 60,
    wave = paste0("Wave ", wave)
  ) |>
  filter(duration_min < 120) |>
  group_by(wave) |>
  mutate(mean = mean(duration_min), median = median(duration_min)) |>
  ggplot(aes(x = duration_min)) +
  geom_histogram(bins = 30, fill = "#bbbbbb") +
  geom_vline(aes(xintercept = mean, group = wave, color = "Mean", linetype = "Mean"), show.legend=T) +
  geom_vline(aes(xintercept = median, group = wave, color = "Median", linetype = "Median"), show.legend = T) +
  facet_wrap(~ wave, nrow = 2) +
  theme_minimal() +
  scale_color_manual(values=c("Median" = "#648FFF", "Mean" = "#DC267F"), guide = guide_legend(reverse = TRUE)) +
  scale_linetype_manual(values = c("Median" = "solid", "Mean" = "dashed"), guide = guide_legend(reverse = TRUE)) +
  labs(
    x = "Duration (min.)",
    y = "Count",
    color  = "",
    linetype = ""
  ) +
  theme(
    legend.position = "top",
    panel.grid.minor = element_blank(),
    panel.spacing = unit(2, "line")
  )

ggsave(
  file.path(fig_dir, "summary", "duration_histograms.pdf"),
  width = 8,
  height = 5
)

################################################################################
# Tables: Attrition

bind_rows(
  full_df |>
    filter(
      is.na(age) | age >= 18,
      wave != 7 | attention_correct
    ) |>
    group_by(wave) |>
    summarize(n = n(), completed = mean(complete)) |>
    mutate(wave = as.character(wave)),
  full_df |>
    filter(
      is.na(age) | age >= 18,
      wave != 7 | attention_correct
    ) |>
    summarize(n = n(), completed = mean(complete)) |>
    mutate(wave = "Overall")
) |>
  mutate(n = formatC(n, format="f", big.mark=",", digits = 0)) |>
  kable(
    col.names = c("Wave", "Started survey", "Completed"),
    align = c("c", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    format = "latex",
    linesep = linesep(c(7))
  ) |>
  save_kable(file.path(tab_dir, "summary", "attrition.tex"))

res <- feols(
  complete ~ i(age_cat) + i(male) + i(race) + i(hhincome) + i(education) +
    i(democrat) + i(wave),
  data = full_df |>
    filter(
      is.na(age) | age >= 18,
      wave != 7 | attention_correct
    ) |>
    mutate(
      age_cat = factor(case_when(
        age >= 18 & age <= 29 ~ "18-29",
        age >= 30 & age <= 39 ~ "30-39",
        age >= 40 & age <= 49 ~ "40-49",
        age >= 50 & age <= 59 ~ "50-59",
        age >= 60 ~ "60+",
        is.na(age) ~ "Missing"
      ), levels = c("18-29", "30-39", "40-49", "50-59", "60+", "Missing")),
      # if democrat is none but they reached the question, set to 999998
      democrat = ifelse(is.na(democrat) & reached_party, 999998, democrat),
      education = ifelse(
        is.na(education) & !is.na(children), 999998, education
      ),
      across(c(male, race, hhincome, education, democrat, age), replace_na, 999999),
      across(c(male, race), as_factor)
    ),
  vcov = "hetero"
)

etable(
  res,
  i.equal = ":",
  dict = c(
    "complete" = "Completed survey",
    "male:1" = "Male",
    "male:999999" = "Other gender",
    "race:AfricanAmerican/Black" = "African American/Black",
    "race:AmericanIndianorAlaskaNative" = "American Indian/Alaska Native",
    "race:EuropeanAmerican/White" = "White",
    "race:Hispanic/Latino" = "Hispanic/Latino",
    "race:Asian/AsianAmerican" = "Asian/Asian American",
    "race:NativeHawaiianorOtherPacificIslander" = "Native Hawaiian/Pacific Islander",
    "race:Other" = "Other race",
    "race:999999" = "Missing race",
    "age_cat:30-39" = "Age 30-39",
    "age_cat:40-49" = "Age 40-49",
    "age_cat:50-59" = "Age 50-59",
    "age_cat:60+" = "Age 60+",
    "age_cat:Missing" = "Missing age",
    "wave:2" = "Wave 2",
    "wave:3" = "Wave 3",
    "wave:4" = "Wave 4",
    "wave:5" = "Wave 5",
    "wave:6" = "Wave 6",
    "wave:7" = "Wave 7",
    "democrat:1" = "Strong Republican",
    "democrat:2" = "Moderate Republican",
    "democrat:3" = "Independent",
    "democrat:4" = "Moderate Democrat",
    "democrat:5" = "Strong Democrat",
    "democrat:99" = "Other party",
    "democrat:999998" = "Reached party question but did not answer",
    "democrat:999999" = "Did not reach party question",
    "hhincome:32500" = "\\$25,000--\\$54,999",
    "hhincome:65000" = "\\$55,000--\\$99,999",
    "hhincome:125000" = "\\$100,000+",
    "hhincome:999999" = "Missing income",
    "education:10" = "Some high school",
    "education:12" = "High school degree/GED",
    "education:13" = "Some college",
    "education:14" = "2-year college degree",
    "education:16" = "4-year college degree",
    "education:18" = "Master's degree, M.B.A.",
    "education:21" = "Ph.D., J.D., M.D.",
    "education:999998" = "Reached education question but did not answer",
    "education:999999" = "Did not reach education question"
  ),
  depvar = TRUE,
  se.below = FALSE,
  file = file.path(tab_dir, "summary", "attrition_reg.tex"),
  replace = TRUE,
  fitstat = ~ n + r2 + my,
  digits.stats = 3,
  signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10)
)

################################################################################
# Table: Location correlation matrix

vars <- c("u19_fips", "dadu17_fips", "mumu17_fips", "pgdad_fips", "pgmum_fips",
          "mgdad_fips", "mgmum_fips")

cors <- double(length(vars)^2)
i <- 1
for (var in vars) {
  for (var2 in vars) {
    cors[i] <- mean(df[var] == df[var2], na.rm = T)
    i <- i + 1
  }
}

cor_matrix <- matrix(sprintf("%.2f", cors), nrow = length(vars))
for (i in 1:7) {
  for (j in 1:7) {
    if (i >= j) {
      cor_matrix[i, j] <- NA
    }
  }
}

as_tibble(cor_matrix[1:6, 2:7]) |>
  mutate(
    V0 = c("Respondent",  "Father", "Mother", "Paternal grandfather",
           "Paternal grandmother", "Maternal grandfather")
  ) |>
  select(V0, everything()) |>
  knitr::kable(
    col.names = linebreak(
      c("", "Father", "Mother", "Paternal\ngrandfather", "Paternal\ngrandmother",
        "Maternal\ngrandfather", "Maternal\ngrandmother"),
      align = "c"
    ),
    align = c("r", "c", "c", "c", "c", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    linesep = "",
    format = "latex",
    escape = FALSE
  ) |>
  save_kable(file.path(tab_dir, "summary", "location_cors.tex"))

################################################################################
# Table: selection of respondents who remember where their ancestors grew up
# and remember relative income

df <- df |>
  mutate(
    missing_own_loc = (born_us == 1) & is.na(born_fips),
    missing_dad_loc = (dad_us_dk == 1) | ((dad_us == 1) & is.na(dadu17_fips)),
    missing_mum_loc = (mum_us_dk == 1) | ((mum_us == 1) & is.na(mumu17_fips)),
    missing_all_parents_loc = missing_dad_loc & missing_mum_loc,
    missing_pgdad_loc = (pgdad_us_dk == 1) | ((pgdad_us == 1) & is.na(pgdad_fips)),
    missing_mgdad_loc = (mgdad_us_dk == 1) | ((mgdad_us == 1) & is.na(mgdad_fips)),
    missing_pgmum_loc = (pgmum_us_dk == 1) | ((pgmum_us == 1) & is.na(pgmum_fips)),
    missing_mgmum_loc = (mgmum_us_dk == 1) | ((mgmum_us == 1) & is.na(mgmum_fips)),
    missing_all_gparents_loc = missing_pgdad_loc & missing_mgdad_loc & missing_pgmum_loc & missing_mgmum_loc,
    dad_relincome_dk = is.na(dad_relincome),
    pgdad_relincome_dk = is.na(pgdad_relincome),
    parents_relincome_dk = is.na(dad_relincome) & is.na(mum_relincome),
    gparents_relincome_dk = is.na(pgdad_relincome) & is.na(pgmum_relincome) &
      is.na(mgdad_relincome) & is.na(mgmum_relincome)
  )

means <- df |>
  summarize(
    across(
      c(missing_all_parents_loc, missing_all_gparents_loc, dad_relincome_dk, pgdad_relincome_dk),
      \(x) sprintf('%.3f', mean(x, na.rm = T)))
  ) |>
  mutate(
    var = "Proportion of respondents missing info."
  )

coefs <- feols(
  .[c(grep("vot", demo_vars, invert=TRUE, value=TRUE))] ~
    sw(missing_all_parents_loc, missing_all_gparents_loc, dad_relincome_dk, pgdad_relincome_dk),
  data = df,
  vcov = "hetero"
) |>
  map_dfr(\(x) broom::tidy(x, conf.int = TRUE), .id = "spec")

coefs |>
  filter(term != "(Intercept)") |>
  separate(spec, sep = "; ", into = c("lhs", "rhs")) |>
  mutate(
    lhs = substr(lhs, 6, nchar(lhs)),
    var = recode(lhs, !!!setNames(names(demo_vars), demo_vars)),
    var = sub("$", "\\$", var, fixed = TRUE),
    var = sub("-$", "-\\$", var, fixed = TRUE),
    rhs = substr(rhs, 6, nchar(rhs)),
    est = str_glue("{sprintf('%.2f', estimate)} ({sprintf('%.3f', p.value)})")
  ) |>
  pivot_wider(id_cols = var, names_from = rhs, values_from = est) |>
  kable(
    col.names = c("Proportion missing", as.numeric(means[1:4])),
    align = c("l", rep("c", 4)),
    booktabs = TRUE,
    digits = 2,
    linesep = linesep(c(1, 5, 4, 2, 3, 1, 4, 3)),
    format = "latex",
    escape = FALSE
  ) |>
  add_header_above(c(" ", "Parents' location" = 1, "Grandparents' location",
                     "Father's income", "Grandfather's income")) |>
  save_kable(file.path(tab_dir, "summary", "missing_ancestors_balance.tex"))

################################################################################
# Table: survey variables summary stats

summary_vars <- c(
  "zs4_unif",
  "zs_minus_income_unif",
  "zs_minus_ethnic_unif",
  "zs_minus_citizen_unif",
  "redist_index_unif",
  "tax_rich_minus_poor_unif",
  "uni_health_unif",
  "accumulation_rev_unif",
  "gov_incomepoor_unif",
  "gov_outcome_unif",
  "gov_opportunity_unif",
  "immig_index_unif",
  "increase_immig_rev_unif",
  "am_born_unif",
  "race_index_unif",
  "racism_unif",
  "poc_slavery_unif",
  "women_index_unif",
  "women_hire_unif",
  "women_discrimination_unif",
  "luck_effort_unif",
  "chance_success",
  "effort_past",
  "success_control",
  "mobility_unif",
  "poor_1qt",
  "poor_2qt",
  "poor_3qt",
  "poor_4qt",
  "poor_5qt",
  "universalism_unif",
  "universalism_org_close",
  "universalism_us_close",
  "tradition_unif",
  "trust_dum_unif",
  "trust_gov_unif",
  "religion_imp_unif",
  "wvs_0s",
  "first_gen",
  "second_gen",
  "third_gen",
  "slave_dum",
  "self_mobility",
  "self_dad_mobility",
  "self_pgdad_mobility",
  "dad_mobility",
  "pgdad_mobility",
  "abortion_inverted_unif",
  "gov_infrastructure_unif",
  "gov_defense_unif",
  "less_gun_unif"
) 
variable_dict <- c(
  "Women experience discrimination" = "women_discrimination_unif",
  "Women should be given hiring preference" = "women_hire_unif",
  "Important for being American: Speak English" = "am_speak_unif",
  "Important for being American: Citizenship" = "am_citizen_unif",
  "Important for being American: Born in U.S." = "am_born_unif",
  "Today's immigrants should work their way up" = "immigrant_nofavor_unif",
  "Disagree with increasing immigration" = "increase_immig_rev_unif",
  "Rich pay too little tax minus poor pay too little" = "tax_rich_minus_poor_unif",
  "Universal healthcare" = "uni_health_unif",
  "Liberal economic policy" = "liberal",
  "Gov. should invest in infrastructure" = "gov_infrastructure_unif",
  "Gov. should spend more on defense and national security"="gov_defense_unif",
  "Laws covering the sale of firearms should be made more strict"="less_gun_unif",
  "Abortions should be legal"="abortion_inverted_unif",
  "Disagree with allowing wealth accumulation" = "accumulation_rev_unif",
  "Gov. should spend on income support for poor" = "gov_incomepoor_unif",
  "Gov. should equalize outcome" = "gov_outcome_unif",
  "Gov. should equalize opportunity" = "gov_opportunity_unif",
  "Black people experience discrimination" = "poc_discrimination_unif",
  "Racism is a problem" = "racism_unif",
  "Slavery makes it hard for Blacks to escape poverty" = "poc_slavery_unif",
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
  "If non-U.S. citizens do better economically, this is at the expense of citizens" = "citizen_0s",
  "Luck more important than effort" = "luck_effort_unif",
  "Perceived mobility" = "mobility_unif",
  "Universalist morals" = "universalism_unif",
  "Pro-redistribution index" = "redist_index_unif",
  "Race attitudes index" = "race_index_unif",
  "Gender attitudes index" = "women_index_unif",
  "Anti-immigration index" = "immig_index_unif",
  "Zero-sum index" = "zs4_unif",
  "Adjusted zero-sum index (income omitted)" = "zs_minus_income_unif",
  "Adjusted zero-sum index (ethnicity omitted)" = "zs_minus_ethnic_unif",
  "Adjusted zero-sum index (citizenship omitted)" = "zs_minus_citizen_unif",
  "Tradition is important" = "tradition_unif",
  "Generalized trust" = "trust_dum_unif",
  "Trust in government" = "trust_gov_unif",
  "Importance of religion" = "religion_imp_unif",
  "Zero-sum thinking (WVS)" = "wvs_0s",
  "Immigrant" = "first_gen",
  "Child of immigrant" = "second_gen",
  "Grandchild of immigrant" = "third_gen",
  "Enslaved ancestor" = "slave_dum",
  "Parents to respondent mobility" = "self_mobility",
  "Grandparents to respondent mobility" = "self_dad_mobility",
  "Great-grandparents to respondent mobility" = "self_pgdad_mobility",
  "Grandparents to parents mobility" = "dad_mobility",
  "Great-grandparents to grandparents mobility" = "pgdad_mobility",
  "Respondent's county enslaved share" = "slave_sh_1860_u19",
  "Parents' counties enslaved share" = "slave_sh_1860_parents",
  "Grandparents' counties enslaved share" = "slave_sh_1860_gparents",
  "Respondent's county foreign share" = "foreign_sh_1860_1920_u19",
  "Parents' counties foreign share" = "foreign_sh_1860_1920_parents",
  "Grandparents' counties foreign share" = "foreign_sh_1860_1920_gparents",
  "Respondent's county southern white share" = "south_wh_sh_1900_1940_u19",
  "Parents' counties southern white share" = "south_wh_sh_1900_1940_parents",
  "Grandparents' counties southern white share" = "south_wh_sh_1900_1940_gparents",
  "Respondent's county Confederate Culture Index" = "cci_u19",
  "Parents' counties Confederate Culture Index" = "cci_parents",
  "Grandparents' counties Confederate Culture Index" = "cci_gparents"
)

rename_dict <- names(variable_dict)
names(rename_dict) <- variable_dict

df |>
  summarize(
    across(
      all_of(summary_vars),
      list(
        mean = \(x) mean(x, na.rm = T),
        sd = \(x) sd(x, na.rm = T),
        n = \(x) sum(!is.na(x))
      ),
      .names = "{.col}-{.fn}"
    )
  ) |>
  pivot_longer(everything()) |>
  separate(name, sep="-", into = c("var", "stat")) |>
  pivot_wider(id_cols = var, names_from = stat) |>
  mutate(
    mean = ifelse(abs(mean) < 1e-3, 0, mean),
    mean = sprintf("%.02f", mean),
    sd = sprintf("%.02f", sd),
    n = formatC(n, format = "f", digits = 0, big.mark = ","),
    var = recode(var, !!!rename_dict)
  ) |>
  kable(
    col.names = c("Variable", "Mean", "Std. dev.", "Observations"),
    align = c("l", "c", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    linesep = linesep(c(4, 7, 3, 3, 3, 4, 6, 3, 5,4, 5)),
    format = "latex"
  ) |>
  save_kable(file.path(tab_dir, "summary", "summary_variables.tex"))

################################################################################
# Table: county variables summary stats

county_summary_vars <- c(
  "slave_sh_1860_u19",
  "slave_sh_1860_parents",
  "slave_sh_1860_gparents",
  "foreign_sh_1860_1920_u19",
  "foreign_sh_1860_1920_parents",
  "foreign_sh_1860_1920_gparents",
  "south_wh_sh_1900_1940_u19",
  "south_wh_sh_1900_1940_parents",
  "south_wh_sh_1900_1940_gparents",
  "cci_u19",
  "cci_parents",
  "cci_gparents"
)

df |>
  summarize(
    across(
      all_of(county_summary_vars),
      list(
        mean = \(x) mean(x, na.rm = T),
        sd = \(x) sd(x, na.rm = T),
        n = \(x) sum(!is.na(x))
      ),
      .names = "{.col}-{.fn}"
    )
  ) |>
  pivot_longer(everything()) |>
  separate(name, sep="-", into = c("var", "stat")) |>
  pivot_wider(id_cols = var, names_from = stat) |>
  mutate(
    mean = ifelse(abs(mean) < 1e-3, 0, mean),
    mean = sprintf("%.02f", mean),
    sd = sprintf("%.02f", sd),
    n = formatC(n, format = "f", digits = 0, big.mark = ","),
    var = recode(var, !!!rename_dict)
  ) |>
  kable(
    col.names = c("Variable", "Mean", "Std. dev.", "Observations"),
    align = c("l", "c", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    linesep = linesep(c(3, 3)),
    format = "latex"
  ) |>
  save_kable(file.path(tab_dir, "summary", "summary_variables_county.tex"))