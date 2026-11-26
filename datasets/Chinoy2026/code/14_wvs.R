rm(list = ls())

here::i_am(file.path("code", "14_wvs.R"))
library(here)
source(here("code", "config.R"))

################################################################################
# Set up data

df <- readRDS(here("data", "raw", "wvs", "WVS_Time_Series_1981-2022_rds_v5_0.rds"))

# Crosswalk of country names to ISO codes
iso <- read_csv(file.path(base_dir, "data", "raw", "wb", "iso3.csv")) |>
  select(
    country_for_match = name,
    iso3 = `alpha-3`
  ) |>
  mutate(
    country_for_match = tolower(country_for_match)
  )

# Income growth in first 20 years of life, by country/YOB
wb <- read_csv(here("data", "raw", "wb", "wb_gdp_per_capita_constant.csv"),
               name_repair = "universal") |>
  select(-c(Country.Name, Series.Name, Series.Code)) |>
  pivot_longer(-c(Country.Code)) |>
  filter(value != "..") |>
  mutate(
    birth_year = as.numeric(substr(name, 3, 6)),
    gdp_per_cap = as.numeric(value),
    log_gdp = log(gdp_per_cap)
  ) |>
  select(iso3 = Country.Code, birth_year, log_gdp) |>
  arrange(iso3, birth_year) |>
  group_by(iso3) |>
  mutate(growth_per_cap_20 = (lead(log_gdp, 20) - log_gdp) / 20) |>
  ungroup()

est_df <- df |>
  mutate(
    birth_year = ifelse(X002 < 0, NA, as.integer(X002)),
    left_right = ifelse(E033 < 0, NA, E033),
    # This is our ZS measure, scaled to be between 0 and 1
    accumulation = ifelse(E041 < 0, NA, -as.integer(E041)),
    accumulation = (accumulation - min(accumulation, na.rm = T)) / (max(accumulation, na.rm = T) - min(accumulation, na.rm = T)),
    wave = as.integer(S002VS),
    country = tolower(to_character(S003)),
    income_more_equal = ifelse(E035 < 1, NA, 10 - E035),
    gov_more_responsibility = ifelse(E037 < 1, NA, E037),
    immig_policy = ifelse(E143 < 1, NA, E143),
    immig_neighbor = ifelse(A124_06 < 0, NA, A124_06),
    male = X001 == 1,
    age = ifelse(X003 > 0, as.integer(X003), NA),
    income = ifelse(X047_WVS < -1, NA, X047_WVS),
    education = ifelse(X025 < 1, NA, X025),
    region = ifelse(X048ISO < 0, NA, X048ISO),
    job_priority_native = case_when(
      C002 == 2 ~ 1,
      C002 == 3 ~ 2,
      C002 == 1 ~ 3,
      TRUE ~ NA_integer_
    ),
    job_priority_men = case_when(
      C001 == 2 ~ 1,
      C001 == 3 ~ 2,
      C001 == 1 ~ 3,
      TRUE ~ NA_integer_
    ),
    job_priority_men2 = case_when(
      C001 == 1 ~ TRUE,
      C001 == 2 ~ FALSE,
      C001 == 3 ~ FALSE,
      TRUE ~ NA
    ),
    political_leader_men = case_when(
      D059 == 4 ~ 1,
      D059 == 3 ~ 2,
      D059 == 2 ~ 3,
      D059 == 1 ~ 4,
      TRUE ~ NA_integer_
    ),
    university_men = case_when(
      D060 == 4 ~ 1,
      D060 == 3 ~ 2,
      D060 == 2 ~ 3,
      D060 == 1 ~ 4,
      TRUE ~ NA_integer_
    ),
    executive_men = case_when(
      D078 == 4 ~ 1,
      D078 == 3 ~ 2,
      D078 == 2 ~ 3,
      D078 == 1 ~ 4,
      TRUE ~ NA_integer_
    ),
    trust = ifelse(A165 < 0, NA, A165),
    tradition = ifelse(A198 < 0, NA, A198),
    mobility = ifelse(E132 < 0, NA, 3 - E132), # TODO -- check this
    luck_effort = ifelse(F198 < 0, NA, F198),
    country_for_match = case_match(
      country,
      "bosnia herzegovina" ~ "bosnia and herzegovina",
      "bolivia" ~ "bolivia (plurinational state of)",
      "czech rep." ~ "czechia",
      "dominican rep." ~ "dominican republic",
      "great britain" ~ "united kingdom of great britain and northern ireland",
      "hong kong sar" ~ "hong kong",
      "iran" ~ "iran (islamic republic of)",
      "macau sar" ~ "macao",
      "moldova" ~ "moldova, republic of",
      "palestine" ~ "palestine, state of",
      "russia" ~ "russian federation",
      "south korea" ~ "korea, republic of",
      "taiwan roc" ~ "taiwan, province of china",
      "tanzania" ~ "tanzania, united republic of",
      "united states" ~ "united states of america",
      "venezuela" ~ "venezuela (bolivarian republic of)",
      "vietnam" ~ "viet nam",
      .default = country
    ),
    country_wave = paste0(country, wave)
  ) |>
  left_join(iso, by = "country_for_match") |>
  left_join(wb |> select(iso3, birth_year, growth_per_cap_20), by = c("iso3", "birth_year"))

# Make moral universalism measure
est_df <- est_df |>
  mutate(
    in1 = ifelse(D001 < 0, NA, 6 - D001),
    in2 = ifelse(G007_18 < 0, NA, 5 - G007_18),
    in3 = ifelse(G007_33_B < 0, NA, 5 - G007_33_B),
    out1 = ifelse(G007_34_B < 0, NA, 5 - G007_34_B),
    out2 = ifelse(G007_35_B < 0, NA, 5 - G007_35_B),
    out3 = ifelse(G007_36_B < 0, NA, 5 - G007_36_B),
    across(c(in1, in2, in3, out1, out2, out3), \(x) (x - min(x, na.rm = T)) / (max(x, na.rm = T) - min(x, na.rm = T)))
  ) |>
  rowwise() |>
  mutate(
    moral_in = mean(c(in1, in2, in3), na.rm = T),
    moral_out = mean(c(out1, out2, out3), na.rm = T),
  ) |>
  ungroup() |>
  mutate(
    moral_univ = moral_in - moral_out
  )

outcomes <- c(
  "income_more_equal",
  "gov_more_responsibility",
  "immig_policy",
  "immig_neighbor"
)

controls <- c(
  "trust",
  "tradition",
  "mobility",
  "luck_effort",
  "moral_univ"
)

est_df <- est_df |>
  mutate(across(all_of(c(outcomes, controls, "accumulation")), 
                list(z = ~ scale(.)[,1],
                     unif = \(x) (x - min(x, na.rm = T)) / (max(x, na.rm = T) - min(x, na.rm = T)))))

est_df <- est_df |>
  mutate(
    country_label = str_to_title(country)
  )

################################################################################
# Figure for correlations with policy views

# Estimate regressions with standardized outcome variables
# and standardized ZS variable on RHS
res1 <- feols(
  .[paste0(outcomes, "_unif")] ~ accumulation_unif + male*age + male*age^2 |
    country_wave,
  data = est_df,
  vcov = "hetero"
)

res2 <- feols(
  .[paste0(outcomes, "_unif")] ~ accumulation_unif + male*age + male*age^2 +
    i(income, age, ref = -1) + i(income, age^2, ref = -1) |
    country_wave + income + education + left_right + region,
  data = est_df,
  vcov = "hetero"
)

res3 <- feols(
  .[paste0(outcomes, "_unif")] ~ accumulation_unif + male*age + male*age^2 +
    i(income, age, ref = -1) + i(income, age^2, ref = -1) +
    trust_unif + tradition_unif + luck_effort_unif + moral_univ_unif |
    country_wave + income + education + left_right + region,
  data = est_df,
  vcov = "hetero"
)

plt_coefs <- bind_rows(
  res1 |>
    map_dfr(broom::tidy, conf.int = TRUE, .id = "spec") |>
    mutate(controls = "baseline"),
  res2 |>
    map_dfr(broom::tidy, conf.int = TRUE, .id = "spec") |>
    mutate(controls = "demographics"),
  res3 |>
    map_dfr(broom::tidy, conf.int = TRUE, .id = "spec") |>
    mutate(controls = "beliefs")
) |>
  filter(term == "accumulation_unif") |>
  mutate(
    group = case_when(
      substr(spec, 6, nchar(spec)) %in% c("redist_index_unif", "income_more_equal_unif", "gov_more_responsibility_unif") ~ "redist",
      substr(spec, 6, nchar(spec)) %in% c("immig_index_unif", "immig_policy_unif", "immig_neighbor_unif") ~ "immig",
    ),
    group = factor(group, levels = c("redist", "immig")),
    outcome = recode_factor(
      substr(spec, 6, nchar(spec)),
      "redist_index_unif" = "Pro-redistribution index",
      "income_more_equal_unif" = "Incomes should be more equal",
      "gov_more_responsibility_unif" = "Government should take more<br>responsibility to provide for everyone",
      "immig_index_unif" = "Anti-immigration index",
      "immig_policy_unif" = "Government should<br>prohibit immigrants",
      "immig_neighbor_unif" = "Do not want immigrant neighbors",
    ),
    controls = factor(
      controls,
      levels = c("baseline", "demographics", "beliefs"),
      labels = c("Baseline", "Demographics", "Demographics + beliefs")
    )
  )

plt_coefs |>
  ggplot(aes(x = estimate, xmin = conf.low, xmax = conf.high, y = outcome, color = controls, shape = controls)) +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = .5) +
  geom_point(size = 2, position = position_dodge2(.7, reverse = TRUE)) +
  geom_linerange(position = position_dodge2(.7, reverse = TRUE)) +
  theme_minimal() +
  theme(
    panel.grid.minor = element_blank(),
    panel.spacing = unit(1.5, "lines"),
    legend.position = "top",
    axis.text.y = element_markdown(),
    strip.text.x = element_markdown(),
    strip.text.y.left = element_blank(),
    legend.margin = margin(),
    legend.title = element_markdown(),
    legend.text = element_markdown()
  ) +
  xlim(-.03, .15) +
  labs(
    x = "Coefficient on zero-sum index",
    y = "",
    color = "Zero-sum coefficient<br>with these controls:",
    shape = "Zero-sum coefficient<br>with these controls:"
  ) +
  scale_shape_manual(values=c(15, 16, 17, 8)) +
  scale_color_manual(values = c("#FE6100", "#648FFF", "#DC267F", "#FFB000")) +
  scale_y_discrete(limits = rev) +
  #guides(shape = guide_legend(nrow = 2, byrow = TRUE)) +
  facet_grid(
    rows = vars(group),
    scales = "free_y",
    space = "free_y",
    switch = "y"
  )
ggsave(file.path(fig_dir, "wvs", "wvs_policy.pdf"), width = 8, height = 3.2)

################################################################################
# Overall (not country-specific) binscatter of left-right political views on ZS

res <- binsreg::binsreg(
  est_df$left_right,
  est_df$accumulation,
  w = ~ country_wave,
  data = est_df,
  polyreg = 1,
  nbins = 20,
  masspoints = "off"
)

# Estimate the regression so we can put slope and SE on the figure
res2 <- feols(
  left_right ~ accumulation | country_wave,
  data = est_df,
  vcov = "hetero"
)

ggplot(res$data.plot$`Group Full Sample`$data.dots) +
  geom_point(aes(x = x, y = fit), color = "#333333") +
  geom_line(
    data = res$data.plot$`Group Full Sample`$data.poly,
    aes(x = x, y = fit),
    color = "#648FFF"
  ) +
  theme_minimal() +
  labs(
    x = "Zero-sum thinking (0 to 1)",
    y = "Political scale (1 = left, 10 = right)",
    caption = TeX(glue(
      "N = {formatC(res2$nobs, big.mark = ',')}.  ",
      "Slope = {formatC(res2$coefficients[1], digits = 2, format = 'f')} ",
      "({formatC(res2$se[1], digits = 3, format = 'f')}).  "
    ))) +
  theme(
    panel.grid.minor = element_blank()
  )
ggsave(file.path(fig_dir, "wvs", "wvs_binscatter.pdf"), width = 6, height = 3)

################################################################################
# Binscatter of ZS on GDP growth in first 20 years of life

# Cut to people >= age 20
est_df2 <- est_df |>
  select(
    accumulation, growth_per_cap_20, birth_year, age, male, country_wave, weights=S017
  ) |>
  filter(age >= 20) |>
  drop_na()

res <- binsreg::binsreg(
  est_df2$accumulation,
  est_df2$growth_per_cap_20,
  w = ~ country_wave + i(birth_year) + age*male + age^2*male,
  data = est_df2,
  polyreg = 1,
  nbins = 20,
  masspoints = "off",
)

# Estimate the regression so we can put slope and s.e. on the figure
res2 <- feols(
  accumulation ~ growth_per_cap_20 + age*male + age^2*male | country_wave + birth_year,
  data = est_df2,
  vcov = "hetero"
)

ggplot() +
  geom_point(aes(x = x, y = fit),color = "#333333",data=res$data.plot$`Group Full Sample`$data.dots) +
  geom_line(aes(x = x, y = fit),
            data = res$data.plot$`Group Full Sample`$data.poly,
            color = "#648FFF"
  )  +
  theme_minimal() +
  labs(
    y = "Zero-sum thinking (0 to 1)",
    x = "First 20 year GDP per capita growth (constant $)",
    caption = TeX(glue(
      "N = {formatC(res2$nobs, big.mark = ',')}.  ",
      "Slope = {formatC(res2$coefficients[1], digits = 3, format = 'f')} ",
      "({formatC(res2$se[1], digits = 3, format = 'f')}).  "    ))
  ) +
  theme(
    panel.grid.minor = element_blank()
  )

ggsave(file.path(fig_dir, "wvs", "wvs_gdp_binscatter.pdf"), width = 6, height = 3)

################################################################################
# Binscatter of main ZS index vs. WVS question in survey data
# (for validating the measure)

df <- read_parquet(here(base_dir, "data", "analysis", "analysis.parquet"))

res <- binsreg(
  df$zs4_unif,
  df$wvs_0s_rev_unif,
  data = df,
  polyreg = 1,
  nbins = 20,
  masspoints = "off"
)

# Estimate the regression so we can put slope and SE on the figure
res2 <- feols(
  zs4_unif ~ wvs_0s_rev_unif,
  data = df,
  vcov = "hetero"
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
    x = "WVS zero-sum measure",
    y = "Zero-sum index",
    caption = latex2exp::TeX(str_glue("N $=$ {formatC(res2$nobs, big.mark = ',')}. ") +
                               str_glue("Slope $={formatC(res2$coefficients[2], digits = 2, format = 'f')}$ ") +
                               str_glue("({formatC(res2$se[2], digits = 3, format = 'f')})"))
  ) +
  theme(
    panel.grid.minor = element_blank()
  )
ggsave(file.path(fig_dir, "wvs", "wvs_zsvalidation.pdf"), width = 6, height = 3)

################################################################################
# Gelbach decomposition

gelbach_decomp <- function(outcome, focal_var, x2_cols) {
  
  reg_df <- est_df |>
    filter(
      !is.na(get(outcome)),
      !is.na(get(focal_var)),
    ) |>
    drop_na(all_of(x2_cols), male, age, income, left_right, education, region)
  
  short <- feols(
    .[outcome] ~ .[focal_var] + male*age + male*age^2 +
      i(income, age, ref = -1) + i(income, age^2, ref = -1) |
      country_wave + income + education + left_right + region,
    data = reg_df
  )
  
  long <- feols(
    .[outcome] ~ .[focal_var] + .[x2_cols] +male*age + male*age^2 +
      i(income, age, ref = -1) + i(income, age^2, ref = -1) |
      country_wave + income + education + left_right + region,
    data = reg_df
  )
  
  aux <- feols(
    .[x2_cols] ~ .[focal_var] + male*age + male*age^2 +
      i(income, age, ref = -1) + i(income, age^2, ref = -1) |
      country_wave + income + education + left_right + region,
    data = reg_df
  )
  
  gb <- coef(long)[x2_cols] * coef(aux)[[focal_var]]
  
  unexplained <- coef(long)[focal_var]
  names(unexplained) <- "long"
  total <- coef(short)[focal_var]
  names(total) <- "short"
  
  as_tibble_row(c(gb, unexplained, total)) |> mutate(outcome = outcome)
}

x2_cols <- c(
  "luck_effort_z",
  "moral_univ_z",
  "tradition_z",
  "trust_z"
)

plt_df <- map_dfr(
  paste0(c(
    "income_more_equal",
    "gov_more_responsibility",
    "immig_policy",
    "immig_neighbor"
  ), "_z"),
  gelbach_decomp,
  "accumulation_z",
  x2_cols
)

plt_df <- plt_df |>
  pivot_longer(
    cols = all_of(x2_cols)
  ) |>
  mutate(
    name = factor(
      name,
      levels = paste0(c("luck_effort", "moral_univ", "tradition", "trust"), "_z"),
      labels = c("Luck more imp. than effort", "More universalist", "Tradition is important", "Generalized trust")
    ),
    outcome = factor(
      outcome,
      levels = paste0(c(
        "income_more_equal",
        "gov_more_responsibility",
        "immig_policy",
        "immig_neighbor"
      ), "_z"),
      labels = c("Incomes should be more equal",
                 "Government should take more responsibility to provide for everyone",
                 "Government should prohibit immigrants",
                 "Do not want immigrant neighbors")
    )
  ) |>
  arrange(outcome, name) |>
  group_by(outcome) |>
  mutate(
    value = - value,
    diff = cumsum(value),
    xmax = short + diff,
    xmin = lag(xmax),
    xmin = ifelse(is.na(xmin), short, xmin),
  )

plt_df |>
  ggplot(aes(x = xmin, xend = xmax, y = name, yend = name)) +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = .5) +
  geom_segment(arrow = arrow(type = "closed", length = unit(.2, "lines")), alpha = .6) +
  geom_point(
    aes(x = long, y = name, color = "#1b9e77", shape = "16"),
    size = 2,
    data = plt_df |> filter(seq(1, n()) == n())
  ) +
  geom_point(
    aes(x = short, y = name, color = "#d95f02", shape = "17"),
    size = 2,
    data = plt_df |> filter(seq(1, n()) == 1)
  ) +
  geom_segment(
    data = plt_df |> mutate(lag_name = lag(name)) |> filter(seq(1, n()) != 1),
    aes(x = xmin, xend = xmin, y = name, yend = lag_name), linetype = "dotted", alpha = .7) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.spacing = unit(1, "lines"),
    legend.position = "top",
  ) +
  labs(
    x = "Coefficient on zero-sum index",
    y = ""
  ) +
  xlim(-.03, .15) +
  scale_y_discrete(limits = rev) +
  scale_color_manual(
    name = "Zero-sum coefficient with these controls:",
    values = c("#DC267F", "#648FFF"),
    labels = c("Demographics + beliefs", "Demographics"),
    guide = guide_legend(reverse = TRUE)
  ) +
  scale_shape_manual(
    name = "Zero-sum coefficient with these controls:",
    values = c("16" = 17, "17" = 16),
    labels = c("Demographics + beliefs", "Demographics"),
    guide = guide_legend(reverse = TRUE)
  ) +
  lemon::facet_rep_wrap( ~ outcome, ncol = 1, repeat.tick.labels = TRUE)

ggsave(file.path(fig_dir, "wvs", "wvs_gelbach.pdf"), width = 8, height = 6)