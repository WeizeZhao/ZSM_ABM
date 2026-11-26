rm(list = ls())

here::i_am(file.path("code", "03_zs_descriptives.R"))
library(here)
source(here("code", "config.R"))

################################################################################
# Load survey data

df <- read_parquet(here("data", "analysis", "analysis.parquet")) |>
  mutate(
    race = as_factor(race),
    race4 = case_when(
      race == "American Indian or Alaska Native" ~ "Other",
      race == "Other" ~ "Other",
      race == "Native Hawaiian or Other Pacific Islander" ~ "Other",
      race == "European American/White" ~ "White",
      race == "African American/Black" ~ "Black",
      race == "Hispanic/Latino" ~ "Hispanic",
      race == "Asian/Asian American" ~ "Asian"
    ),
    education = as_factor(education),
    education5 = case_when(
      education == "No high school" ~ "HS or less",
      education == "Some high school" ~ "HS or less",
      education == "High school degree / GED" ~ "HS or less",
      education == "Some college" ~ "Some college",
      education == "2-year college degree" ~ "2-year college",
      education == "4-year college degree" ~ "4-year college",
      education == "Master's degree, MBA" ~ "Postgrad",
      education == "PhD, JD, MD" ~ "Postgrad"
    ),
    age_bin = factor(case_when(
      age < 30 ~ "18-29",
      age < 40 ~ "30-39",
      age < 50 ~ "40-49",
      age < 60 ~ "50-59",
      TRUE ~ "60+"
    )),
    urban = as_factor(urban),
    hhincome = case_when(
      hhincome %in% c(7000,20000) ~ 7000,
      hhincome %in% c(32500,47500) ~ 32500,
      hhincome %in% c(65000,87500) ~ 65000,
      hhincome %in% c(125000,200000) ~ 125000,
      TRUE ~ hhincome)
  )

################################################################################
# Table: Correlations of ZS questions

cors <- df |>
  select(ethnic_0s, citizen_0s, trade_0s, income_0s) |>
  correlate()

for (i in seq(2, 6)) {
  for (j in seq(2, i)) {
    cors[i,j] <- NA
  }
}

cors |>
  select(-...6,-ethnic_0s) |>
  filter(term != "income_0s",!is.na(term)) |>
  mutate(
    term = factor(
      term,
      levels = c("ethnic_0s", "citizen_0s", "trade_0s"),
      labels = c("Ethnic", "Citizenship", "Trade")
    )
  ) |>
  arrange(term) |>
  knitr::kable(
    col.names = linebreak(c("", "Citizenship", "Trade", "Income"),
                          align = "c"),
    align = c("r", "c", "c","c"),
    booktabs = TRUE,
    digits = 2,
    linesep = "",
    format = "latex",
    escape = FALSE
  ) |>
  save_kable(file.path(tab_dir, "summary", "zs_cors.tex"))

################################################################################
# Table: Multivariate regression of ZS on all demographics

res <- feols(
  zs4_unif ~ i(age_bin) + i(male) + i(race, ref = "European American/White") +
    csw0(i(hhincome) + i(education), i(democrat, ref = 3), i(current_state)) + born_us | wave,
  data = df,
  vcov = "hetero"
)

# Manual stylization of Table D4
table <- etable(
  res,
  i.equal = ":",
  drop = "current_state",
  dict = c(
    "zs4_unif" = "Zero-sum index (0 to 1)",
    "male:1" = "Male",
    "male:99" = "Other gender",
    "race:AfricanAmerican/Black" = "African American/Black",
    "race:AmericanIndianorAlaskaNative" = "American Indian/Alaska Native",
    "race:EuropeanAmerican/White" = "White",
    "race:Hispanic/Latino" = "Hispanic/Latino",
    "race:Asian/AsianAmerican" = "Asian/Asian American",
    "race:NativeHawaiianorOtherPacificIslander" = "Native Hawaiian/Pacific Islander",
    "race:Other" = "Other race",
    "race:999999" = "Missing race",
    "age_bin:30-39" = "Age 30-39",
    "age_bin:40-49" = "Age 40-49",
    "age_bin:50-59" = "Age 50-59",
    "age_bin:60+" = "Age 60+",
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
    "education:Somehighschool" = "Some high school",
    "education:Highschooldegree/GED" = "High school degree/GED",
    "education:Somecollege" = "Some college",
    "education:2-yearcollegedegree" = "2-year college degree",
    "education:4-yearcollegedegree" = "4-year college degree",
    "education:Master'sdegree,MBA" = "Master's degree, M.B.A.",
    "education:PhD,JD,MD" = "Ph.D., J.D., M.D.",
    "born_us" = "Born in U.S."
  ),
  drop.section = "fixef",
  digits.stats = 3,
  digits = 3,
  signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10))

parse_results <- function(cell) {
  estimate <- sub("\\*.*| \\(.*\\)", "", cell) 
  stars <- ifelse(grepl("\\*+", cell), sub(".*?(\\*+).*", "\\1", cell), "") 
  se <- ifelse(grepl("\\(.*\\)", cell), sub(".*\\((.*?)\\)", "(\\1)", cell), "") 
  list(estimate = estimate, stars = stars, se = se)
}

vars <-data.frame(table[,1]) |> slice(3:30)

additional_rows <- data.frame(
  vars = c(
    "Wave fixed effects", "State fixed effects", "Observations", "R2", "Dep. Var. mean", "Dependent variable std. dev."
  ),
  res.1_est = c("", "", "", "", "", ""),
  res.1_stars = c("\\checkmark", "", "20,278", "0.079", "0.514", "0.211"),
  res.1_se = c("",  "", "", "", "", ""),
  res.gap1 = c("",  "", "", "", "", ""),
  
  res.2_est = c("",  "", "", "", "", ""),
  res.2_stars=c("\\checkmark", "",  "20,276", "0.086", "0.514", "0.211"),
  res.2_se = c("",  "", "", "", "", ""),
  res.gap2 = c("",  "", "", "", "", ""),
  
  res.3_est = c("",  "", "", "", "", ""),
  res.3_stars = c("\\checkmark", "",  "20,271", "0.099", "0.514", "0.211"),
  res.3_se = c("",  "", "", "", "", ""),
  res.gap3 = c("",  "", "", "", "", ""),
  
  res.4_est = c("",  "", "", "", "", ""),
  res.4_stars = c("\\checkmark", "\\checkmark", "20,271", "0.103", "0.514", "0.211"),
  res.4_se = c("",  "", "", "", "", "")
)


table <-data.frame(vars, table |> select(res.1,res.2,res.3,res.4) |>  slice(3:30) |>
                     rowwise() |>
                     mutate(
                       res.1_est = parse_results(res.1)$estimate,
                       res.1_stars = parse_results(res.1)$stars,
                       res.1_se = parse_results(res.1)$se,
                       res.gap1 = '  ',
                       
                       res.2_est = parse_results(res.2)$estimate,
                       res.2_stars = parse_results(res.2)$stars,
                       res.2_se = parse_results(res.2)$se,
                       res.gap2 = '  ',
                       
                       res.3_est = parse_results(res.3)$estimate,
                       res.3_stars = parse_results(res.3)$stars,
                       res.3_se = parse_results(res.3)$se,
                       res.gap3 = '  ',
                       
                       res.4_est = parse_results(res.4)$estimate,
                       res.4_stars = parse_results(res.4)$stars,
                       res.4_se = parse_results(res.4)$se
                     ) |>
                     ungroup() |>
                     select(contains("res."))  |>
                     select(-res.1,-res.2,-res.3,-res.4))

table <- table |>
  rename(vars = table...1.) |>
  filter(!grepl("^_{5,}|S\\.E\\. type", vars)) |>  # remove rows that are either long underscores or "S.E. type"
  bind_rows(additional_rows)

alignment <- paste(
  "l",                                   # First column (left-aligned)
  ">{\\\\raggedleft\\\\arraybackslash}p{1.3cm}",    # res.1_est (right-aligned)
  ">{\\\\raggedright\\\\arraybackslash}p{0.4cm}",   # res.1_stars (left-aligned)
  ">{\\\\raggedright\\\\arraybackslash}p{1.5cm}",   # res.1_se (left-aligned)
  "c",                                   # res.gap1 (centered)
  ">{\\\\raggedleft\\\\arraybackslash}p{1.3cm}",    # res.2_est (right-aligned)
  ">{\\\\raggedright\\\\arraybackslash}p{0.4cm}",   # res.2_stars (left-aligned)
  ">{\\\\raggedright\\\\arraybackslash}p{1.5cm}",   # res.2_se (left-aligned)
  "c",                                   # res.gap2 (centered)
  ">{\\\\raggedleft\\\\arraybackslash}p{1.3cm}",    # res.3_est (right-aligned)
  ">{\\\\raggedright\\\\arraybackslash}p{0.4cm}",   # res.3_stars (left-aligned)
  ">{\\\\raggedright\\\\arraybackslash}p{1.5cm}",   # res.3_se (left-aligned)
  "c",                                   # res.gap3 (centered)
  ">{\\\\raggedleft\\\\arraybackslash}p{1.3cm}",    # res.4_est (right-aligned)
  ">{\\\\raggedright\\\\arraybackslash}p{0.4cm}",   # res.4_stars (left-aligned)
  ">{\\\\raggedright\\\\arraybackslash}p{1.5cm}",   # res.4_se (left-aligned)
  collapse = ""
)

demographics_reg <- knitr::kable(table,
                                 format = "latex",
                                 col.names = linebreak(
                                   c(
                                     '',
                                     "",
                                     "",
                                     "",
                                     "",
                                     '',
                                     '',
                                     '',
                                     '',
                                     '',
                                     '',
                                     '',
                                     '',
                                     '',
                                     '',
                                     ''
                                     
                                   )),
                                 booktabs = TRUE,
                                 align = c("l", "r", "l", "l", "c", "r", "l", "l", "c","r", "l", "l",'c',"r", "l", "l"),
                                 escape = FALSE) |>
  kableExtra::add_header_above(c(" " = 1,       "(1)" = 3, " " = 1,     "(2)" = 3, " " = 1,  "(3)" = 3," " = 1, "(4)" = 3), 
                               align ='c',
                               line=FALSE,
                               line_sep=-1) |>
  kableExtra::add_header_above(c(' '=1,'Zero-sum index (0 to 1)'=15), 
                               align ='c',
                               line=FALSE,
                               line_sep=2) |>
  
  column_spec(2, width = "1.3cm") |>  
  column_spec(3, width = "0.4cm") |> 
  column_spec(4, width = "1.5cm") |> 
  
  column_spec(6, width = "1.3cm") |>  
  column_spec(7, width = "0.4cm") |> 
  column_spec(8, width = "1.5cm") |> 
  
  column_spec(10, width = "1.3cm") |>  
  column_spec(11, width = "0.4cm") |> 
  column_spec(12, width = "1.5cm") |> 
  
  column_spec(14, width = "1.3cm") |>  
  column_spec(15, width = "0.4cm") |> 
  column_spec(16, width = "1.5cm") 

demographics_reg <- gsub(
  " &  &  &  &  &  &  &  &  &  &  &  &  &  &  & \\\\\\\\\n",
  "",
  demographics_reg)

demographics_reg <- paste0(
  "\\setlength{\\tabcolsep}{0.3pt}",
  demographics_reg
)

writeLines(demographics_reg, file.path(tab_dir, "summary", "demographics_reg.tex"))

################################################################################
# Figure: Histograms of ZS variables

make_histograms <- function(plt_df) {
  ggplot(plt_df, aes(x = value, y = n)) +
    geom_col(fill = bar_color, width = .7) +
    theme_minimal() +
    labs(
      x = "Agree with zero-sum statement",
      y = "Number of respondents"
    ) +
    theme(
      axis.text.x = element_text(size = 9, angle = 0),
      axis.text.y = element_text(size = 9),
      axis.title.y = element_text(size=11),
      axis.title.x = element_text(size=11),
      panel.grid.major.x = element_blank(),
      panel.grid.minor.x = element_blank(),
      panel.grid.minor.y = element_blank(),
      panel.spacing = unit(1.5, "lines"),
      strip.text.x = element_text(face = "bold")
    ) +
    facet_wrap(~ name, ncol = 4)
}

df |>
  select(ethnic_0s, citizen_0s, trade_0s, income_0s) |>
  pivot_longer(everything()) |>
  count(name, value) |>
  mutate(
    name = factor(
      name,
      levels = c("ethnic_0s", "citizen_0s", "trade_0s", "income_0s"),
      labels = c("Ethnic", "Citizenship", "Trade", "Income")
    )
  ) |>
  make_histograms()
ggsave(file.path(fig_dir, "baseline", "zs_histograms.pdf"), width = 8, height = 2.5)

df |>
  filter(wave > 5) |>
  select(ethnic_0s_2statement_consistent,
         citizen_0s_2statement_consistent,
         trade_0s_2statement_consistent,
         wealth_0s_2statement_consistent) |>
  pivot_longer(everything()) |>
  count(name, value) |>
  mutate(
    name = factor(
      name,
      levels = c("ethnic_0s_2statement_consistent", "citizen_0s_2statement_consistent",
                 "trade_0s_2statement_consistent", "wealth_0s_2statement_consistent"),
      labels = c("Ethnic", "Citizenship", "Trade", "Income")
    )
  ) |>
  make_histograms()
ggsave(file.path(fig_dir, "2statement", "zs_histograms.pdf"), width = 8, height = 2.5)

df |>
  select(ethnic_0s_hq1, citizen_0s_hq1, trade_0s_hq1, income_0s_hq1) |>
  pivot_longer(everything()) |>
  count(name, value) |>
  mutate(
    name = factor(
      name,
      levels = c("ethnic_0s_hq1", "citizen_0s_hq1", "trade_0s_hq1", "income_0s_hq1"),
      labels = c("Ethnic", "Citizenship", "Trade", "Income")
    )
  ) |>
  make_histograms()
ggsave(file.path(fig_dir, "hq1", "zs_histograms.pdf"), width = 8, height = 2.5)

df |>
  select(ethnic_0s_hq2, citizen_0s_hq2, trade_0s_hq2, income_0s_hq2) |>
  pivot_longer(everything()) |>
  count(name, value) |>
  mutate(
    name = factor(
      name,
      levels = c("ethnic_0s_hq2", "citizen_0s_hq2", "trade_0s_hq2", "income_0s_hq2"),
      labels = c("Ethnic", "Citizenship", "Trade", "Income")
    )
  ) |>
  make_histograms()
ggsave(file.path(fig_dir, "hq2", "zs_histograms.pdf"), width = 8, height = 2.5)

################################################################################
# Figures: Averages by demographic groups

# Main vertical figure
for (zs_focal in c("zs4_unif", "zs4_hq1_unif", "zs4_hq2_unif", "zs_2statement_con_unif")) {
  
  xlim <- c(.38, .58)
  
  if (zs_focal == "zs4_unif") {
    sub_dir <- "baseline"
    xlim <- c(.42, .60)
  } else if (zs_focal == "zs_2statement_con_unif") {
    sub_dir <- "2statement"
  } else if (zs_focal == "zs4_hq1_unif") {
    sub_dir <- "hq1"
  } else if (zs_focal == "zs4_hq2_unif") {
    sub_dir <- "hq2"
  } else if (zs_focal == "zs_minus_citizen_unif") {
    sub_dir <- "minus_citizen"
    xlim <- c(.44, .61)
  }
  
  plot_df <- df |>
    select(zs = !!sym(zs_focal), age_bin, race4, male, hhincome, education5, democrat, urban) |>
    mutate(
      male = as_factor(male),
      race4 = factor(
        race4,
        levels = c("White", "Black", "Hispanic", "Asian", "Other"),
        labels = c("White", "Black/African American", "Hispanic/Latino",
                   "Asian/Asian American", "Indigenous/Other")
      ),
      hhincome = factor(hhincome,
                        levels = c(
                          7000,32500,65000,125000
                        ),
                        labels = c(
                          "$0-25K",
                          "$25-55K",
                          "$55-100K",
                          "$100K+"
                        )
      ),
      education5 = factor(
        education5,
        levels = c(
          "HS or less",
          "Some college",
          "2-year college",
          "4-year college",
          "Postgrad"
        ),
        labels = c(
          "HS or less",
          "Some college",
          "2-year college",
          "4-year college",
          "Postgraduate"
        )
      ),
      democrat = factor(
        as.character(as_factor(democrat)),
        levels = c(
          "Strong Democrat",
          "Moderate Democrat",
          "Independent",
          "Moderate Republican",
          "Strong Republican"
        )
      )
    ) |>
    pivot_longer(c(age_bin, male, race4, hhincome, education5, democrat, urban)) |>
    group_by(name, value) |>
    filter(!is.na(value), value != "", value != "Other gender identity") |>
    summarize(mean = mean(zs, na.rm = T), se = sqrt(var(zs, na.rm = T)/n())) |>
    mutate(
      name = factor(
        name,
        levels = c("age_bin", "male", "race4", "hhincome", "education5", "democrat", "urban"),
        labels = c("Age", "Gender", "Race", "Household income", "Education", "Party", "Urbanicity")
      ),
      value = factor(
        value,
        levels = c(
          "18-29",
          "30-39",
          "40-49",
          "50-59",
          "60+",
          "Male",
          "Female",
          "White",
          "Black/African American",
          "Hispanic/Latino","Asian/Asian American",
          "Indigenous/Other",
          "$0-25K",
          "$25-55K",
          "$55-100K",
          "$100K+",
          "HS or less",
          "Some college",
          "2-year college",
          "4-year college",
          "Postgraduate",
          "Strong Democrat",
          "Moderate Democrat",
          "Independent",
          "Moderate Republican",
          "Strong Republican",
          "Rural",
          "Suburban",
          "Urban"
        )
      )
    ) 
  
  plot_left <- plot_df |>
    filter(name %in% c("Age", "Household income", "Race")) |>
    ggplot(aes(y = value, x = mean, xmin = mean - 1.96 * se, xmax = mean + 1.96 * se)) +
    geom_errorbar(width = .1, color = bar_color) +
    geom_point(color = bar_color, size = 2) +
    theme_minimal() +
    theme(
      panel.grid.minor.y = element_blank(),
      panel.grid.minor.x = element_blank(),
      panel.spacing = unit(1.5, "lines"),
      strip.text.x = element_markdown(size=13,face="bold"),
      axis.text.y = element_markdown(size=12),
      axis.text.x = element_markdown(size=11),
      axis.title.x = element_markdown(size=14, margin=margin(t=10), color="black")
    ) +
    labs(x = "Zero-sum index", y = "") +
    scale_y_discrete(limits = rev) +
    xlim(xlim) +
    facet_wrap(~ name, scales = "free_y", ncol = 1)
  
  plot_right <- plot_df |> 
    filter(name %in% c("Gender", "Education", "Party", "Urbanicity")) |>
    ggplot(aes(y = value, x = mean, xmin = mean - 1.96 * se, xmax = mean + 1.96 * se)) +
    geom_errorbar(width = .1, color = bar_color) +
    geom_point(color = bar_color, size = 2) +
    theme_minimal() +
    theme(
      panel.grid.minor.y = element_blank(),
      panel.grid.minor.x = element_blank(),
      panel.spacing = unit(1.5, "lines"),
      strip.text.x = element_markdown(size=13,face="bold"),
      axis.text.y = element_markdown(size=12),
      axis.text.x = element_markdown(size=11),
      axis.title.x = element_markdown(size=14, margin=margin(t=10), color="black")
      
    ) +
    labs(x = "Zero-sum index", y = "") +
    scale_y_discrete(limits = rev) +
    xlim(xlim) +
    facet_wrap(~ name, scales = "free_y", ncol = 1) 
  
  plot_left|plot_right
  ggsave(file.path(fig_dir, sub_dir, "demographics.pdf"), width = 12, height = 8)
}

################################################################################
# Figure: State cartogram of ZS

df |>
  group_by(current_state) |>
  summarize(mean = mean(zs4_unif, na.rm = T)) |>
  filter(current_state != "District of Columbia", current_state != "Puerto Rico") |>
  ggplot(aes(state = current_state, fill = mean)) +
  geom_statebins() +
  scale_fill_distiller(type = "div", palette = "PiYG") +
  theme_void() +
  labs(fill = "Zero-sum index") +
  theme(
    legend.position = "top"
  ) +
  guides(fill = guide_colorbar(barwidth = 10, barheight = 1))
ggsave(file.path(fig_dir, "baseline", "current_state.pdf"), width = 6, height = 4.5)

################################################################################
# Table: correlation of ZS and other fundamental attitudes

feols(
  zs4_z ~ sw(
    luck_effort_z,
    mobility_z,
    universalism_z,
    tradition_z,
    trust_dum_z,
    trust_gov_z
  ),
  data = df |>
    mutate(
      trust_gov_z = scale(trust_gov)[,1]
    ),
  vcov = "hetero"
) |>
  coeftable() |>
  filter(coefficient != "(Intercept)") |>
  mutate(
    rhs = factor(
      rhs,
      levels = c(
        "luck_effort_z",
        "mobility_z",
        "universalism_z",
        "tradition_z",
        "trust_dum_z",
        "trust_gov_z"
      ),
      labels = c(
        "Luck more imp. than effort",
        "Perceived mobility",
        "More universalist",
        "Tradition is important",
        "Generalized trust",
        "Trust government"
      )
    ),
    cor = sprintf("%.03f", Estimate),
    se = sprintf("%.03f", `Std. Error`)
  ) |>
  select(
    rhs, cor, se
  ) |>
  kable(
    col.names = c("", "Correlation with ZS", "Std. err."),
    align = c("l", "c", "c"),
    booktabs = TRUE,
    digits = 2,
    format = "latex",
    linesep = ""
  ) |>
  save_kable(file.path(tab_dir, "baseline", "zs_other_attitudes_cors.tex"))
