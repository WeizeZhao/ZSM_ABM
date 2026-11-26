rm(list = ls())

here::i_am(file.path("code", "05_policies.R"))
library(here)
source(here("code", "config.R"))

################################################################################
# Load survey data

df <- read_parquet(here("data", "analysis", "analysis.parquet"))

zs_vars <- c(
  "Income" = "income_0s",
  "Trade" = "trade_0s",
  "Citizen" = "citizen_0s",
  "Ethnic" = "ethnic_0s",
  "PC" = "zs4",
  "2-statement" = "zs_2statement_con",
  "High-quality 1" = "zs4_hq1",
  "High-quality 2" = "zs4_hq2"
)

other_outcomes <- c(
  "Gov. should invest in infrastructure" = "gov_infrastructure",
  "Gov. should spend more on defense and national security" = "gov_defense",
  "Laws covering the sale of firearms should be made more strict" = "less_gun",
  "Abortions should be legal" = "abortion_inverted"
)

redist_outcomes <- c(
  "Rich pay too little tax<br>minus poor pay too little" = "tax_rich_minus_poor",
  "Universal healthcare" = "uni_health",
  "Disagree with allowing<br>wealth accumulation" = "accumulation_rev",
  "Gov. should spend on<br>income support for poor" = "gov_incomepoor",
  "Gov. should equalize outcome" = "gov_outcome",
  "Gov. should equalize opportunity" = "gov_opportunity",
  "Pro-redistribution index:<br>supports more redistribution" = "redist_index"
)

race_outcomes <- c(
  "Racism is a problem" = "racism",
  "Slavery makes it hard for<br>Blacks to escape poverty" = "poc_slavery",
  "Race attitudes index:<br>aware of racism, discrimination" = "race_index"
)

women_outcomes <- c(
  "Women experience discrimination" = "women_discrimination",
  "Women should be<br>given hiring preference" = "women_hire",
  "Gender attitudes index: aware of<br>discrimination, supports aff. action" = "women_index"
)

immig_outcomes <- c(
  "Important for being American:<br>Born in U.S." = "am_born",
  "Disagree with increasing immigration" = "increase_immig_rev",
  "Anti-immigration index:<br>anti-immigrant attitudes" = "immig_index"
)

outcomes <- c(immig_outcomes,
              women_outcomes,
              race_outcomes,
              redist_outcomes)

controls <- c(
  "Luck more imp.<br>than effort" = "luck_effort",
  "More<br>universalist" = "universalism",
  "Tradition<br>is important" = "tradition",
  "Perceived<br>mobility" = "mobility",
  "Generalized<br>trust" = "trust_dum",
  "Trust in<br>government" = "trust_gov",
  "Importance<br>of religion" = "religion_imp"
)

df <- df |>
  mutate(
    abortion_inverted = ifelse(abortion == 1, 3, ifelse(abortion == 3, 1, abortion)),
    race3 = case_when(
      race == 1 ~ "Black",
      race == 4 ~ "White",
      race != 4 & race != 1 ~ "Other"
    ),
    hhincome = case_when(
      hhincome %in% c(7000, 20000) ~ 7000,
      hhincome %in% c(32500, 47500) ~ 32500,
      hhincome %in% c(65000, 87500) ~ 65000,
      hhincome %in% c(125000, 200000) ~ 125000,
      TRUE ~ hhincome
    ),
    hhincome = labelled(
      hhincome,
      # Keep numeric values
      labels = c(
        "$0 - $24,999" = 7000,
        # Use 7000 as the reference value for the combined category
        "$25,000 - $54,999" = 32500,
        "$55,000 - $99,999" = 65000,
        "$100,000 +" = 125000
      )
    ),
    democrat = na_if(democrat, 99),
    across(
      all_of(c(
        unname(zs_vars),
        unname(outcomes),
        unname(other_outcomes),
        unname(controls),
        "zs_minus_income",
        "zs_minus_citizen",
        "zs_minus_ethnic",
        "zs_hq1_minus_income",
        "zs_hq1_minus_citizen",
        "zs_hq1_minus_ethnic",
        "zs_hq2_minus_income",
        "zs_hq2_minus_citizen",
        "zs_hq2_minus_ethnic",
        "zs_2statement_minus_income",
        "zs_2statement_minus_ethnic",
        "zs_2statement_minus_citizen"
      )),
      list(
        z = ~ scale(.)[,1],
        unif = \(x) (x - min(x, na.rm = T)) / (max(x, na.rm = T) - min(x, na.rm = T))
      )
    )
  )

################################################################################
# Interactions

res1 <- feols(
  redist_index_unif ~ zs4_unif * hhincome + female * age + female * age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + democrat + education,
  data = df |>
    mutate(hhincome = as.factor(hhincome)),
  vcov = "hetero"
)

res1b <- feols(
  redist_index_unif ~ zs_minus_income_unif * hhincome +
    female * age + female * age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + democrat + education,
  data = df |>
    mutate(hhincome = as.factor(hhincome)),
  vcov = "hetero"
)

res2 <- feols(
  women_index_unif ~ zs4_unif * male + female * age + female * age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + hhincome + democrat + education,
  data = df |>
    mutate(male = ifelse(male == 99, NA, male)),
  vcov = "hetero"
)

res3 <- feols(
  race_index_unif ~ zs4_unif * i(race3, ref = "Other") + 
    female * age + female * age^2 + 
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + born_us + hhincome + democrat + education,
  data = df,
  vcov = "hetero"
)

res3b <- feols(
  race_index_unif ~ zs_minus_ethnic_unif * i(race3, ref = "Other") +
    female * age + female * age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + born_us + hhincome + democrat + education,
  data = df,
  vcov = "hetero"
)

res4 <- feols(
  immig_index_unif ~ zs4_unif * first_gen + zs4_unif * second_gen + zs4_unif *
    third_gen + female * age + female * age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + democrat + education,
  data = df |>
    mutate(hhincome = as.factor(hhincome)),
  vcov = "hetero"
)

res4b <- feols(
  immig_index_unif ~ zs_minus_citizen_unif * first_gen + zs_minus_citizen_unif *
    second_gen + zs_minus_citizen_unif * third_gen + female * age + female *
    age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + democrat + education,
  data = df |>
    mutate(hhincome = as.factor(hhincome)),
  vcov = "hetero"
)

# Full interactions table with main effects
etable(
  res1,
  res1b,
  res2,
  res3,
  res3b,
  res4,
  res4b,
  drop = c("%female", "%age"),
  keep = c(
    "%zs4_unif",
    "%zs4_unif:hhincome",
    "%zs_minus_income_unif",
    "%zs_minus_ethnic_unif",
    "%zs_minus_citizen_unif",
    "%male",
    "%race",
    "%hhincome.*"
  ),
  dict = c(
    "women_index_unif" = "Gender index",
    "redist_index_unif" = "Pro-redist. index",
    "race_index_unif" = "Race index",
    "immig_index_unif" = "Anti-immigration index",
    "zs_minus_income_unif" = "Zero-sum index",
    "zs_minus_ethnic_unif" = "Zero-sum index",
    "zs_minus_citizen_unif" = "Zero-sum index",
    "zs4_unif" = "Zero-sum index",
    "male" = "Male",
    "female" = "Female",
    "hhincome7000" = "0-25K",
    "hhincome32500" = "25-55K",
    "hhincome65000" = "55-100K",
    "hhincome125000" = "100K+",
    "race3 $=$ Black" = "Black",
    "race3 $=$ White" = "White",
    "first_genTRUE" = "Immigrant",
    "second_genTRUE" = "Child of immigrant",
    "third_genTRUE" = "Grandchild of immigrant"
    
  ),
  extralines = list(
    "-Demographic controls" = rep("\\checkmark", 7),
    "-Wave fixed effects" = rep("\\checkmark", 7),
    NA,
    
    "-Adjusted zero-sum index" = c("", "\\checkmark", "", "", "\\checkmark", "", "\\checkmark")
  ),
  file = file.path(tab_dir, "baseline", "zs_policy_hetero_full.tex"),
  # Common args
  tex = TRUE,
  signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
  se.row = FALSE,
  replace = TRUE,
  fitstat = ~ n + r2
)

################################################################################
# Estimate correlations with policy views

# Main policies
coefs <- tibble()
for (outcome in paste0(outcomes, "_unif")) {
  
  for (zs in c(paste0(zs_vars, "_unif"), "zs_minus", "zs_hq1_minus", "zs_hq2_minus", "zs_2statement_minus")) {
    
    if (zs == "zs_minus" & outcome %in% paste0(redist_outcomes, "_unif")) {
      zs_var <- "zs_minus_income_unif"
    } else if (zs == "zs_minus" & outcome %in% paste0(immig_outcomes, "_unif")) {
      zs_var <- "zs_minus_citizen_unif"
    } else if (zs == "zs_minus" & outcome %in% paste0(race_outcomes, "_unif")) {
      zs_var <- "zs_minus_ethnic_unif"
    } else if (zs == "zs_minus") {
      next
    } else if (zs == "zs_2statement_minus" & outcome %in% paste0(immig_outcomes, "_unif")) {
      zs_var <- "zs_2statement_minus_citizen_unif"
    } else if (zs == "zs_2statement_minus" & outcome %in% paste0(race_outcomes, "_unif")) {
      zs_var <- "zs_2statement_minus_ethnic_unif"
    } else if (zs == "zs_2statement_minus" & outcome %in% paste0(redist_outcomes, "_unif")) {
      zs_var <- "zs_2statement_minus_income_unif"
    } else if (zs == "zs_2statement_minus") {
      next
    } else if (zs == "zs_hq1_minus" & outcome %in% paste0(redist_outcomes, "_unif")) {
      zs_var <- "zs_hq1_minus_income_unif"
    } else if (zs == "zs_hq1_minus" & outcome %in% paste0(immig_outcomes, "_unif")) {
      zs_var <- "zs_hq1_minus_citizen_unif"
    } else if (zs == "zs_hq1_minus" & outcome %in% paste0(race_outcomes, "_unif")) {
      zs_var <- "zs_hq1_minus_ethnic_unif"
    } else if (zs == "zs_hq1_minus") {
      next
    } else if (zs == "zs_hq2_minus" & outcome %in% paste0(redist_outcomes, "_unif")) {
      zs_var <- "zs_hq2_minus_income_unif"
    } else if (zs == "zs_hq2_minus" & outcome %in% paste0(immig_outcomes, "_unif")) {
      zs_var <- "zs_hq2_minus_citizen_unif"
    } else if (zs == "zs_hq2_minus" & outcome %in% paste0(race_outcomes, "_unif")) {
      zs_var <- "zs_hq2_minus_ethnic_unif"
    } else if (zs == "zs_hq2_minus") {
      next
    } else {
      zs_var <- zs
    }
    
    est_df <- df |>
      filter(!is.na(get(outcome)), !is.na(get(zs_var)))
    
    if (nrow(est_df) > 0) {
      
      res1 <- feols(
        .[outcome] ~ .[zs_var] + female*age + female*age^2 |
          wave + born_us,
        data = df,
        vcov = "hetero"
      )
      
      res2 <- feols(
        .[outcome] ~ .[zs_var] + female*age + female*age^2 +
          i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
          wave + race + born_us + democrat + hhincome + education,
        data = df,
        vcov = "hetero"
      )
      
      res3 <- feols(
        .[outcome] ~ .[zs_var] + female*age + female*age^2 +
          i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") +
          luck_effort_unif + universalism_unif + tradition_unif + mobility_unif +
          trust_dum_unif + trust_gov_unif + religion_imp_unif |
          wave + race + born_us + democrat + hhincome + education,
        data = df,
        vcov = "hetero"
      )
      
      list(res1, res2, res3) |>
        map_dfr(tidy, conf.int = TRUE, .id = "spec") |>
        mutate(
          outcome = outcome,
          zs_var = zs
        ) |>
        bind_rows(coefs) -> coefs
    }
  }
}

# Other policies
coefs_other <- tibble()
for (outcome in paste0(other_outcomes, "_unif")) {
  
  zs_var <- "zs4_unif"    
  est_df <- df |>
    filter(!is.na(get(outcome)), !is.na(get(zs_var)))
  
  if (nrow(est_df) > 0) {
    
    res1 <- feols(
      .[outcome] ~ .[zs_var] + female*age + female*age^2 |
        wave + born_us,
      data = df,
      vcov = "hetero"
    )
    
    res2 <- feols(
      .[outcome] ~ .[zs_var] + female*age + female*age^2 +
        i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + race + born_us + democrat + hhincome + education,
      data = df,
      vcov = "hetero"
    )
    
    res3 <- feols(
      .[outcome] ~ .[zs_var] + female*age + female*age^2 +
        i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") + 
        luck_effort_unif + universalism_unif + tradition_unif + mobility_unif +
        trust_dum_unif + trust_gov_unif + religion_imp_unif |
        wave + race + born_us + democrat + hhincome + education,
      data = df,
      vcov = "hetero"
    )
    
    list(res1, res2, res3) |>
      map_dfr(tidy, conf.int = TRUE, .id = "spec") |>
      mutate(
        outcome = outcome,
        zs_var = zs_var
      ) |>
      bind_rows(coefs_other) -> coefs_other
  }
}

################################################################################
# Make figures

plt_df <- coefs |>
  filter(
    grepl("zs", term)
  ) |>
  mutate(
    grp = case_when(
      outcome %in% paste0(redist_outcomes, "_unif") ~ "Redistribution",
      outcome %in% paste0(race_outcomes, "_unif") ~ "Race",
      outcome %in% paste0(immig_outcomes, "_unif") ~ "Immigration",
      outcome %in% paste0(women_outcomes, "_unif") ~ "Gender",
      outcome %in% paste0(other_outcomes, "_unif") ~ "Infrastructure",
    ),
    grp = factor(
      grp,
      levels = c("Redistribution", "Race", "Gender", "Immigration", "Infrastructure"),
    ),
    outcome = factor(outcome, levels = paste0(outcomes, "_unif"), labels = names(outcomes)),
    zs_var = factor(
      zs_var,
      levels = c(paste0(zs_vars, "_unif"), "zs_minus", "zs_hq1_minus", "zs_hq2_minus","zs_2statement_minus"),
      labels = c(names(zs_vars), "PC -mech.", "HQ 1 -mech.", "HQ 2 -mech.","2S -mech.")),
    spec = factor(
      spec,
      levels = 1:3,
      labels = c( 
        "Baseline", "Demographics", "Demographics + beliefs"
      )
    )
  )

plt_other <- coefs_other |>
  filter(
    grepl("zs", term)
  ) |>
  mutate(
    grp = case_when(
      outcome %in% paste0(other_outcomes, "_unif") ~ "Other policy outcomes"
    ),
    grp = factor(
      grp,
      levels = c("Other policy outcomes"),
    ),
    outcome = factor(outcome, levels = paste0(other_outcomes, "_unif"), labels = names(other_outcomes)),
    zs_var = factor(
      zs_var,
      levels = c(paste0(zs_vars, "_unif"), "zs_minus", "zs_hq_minus", "zs_hq1_minus", "zs_hq2_minus","zs_2statement_minus"),
      labels = c(names(zs_vars), "PC -mech.", "HQ -mech.", "HQ 1 -mech.", "HQ 2 -mech.","2S -mech.")),
    spec = factor(
      spec,
      levels = 1:3,
      labels = c( 
        "Baseline", "Demographics", "Demographics + beliefs"
      )
    )
  )

# Full version (for appendix)
plt_df |>
  filter(
    zs_var %in% c("PC", "PC -mech.")
  ) |>
  mutate(
    zs_var = factor(
      zs_var,
      levels = c("PC", "PC -mech."),
      labels = c("Zero-sum index (0 to 1)", "Adjusted zero-sum index (0 to 1)")
    )
  ) |>
  ggplot(aes(x = estimate, xmin = conf.low, xmax = conf.high, y = outcome, color = spec, shape = spec)) +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = .5) +
  geom_point(position = position_dodge2(.7, reverse = TRUE)) +
  geom_linerange(position = position_dodge2(.7, reverse = TRUE)) +
  facet_grid(
    rows = vars(grp),
    cols = vars(zs_var),
    scales = "free_y",
    space = "free_y",
    switch = "y"
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor = element_blank(),
    panel.spacing.y = unit(1.5, "lines"),
    panel.spacing.x = unit(2, "lines"),
    legend.position = "top",
    axis.text.y = element_markdown(),
    strip.text.y.left = element_blank(),
    strip.text.x = element_markdown(),
    legend.title = element_markdown(),
    legend.box = "vertical",
    legend.margin = margin(),
  ) +
  labs(
    x = "Coefficient on zero-sum index",
    y = "",
    color = "Zero-sum coefficient<br>with these controls:",
    shape = "Zero-sum coefficient<br>with these controls:"
  ) +
  scale_shape_manual(values=c(15, 16, 17, 8)) +
  scale_x_continuous(breaks = c(-.3, 0, .3), limits = c(-.3, NA)) +
  scale_color_manual(values = c("#FE6100", "#648FFF", "#DC267F"))
ggsave(file.path(fig_dir, "baseline", "policies_all.pdf"), width = 10, height = 9) 


# Abbreviated version (for main text)
plt_df |>
  filter(
    zs_var %in% c("PC", "PC -mech."),
    grepl("Pro-redistribution", outcome) | grepl("Race attitudes", outcome) |
      grepl("Anti-immigration index", outcome) | grepl("Gender attitudes index", outcome)
  ) |>
  mutate(
    zs_var = factor(
      zs_var,
      levels = c("PC", "PC -mech."),
      labels = c("Zero-sum index (0 to 1)", "Adjusted zero-sum index (0 to 1)")
    ))|>
  ggplot(aes(x = estimate, xmin = conf.low, xmax = conf.high, y = outcome, color = spec, shape = spec)) +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = .5) +
  geom_point(position = position_dodge2(.7, reverse = TRUE)) +
  geom_linerange(position = position_dodge2(.7, reverse = TRUE)) +
  facet_grid(
    rows = vars(grp),
    cols = vars(zs_var),
    scales = "free_y",
    space = "free_y",
    switch = "y"
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor = element_blank(),
    panel.spacing.y = unit(1, "lines"),
    panel.spacing.x = unit(2, "lines"),
    legend.position = "top",
    axis.text.y = element_markdown(),
    strip.text.y.left = element_blank(),
    strip.text.x = element_markdown(),
    legend.box = "vertical",
    legend.margin = margin(),
    legend.title = element_markdown()
  ) +
  labs(
    x = "Coefficient on zero-sum index",
    y = "",
    color = "Zero-sum coefficient<br>with these controls:",
    shape = "Zero-sum coefficient<br>with these controls:"
  ) +
  scale_shape_manual(values=c(15, 16, 17, 8)) +
  scale_color_manual(values = c("#FE6100", "#648FFF", "#DC267F")) +
  xlim(-.1, NA)
ggsave(file.path(fig_dir, "baseline", "policies.pdf"), width = 8, height = 4) # FIGURE 6 REVISED

# Version with other policy outcomes
plt_other |>
  filter(
    (zs_var == "PC")  ) |>
  mutate(
    zs_var = factor(
      zs_var,
      levels = c("PC"),
      labels =  "Zero-sum index (0 to 1)",
    )) |>
  ggplot(aes(x = estimate, xmin = conf.low, xmax = conf.high, y = outcome, color = spec, shape = spec)) +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = .5) +
  geom_point(position = position_dodge2(.7, reverse = TRUE)) +
  geom_linerange(position = position_dodge2(.7, reverse = TRUE)) +
  facet_grid(
    rows = vars(grp),
    cols = vars(zs_var),
    scales = "free_y",
    space = "free_y",
    switch = "y"
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor = element_blank(),
    panel.spacing.y = unit(1, "lines"),
    panel.spacing.x = unit(2, "lines"),
    legend.position = "top",
    axis.text.y = element_markdown(),
    strip.text.y.left = element_blank(),
    strip.text.x = element_markdown(),
    legend.box = "vertical",
    legend.margin = margin(),
    legend.title = element_markdown()
  ) +
  labs(
    x = "Coefficient on zero-sum index",
    y = "",
    color = "Zero-sum coefficient<br>with these controls:",
    shape = "Zero-sum coefficient<br>with these controls:"
  ) +
  scale_shape_manual(values = c(15, 16, 17, 8)) +
  scale_color_manual(values = c("#FE6100", "#648FFF", "#DC267F")) +
  xlim(-.1, 0.25)
ggsave(file.path(fig_dir, "baseline", "policies_other_outcomes.pdf"), width = 10, height = 4) 

# 2-statement index 
plt_df |>
  filter(
    zs_var %in% c("2-statement", "2S -mech."),
    grepl("Pro-redistribution", outcome) | grepl("Race attitudes", outcome) |
      grepl("Anti-immigration index", outcome) | grepl("Gender attitudes index", outcome)
  ) |>
  mutate(
    zs_var = factor(
      zs_var,
      levels = c("2-statement", "2S -mech."),
      labels = c(        "Zero-sum index (0 to 1)",
                         "Adjusted zero-sum index (0 to 1)")
    )
  ) |>
  ggplot(aes(x = estimate, xmin = conf.low, xmax = conf.high, y = outcome, color = spec, shape = spec)) +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = .5) +
  geom_point(position = position_dodge2(.7, reverse = TRUE)) +
  geom_linerange(position = position_dodge2(.7, reverse = TRUE)) +
  facet_grid(
    rows = vars(grp),
    cols = vars(zs_var),
    scales = "free_y",
    space = "free_y",
    switch = "y"
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor = element_blank(),
    panel.spacing.y = unit(1, "lines"),
    panel.spacing.x = unit(2, "lines"),
    legend.position = "top",
    axis.text.y = element_markdown(),
    strip.text.y.left = element_blank(),
    strip.text.x = element_markdown(),
    legend.box = "vertical",
    legend.margin = margin(),
    legend.title = element_markdown()
  ) +
  labs(
    x = "Coefficient on zero-sum index",
    y = "",
    color = "Zero-sum coefficient<br>with these controls:",
    shape = "Zero-sum coefficient<br>with these controls:"
  ) +
  scale_shape_manual(values=c(15, 16, 17, 8)) +
  scale_color_manual(values = c("#FE6100", "#648FFF", "#DC267F")) +
  xlim(-.1, NA)
ggsave(file.path(fig_dir, "2statement", "policies.pdf"), width = 8, height = 4)

# High-quality respondents 1
plt_df |>
  filter(
    zs_var %in% c("High-quality 1", "HQ 1 -mech."),
    grepl("Pro-redistribution", outcome) | grepl("Race attitudes", outcome) |
      grepl("Anti-immigration index", outcome) | grepl("Gender attitudes index", outcome)
  ) |>
  mutate(
    zs_var = factor(
      zs_var,
      levels = c("High-quality 1", "HQ 1 -mech."),
      labels = c("Zero-sum index (0 to 1)", "Adjusted zero-sum index (0 to 1)")
    )
  ) |>
  ggplot(aes(x = estimate, xmin = conf.low, xmax = conf.high, y = outcome, color = spec, shape = spec)) +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = .5) +
  geom_point(position = position_dodge2(.7, reverse = TRUE)) +
  geom_linerange(position = position_dodge2(.7, reverse = TRUE)) +
  facet_grid(
    rows = vars(grp),
    cols = vars(zs_var),
    scales = "free_y",
    space = "free_y",
    switch = "y"
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor = element_blank(),
    panel.spacing.y = unit(1, "lines"),
    panel.spacing.x = unit(2, "lines"),
    legend.position = "top",
    axis.text.y = element_markdown(),
    strip.text.y.left = element_blank(),
    strip.text.x = element_markdown(),
    legend.box = "vertical",
    legend.margin = margin(),
    legend.title = element_markdown()
  ) +
  labs(
    x = "Coefficient on zero-sum index",
    y = "",
    color = "Zero-sum coefficient<br>with these controls:",
    shape = "Zero-sum coefficient<br>with these controls:"
  ) +
  scale_shape_manual(values=c(15, 16, 17, 8)) +
  scale_color_manual(values = c("#FE6100", "#648FFF", "#DC267F")) +
  xlim(-.1, NA)
ggsave(file.path(fig_dir, "hq1", "policies.pdf"), width = 8, height = 4)

# High-quality respondents 2

plt_df |>
  filter(
    zs_var %in% c("High-quality 2", "HQ 2 -mech."),
    grepl("Pro-redistribution", outcome) | grepl("Race attitudes", outcome) |
      grepl("Anti-immigration index", outcome) | grepl("Gender attitudes index", outcome)
  ) |>
  mutate(
    zs_var = factor(
      zs_var,
      levels = c("High-quality 2", "HQ 2 -mech."),
      labels = c("Zero-sum index (0 to 1)", "Adjusted zero-sum index (0 to 1)")
    )
  ) |>
  ggplot(aes(x = estimate, xmin = conf.low, xmax = conf.high, y = outcome, color = spec, shape = spec)) +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = .5) +
  geom_point(position = position_dodge2(.7, reverse = TRUE)) +
  geom_linerange(position = position_dodge2(.7, reverse = TRUE)) +
  facet_grid(
    rows = vars(grp),
    cols = vars(zs_var),
    scales = "free_y",
    space = "free_y",
    switch = "y"
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor = element_blank(),
    panel.spacing.y = unit(1, "lines"),
    panel.spacing.x = unit(2, "lines"),
    legend.position = "top",
    axis.text.y = element_markdown(),
    strip.text.y.left = element_blank(),
    strip.text.x = element_markdown(),
    legend.box = "vertical",
    legend.margin = margin(),
    legend.title = element_markdown()
  ) +
  labs(
    x = "Coefficient on zero-sum index",
    y = "",
    color = "Zero-sum coefficient<br>with these controls:",
    shape = "Zero-sum coefficient<br>with these controls:"
  ) +
  scale_shape_manual(values=c(15, 16, 17, 8)) +
  scale_color_manual(values = c("#FE6100", "#648FFF", "#DC267F")) +
  xlim(-.1, NA)
ggsave(file.path(fig_dir, "hq2", "policies.pdf"), width = 8, height = 4)

################################################################################
# Standardized beta coefficients w/ ZS vs. the other measures

# Regression for redist_index_z
res1 <- feols(
  redist_index_z ~ sw(zs4_z, zs_minus_income_z, luck_effort_z, universalism_z, tradition_z, mobility_z,
                       trust_dum_z, trust_gov_z, religion_imp_z) + 
    female * age + female * age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + democrat + education,
  data = df,
  vcov = "hetero"
)

# Regression for women_index_z
res2 <- feols(
  women_index_z ~ sw(zs4_z, luck_effort_z, universalism_z, tradition_z, mobility_z,
                     trust_dum_z, trust_gov_z, religion_imp_z) + 
    female * age + female * age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + democrat + education,
  data = df,
  vcov = "hetero"
)

# Regression for immig_index_z
res3 <- feols(
  immig_index_z ~  sw(zs4_z, zs_minus_citizen_z, luck_effort_z, universalism_z, tradition_z, mobility_z,
                      trust_dum_z, trust_gov_z, religion_imp_z) + 
    female * age + female * age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + democrat + education,
  data = df,
  vcov = "hetero"
)

# Regression for race_index_z
res4 <- feols(
  race_index_z ~ sw(zs4_z, zs_minus_ethnic_z,luck_effort_z, universalism_z, tradition_z, mobility_z,
                     trust_dum_z, trust_gov_z, religion_imp_z) + 
    female * age + female * age^2 +
    i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + democrat + education,
  data = df,
  vcov = "hetero"
)


## 1
plot1 <- coeftable(res1) |>
  filter(str_detect(coefficient, "_z")) |>
  mutate(
    est = abs(Estimate),
    conf.low = est - 1.96 * `Std. Error`,
    conf.high = est + 1.96 * `Std. Error`,
    lhs = factor("redist_index_z", labels="Pro-redistribution index"),
    coefficient = factor(
      coefficient,
      levels = paste0(
        c(
          "zs4",
          "zs_minus_income",
          "luck_effort",
          "mobility",
          "universalism",
          "tradition",
          "trust_dum",
          "trust_gov",
          "religion_imp"
        ),
        "_z"
      ), labels = c(
        "Zero-sum index",
        "Adjusted zero-sum Index",
        "Luck more imp. than effort",
        "Perceived mobility",
        "More universalist",
        "Tradition is important",
        "Generalized trust",
        "Trust in government",
        "Importance of religion"
      )
    )
  ) |>
  ggplot(aes(x = est, xmin = conf.low, xmax = conf.high, y = fct_rev(coefficient))) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_point(position = position_dodge2(.5)) +
  geom_linerange(position = position_dodge2(.5)) +
  theme_minimal() +
  labs(
    x = "",
    y = "",
    color = "",
    shape = ""
  ) +
  facet_wrap(~ lhs) +
  guides(color = guide_legend(reverse = TRUE)) +
  theme(
    panel.grid.minor = element_blank(),
    legend.position = "none",
    panel.spacing = unit(2, "lines"),
    strip.text.x = element_markdown(size=14),
    axis.text.y = element_markdown(size=12)
  )

## 2 
plot2 <- coeftable(res2) |>
  filter(str_detect(coefficient, "_z")) |>
  mutate(
    est = abs(Estimate),
    conf.low = est - 1.96 * `Std. Error`,
    conf.high = est + 1.96 * `Std. Error`,
    lhs = factor("women_index_z" ,labels = "Gender attitudes index"),
    coefficient = factor(
      coefficient,
      levels = paste0(
        c(
          "zs4",
          "zs_minus_income",
          "luck_effort",
          "mobility",
          "universalism",
          "tradition",
          "trust_dum",
          "trust_gov",
          "religion_imp"
        ),
        "_z"
      ), labels = c(
        "Zero-sum index",
        "Adjusted zero-sum Index",
        "Luck more imp. than effort",
        "Perceived mobility",
        "More universalist",
        "Tradition is important",
        "Generalized trust",
        "Trust in government",
        "Importance of religion"
      )
    )
  )

placeholder_row <- data.frame(
  coefficient = factor("Adjusted zero-sum index", levels = levels(plot2$coefficient)),
  est = NA,
  conf.low = NA,
  conf.high = NA,
  lhs = factor("women_index_z", labels ="Gender attitudes index")
)

plot2 <- bind_rows(plot2, placeholder_row) |>
  ggplot(aes(x = est, xmin = conf.low, xmax = conf.high, y = fct_rev(coefficient))) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_point(position=position_dodge2(.5)) +
  geom_linerange(position=position_dodge2(.5)) +
  theme_minimal() +
  labs(
    x = "",
    y = "",
    color = "",
    shape = ""
  ) +
  facet_wrap(~ lhs) +
  guides(color = guide_legend(reverse = TRUE)) +
  theme(
    panel.grid.minor = element_blank(),
    legend.position = "none",
    panel.spacing = unit(2, "lines"),
    strip.text.x = element_markdown(size=14),
    axis.text.y = element_markdown(size=12)
  )

## 3
plot3 <- coeftable(res3) |>
  filter(str_detect(coefficient, "_z")) |>
  mutate(
    est = abs(Estimate),
    conf.low = est - 1.96 * `Std. Error`,
    conf.high = est + 1.96 * `Std. Error`,
    lhs = factor("immig_index_z" ,labels="Anti-immigration index"),
    coefficient = factor(
      coefficient, levels = paste0(
        c(
          "zs4",
          "zs_minus_citizen",
          "luck_effort",
          "mobility",
          "universalism",
          "tradition",
          "trust_dum",
          "trust_gov",
          "religion_imp"
        ),
        "_z"
      ), labels = c(
        "Zero-sum index",
        "Adjusted zero-sum index",
        "Luck more imp. than effort",
        "Perceived mobility",
        "More universalist",
        "Tradition is important",
        "Generalized trust",
        "Trust in government",
        "Importance of religion"
      )
    )
  ) |> 
  ggplot(aes(x = est, xmin = conf.low, xmax = conf.high, y = fct_rev(coefficient))) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_point(position=position_dodge2(.5)) +
  geom_linerange(position=position_dodge2(.5)) +
  theme_minimal() +
  labs(
    x = "",
    y = "",
    color = "",
    shape = ""
  ) +
  facet_wrap(~ lhs) +
  guides(color = guide_legend(reverse = TRUE)) +
  theme(
    panel.grid.minor = element_blank(),
    legend.position = "none",
    panel.spacing = unit(2, "lines"),
    strip.text.x = element_markdown(size=14),
    axis.text.y = element_markdown(size=12)
  )

## 4
plot4 <- coeftable(res4) |>
  filter(str_detect(coefficient, "_z")) |>
  mutate(
    est = abs(Estimate),
    conf.low = est - 1.96 * `Std. Error`,
    conf.high = est + 1.96 * `Std. Error`,
    lhs = factor("race_index_z", labels = "Race attitudes index"),
    coefficient = factor(
      coefficient,
      levels = paste0(
        c(
          "zs4",
          "zs_minus_ethnic",
          "luck_effort",
          "mobility",
          "universalism",
          "tradition",
          "trust_dum",
          "trust_gov",
          "religion_imp"
        ),
        "_z"
      ), labels = c(
        "Zero-sum index",
        "Adjusted zero-sum index",
        "Luck more imp. than effort",
        "Perceived mobility",
        "More universalist",
        "Tradition is important",
        "Generalized trust",
        "Trust in government",
        "Importance of religion"
      )
    )
  ) |> 
  ggplot(aes(x = est, xmin = conf.low, xmax = conf.high, y = fct_rev(coefficient))) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_point(position=position_dodge2(.5)) +
  geom_linerange(position=position_dodge2(.5)) +
  theme_minimal() +
  labs(
    x = "",
    y = "",
    color = "",
    shape = ""
  ) +
  facet_wrap(~ lhs) +
  guides(color = guide_legend(reverse = TRUE)) +
  theme(
    panel.grid.minor = element_blank(),
    legend.position = "none",
    panel.spacing = unit(2, "lines"),
    strip.text.x = element_markdown(size=14),
    axis.text.y = element_markdown(size=12)
  )

plot <- grid.arrange(
  plot1,
  plot2,
  plot3,
  plot4,
  ncol = 2,
  nrow = 2,
  bottom = textGrob("Standardized coefficient (absolute value)", gp = gpar(fontsize = 14))
)

ggsave(
  file.path(fig_dir, "baseline", "policies_standardized_coefs.pdf"),
  plot = plot,
  width = 12,
  height = 8
) 