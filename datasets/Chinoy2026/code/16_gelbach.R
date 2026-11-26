rm(list = ls())

here::i_am(file.path("code", "16_gelbach.R"))
library(here)
source(here("code", "config.R"))

################################################################################
# Load survey data

df <- read_parquet(here("data", "analysis", "analysis.parquet"))

df <- df |>
  mutate(across(
    all_of(c(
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
      z = ~ scale(.)[,1]
    )
  ))

################################################################################
# Gelbach decomposition

gelbach_decomp <- function(outcome, focal_var, x2_cols) {
  
  est_df <- df |>
    filter(
      !is.na(get(outcome)),
      !is.na(get(focal_var)),
    ) |>
    drop_na(all_of(x2_cols), female, age, hhincome, race, democrat, education)
  
  short <- feols(
    .[outcome] ~ .[focal_var] + female*age + female*age^2 +
      i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + race + born_us + democrat + hhincome + education,
    data = est_df
  )
  
  long <- feols(
    .[outcome] ~ .[focal_var] + .[x2_cols] + female*age + female*age^2 +
      i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + race + born_us + democrat + hhincome + education,
    data = est_df
  )
  
  aux <- feols(
    .[x2_cols] ~ .[focal_var] + female*age + female*age^2 +
      i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + race + born_us + democrat + hhincome + education,
    data = est_df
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
  "mobility_z",
  "universalism_z",
  "tradition_z",
  "trust_dum_z",
  "trust_gov_z",
  "religion_imp_z"
)

outcome_focal_var_pairs <- list(
  redist_index_z = "zs_minus_income_z",
  race_index_z = "zs_minus_ethnic_z",
  women_index_z = "zs4_z",
  immig_index_z = "zs_minus_citizen_z"
)

outcome_focal_var_pairs_hq1 <- list(
  redist_index_z = "zs_hq1_minus_income_z",
  race_index_z = "zs_hq1_minus_ethnic_z",
  women_index_z = "zs4_hq1_z",
  immig_index_z = "zs_hq1_minus_citizen_z"
)

outcome_focal_var_pairs_hq2 <- list(
  redist_index_z = "zs_hq2_minus_income_z",
  race_index_z = "zs_hq2_minus_ethnic_z",
  women_index_z = "zs4_hq2_z",
  immig_index_z = "zs_hq2_minus_citizen_z"
)

outcome_focal_var_pairs_2statement <- list(
  redist_index_z = "zs_2statement_minus_income_z",
  race_index_z = "zs_2statement_minus_ethnic_z",
  women_index_z = "zs_2statement_con_z",
  immig_index_z = "zs_2statement_minus_citizen_z"
)

################################################################################
# Baseline plot

plt_df <- map_dfr(
  c("redist_index_z", "race_index_z", "women_index_z", "immig_index_z"),
  gelbach_decomp,
  "zs4_z",
  x2_cols
) |>
  pivot_longer(
    cols = all_of(x2_cols)
  ) |>
  mutate(
    name = factor(
      name,
      levels = paste0(c("luck_effort", "mobility", "universalism", "tradition",
                        "trust_dum", "trust_gov", "religion_imp"), "_z"),
      labels = c("Luck more imp. than effort", "Perceived mobility",
                 "More universalist", "Tradition is important", "Generalized trust",
                 "Trust in government", "Importance of religion")
    ),
    outcome = factor(
      outcome,
      levels = paste0(c("redist_index", "race_index", "women_index", "immig_index"), "_z"),
      labels = c("Pro-redistribution index", "Race attitudes index", "Gender attitudes index", "Anti-immigration index")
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

# NB: "mc" = "mechanical component" of ZS index
plt_df_minus_mc <- map_dfr(
  names(outcome_focal_var_pairs),    
  ~ gelbach_decomp(.x, outcome_focal_var_pairs[[.x]], x2_cols)  
  |>
    pivot_longer(
      cols = all_of(x2_cols)
    ) |>
    mutate(
      name = factor(
        name,
        levels = paste0(c("luck_effort", "mobility", "universalism", "tradition",
                          "trust_dum", "trust_gov", "religion_imp"), "_z"),
        labels = c("Luck more imp. than effort", "Perceived mobility",
                   "More universalist", "Tradition is important", "Generalized trust",
                   "Trust in government", "Importance of religion")
      ),
      outcome = factor(
        outcome,
        levels = paste0(c("redist_index", "race_index", "women_index", "immig_index"), "_z"),
        labels = c("Pro-redistribution index", "Race attitudes index", "Gender attitudes index", "Anti-immigration index")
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
)

create_blank_data <- function(outcome, name_levels, x2_cols) {
  tibble(
    outcome = "Gender attitudes index",
    name = factor(name_levels, levels = levels(plt_df_minus_mc$name)),
    value = NA_real_,
    short = NA_real_,
    long = NA_real_,
    xmin = NA_real_,
    xmax = NA_real_
  )
}

name_levels <- c(
  "Luck more imp. than effort",
  "Perceived mobility",
  "More universalist",
  "Tradition is important",
  "Generalized trust",
  "Trust in government",
  "Importance of religion"
)

blank_data <- create_blank_data("women_index_z", name_levels, x2_cols)

desired_order <- c(
  "Pro-redistribution index",
  "Race attitudes index",
  "Gender attitudes index",
  "Anti-immigration index"
)

plt_df_minus_mc <- plt_df_minus_mc |> filter(outcome != "Gender attitudes index")

plt_df_minus_mc <- plt_df_minus_mc |>
  bind_rows(blank_data) |>
  arrange(factor(outcome, levels = desired_order), name) |>
  mutate(outcome = factor(
    outcome,
    levels = c(
      "Pro-redistribution index",
      "Race attitudes index",
      "Gender attitudes index",
      "Anti-immigration index"
    ),
  )) 

# Plot 1 (with mechanical question)
plot1 <- ggplot(plt_df, aes(x = xmin, xend = xmax, y = name, yend = name)) +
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
    aes(x = xmin, xend = xmin, y = name, yend = lag_name), linetype = "dotted", alpha = .7
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.spacing = unit(1, "lines"),
    plot.title = element_text(size = 11, face = "bold", hjust = 0.5)
  ) +
  labs(
    x = "",
    y = "",
    title = "Zero-sum index"
  ) +
  xlim(0, .3) +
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
  lemon::facet_rep_wrap(~ outcome, ncol = 1, repeat.tick.labels = TRUE) 

# Plot 2 (without mechanical question)
plot2 <- ggplot(plt_df_minus_mc, aes(x = xmin, xend = xmax, y = name, yend = name)) +
  geom_segment(arrow = arrow(type = "closed", length = unit(.2, "lines")), alpha = .6) +
  geom_point(
    aes(x = long, y = name, color = "#1b9e77", shape = "16"),
    size = 2,
    data = plt_df_minus_mc |> filter(seq(1, n()) == n())
  ) +
  geom_point(
    aes(x = short, y = name, color = "#d95f02", shape = "17"),
    size = 2,
    data = plt_df_minus_mc |> filter(seq(1, n()) == 1)
  ) +
  geom_segment(
    data = plt_df_minus_mc |> mutate(lag_name = lag(name)) |> filter(seq(1, n()) != 1),
    aes(x = xmin, xend = xmin, y = name, yend = lag_name), linetype = "dotted", alpha = .7
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.spacing = unit(1, "lines"),
    plot.title = element_text(size = 11, face = "bold", hjust = 0.5)
  )+
  labs(
    x = "",
    y = "",
    title = "Adjusted zero-sum index") +
  xlim(0, .3) +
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
  )  +
  lemon::facet_rep_wrap(~ outcome, ncol = 1, repeat.tick.labels = TRUE) 

(plot1 + plot2) + 
  plot_layout(ncol = 2, guides = "collect") & 
  theme(legend.position = "top") &
  labs(x = "Coefficient on zero-sum index") 

ggsave(file.path(fig_dir, "baseline", "gelbach_zs_attitudes.pdf"), width = 10, height = 7.5)

################################################################################ 
# High-quality sample 1

plt_df <- map_dfr(
  c("redist_index_z", "race_index_z", "women_index_z", "immig_index_z"),
  gelbach_decomp,
  "zs4_hq1_z",
  x2_cols
) |>
  pivot_longer(
    cols = all_of(x2_cols)
  ) |>
  mutate(
    name = factor(
      name,
      levels = paste0(c("luck_effort", "mobility", "universalism", "tradition",
                        "trust_dum", "trust_gov", "religion_imp"), "_z"),
      labels = c("Luck more imp. than effort", "Perceived mobility",
                 "More universalist", "Tradition is important", "Generalized trust",
                 "Trust in government", "Importance of religion")
    ),
    outcome = factor(
      outcome,
      levels = paste0(c("redist_index", "race_index", "women_index", "immig_index"), "_z"),
      labels = c("Pro-redistribution index", "Race attitudes index", "Gender attitudes index", "Anti-immigration index")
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

plt_df_minus_mc <- map_dfr(
  names(outcome_focal_var_pairs_hq1),    
  ~ gelbach_decomp(.x, outcome_focal_var_pairs_hq1[[.x]], x2_cols)  
  |>
    pivot_longer(
      cols = all_of(x2_cols)
    ) |>
    mutate(
      name = factor(
        name,
        levels = paste0(c("luck_effort", "mobility", "universalism", "tradition",
                          "trust_dum", "trust_gov", "religion_imp"), "_z"),
        labels = c("Luck more imp. than effort", "Perceived mobility",
                   "More universalist", "Tradition is important", "Generalized trust",
                   "Trust in government", "Importance of religion")
      ),
      outcome = factor(
        outcome,
        levels = paste0(c("redist_index", "race_index", "women_index", "immig_index"), "_z"),
        labels = c("Pro-redistribution index", "Race attitudes index", "Gender attitudes index", "Anti-immigration index")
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
)

create_blank_data <- function(outcome, name_levels, x2_cols) {
  tibble(
    outcome = "Gender attitudes index",
    name = factor(name_levels, levels = levels(plt_df_minus_mc$name)),
    value = NA_real_,
    short = NA_real_,
    long = NA_real_,
    xmin = NA_real_,
    xmax = NA_real_
  )
}

name_levels <- c("Luck more imp. than effort", "Perceived mobility",
               "More universalist", "Tradition is important", "Generalized trust",
               "Trust in government", "Importance of religion")
blank_data <- create_blank_data("women_index_z", name_levels, x2_cols)

desired_order <- c("Pro-redistribution index", "Race attitudes index", "Gender attitudes index", "Anti-immigration index")

plt_df_minus_mc <- plt_df_minus_mc |> filter(outcome != "Gender attitudes index")

plt_df_minus_mc <- plt_df_minus_mc |>
  bind_rows(blank_data) |>
  arrange(factor(outcome, levels = desired_order), name) |>
  mutate(outcome = factor(
    outcome,
    levels = c(
      "Pro-redistribution index",
      "Race attitudes index",
      "Gender attitudes index",
      "Anti-immigration index"
    ),
  )) 

# Plot 1 (with mechanical question)
plot1 <- ggplot(plt_df, aes(x = xmin, xend = xmax, y = name, yend = name)) +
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
    aes(x = xmin, xend = xmin, y = name, yend = lag_name), linetype = "dotted", alpha = .7
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.spacing = unit(1, "lines"),
    plot.title = element_text(size = 11, face = "bold", hjust = 0.5)    )+
  labs(
    x = "",
    y = "",
    title='Zero-sum index'
  ) +
  labs(
    x = "",
    y = ""
  ) +
  xlim(0, .3) +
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
  lemon::facet_rep_wrap(~ outcome, ncol = 1, repeat.tick.labels = TRUE) +
  ggtitle("Zero-sum index")


# Plot 2 (without mechanical question)
plot2 <- ggplot(plt_df_minus_mc, aes(x = xmin, xend = xmax, y = name, yend = name)) +
  geom_segment(arrow = arrow(type = "closed", length = unit(.2, "lines")), alpha = .6) +
  geom_point(
    aes(x = long, y = name, color = "#1b9e77", shape = "16"),
    size = 2,
    data = plt_df_minus_mc |> filter(seq(1, n()) == n())
  ) +
  geom_point(
    aes(x = short, y = name, color = "#d95f02", shape = "17"),
    size = 2,
    data = plt_df_minus_mc |> filter(seq(1, n()) == 1)
  ) +
  geom_segment(
    data = plt_df_minus_mc |> mutate(lag_name = lag(name)) |> filter(seq(1, n()) != 1),
    aes(x = xmin, xend = xmin, y = name, yend = lag_name), linetype = "dotted", alpha = .7
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.spacing = unit(1, "lines"),
    plot.title = element_text(size = 11, face = "bold", hjust = 0.5)
  ) +
  labs(
    x = "",
    y = ""
  ) +
  xlim(0, .3) +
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
  lemon::facet_rep_wrap(~ outcome, ncol = 1, repeat.tick.labels = TRUE) +
  ggtitle("Adjusted zero-sum index")

(plot1 + plot2) + 
  plot_layout(ncol = 2, guides = "collect") & 
  theme(legend.position = "top") &
  labs(x = "Coefficient on zero-sum index") 

ggsave(file.path(fig_dir, "hq1", "gelbach_zs_attitudes.pdf"), width = 10, height = 7.5)

################################################################################ 
# High-quality sample 2

plt_df <- map_dfr(
  c("redist_index_z", "race_index_z", "women_index_z", "immig_index_z"),
  gelbach_decomp,
  "zs4_hq2_z",
  x2_cols
) |>
  pivot_longer(
    cols = all_of(x2_cols)
  ) |>
  mutate(
    name = factor(
      name,
      levels = paste0(c("luck_effort", "mobility", "universalism", "tradition",
                        "trust_dum", "trust_gov", "religion_imp"), "_z"),
      labels = c("Luck more imp. than effort", "Perceived mobility",
                 "More universalist", "Tradition is important", "Generalized trust",
                 "Trust in government", "Importance of religion")
    ),
    outcome = factor(
      outcome,
      levels = paste0(c("redist_index", "race_index", "women_index", "immig_index"), "_z"),
      labels = c("Pro-redistribution index", "Race attitudes index", "Gender attitudes index", "Anti-immigration index")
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

plt_df_minus_mc <- map_dfr(
  names(outcome_focal_var_pairs_hq2),    
  ~ gelbach_decomp(.x, outcome_focal_var_pairs_hq2[[.x]], x2_cols)  
  |>
    pivot_longer(
      cols = all_of(x2_cols)
    ) |>
    mutate(
      name = factor(
        name,
        levels = paste0(c("luck_effort", "mobility", "universalism", "tradition",
                          "trust_dum", "trust_gov", "religion_imp"), "_z"),
        labels = c("Luck more imp. than effort", "Perceived mobility",
                   "More universalist", "Tradition is important", "Generalized trust",
                   "Trust in government", "Importance of religion")
      ),
      outcome = factor(
        outcome,
        levels = paste0(c("redist_index", "race_index", "women_index", "immig_index"), "_z"),
        labels = c("Pro-redistribution index", "Race attitudes index", "Gender attitudes index", "Anti-immigration index")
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
)

create_blank_data <- function(outcome, name_levels, x2_cols) {
  tibble(
    outcome = "Gender attitudes index",
    name = factor(name_levels, levels = levels(plt_df_minus_mc$name)),
    value = NA_real_,
    short = NA_real_,
    long = NA_real_,
    xmin = NA_real_,
    xmax = NA_real_
  )
}

name_levels <- c("Luck more imp. than effort", "Perceived mobility",
               "More universalist", "Tradition is important", "Generalized trust",
               "Trust in government", "Importance of religion")
blank_data <- create_blank_data("women_index_z", name_levels, x2_cols)

desired_order <- c("Pro-redistribution index", "Race attitudes index",
                   "Gender attitudes index", "Anti-immigration index")

plt_df_minus_mc <- plt_df_minus_mc |> filter(outcome != "Gender attitudes index")

plt_df_minus_mc <- plt_df_minus_mc |>
  bind_rows(blank_data) |>
  arrange(factor(outcome, levels = desired_order), name) |>
  mutate(outcome = factor(
    outcome,
    levels = c(
      "Pro-redistribution index",
      "Race attitudes index",
      "Gender attitudes index",
      "Anti-immigration index"
    ),
  )) 

# Plot 1 (with mechanical question)
plot1 <- ggplot(plt_df, aes(x = xmin, xend = xmax, y = name, yend = name)) +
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
    aes(x = xmin, xend = xmin, y = name, yend = lag_name), linetype = "dotted", alpha = .7
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.spacing = unit(1, "lines"),
    plot.title = element_text(size = 11, face = "bold", hjust = 0.5)    )+
  labs(
    x = "",
    y = "",
    title='Zero-sum index'
  ) +
  labs(
    x = "",
    y = ""
  ) +
  xlim(0, .3) +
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
  lemon::facet_rep_wrap(~ outcome, ncol = 1, repeat.tick.labels = TRUE) +
  ggtitle("Zero-sum index")

# Plot 2 (without mechanical question)
plot2 <- ggplot(plt_df_minus_mc, aes(x = xmin, xend = xmax, y = name, yend = name)) +
  geom_segment(arrow = arrow(type = "closed", length = unit(.2, "lines")), alpha = .6) +
  geom_point(
    aes(x = long, y = name, color = "#1b9e77", shape = "16"),
    size = 2,
    data = plt_df_minus_mc |> filter(seq(1, n()) == n())
  ) +
  geom_point(
    aes(x = short, y = name, color = "#d95f02", shape = "17"),
    size = 2,
    data = plt_df_minus_mc |> filter(seq(1, n()) == 1)
  ) +
  geom_segment(
    data = plt_df_minus_mc |> mutate(lag_name = lag(name)) |> filter(seq(1, n()) != 1),
    aes(x = xmin, xend = xmin, y = name, yend = lag_name), linetype = "dotted", alpha = .7
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.spacing = unit(1, "lines"),
    plot.title = element_text(size = 11, face = "bold", hjust = 0.5)
  ) +
  labs(
    x = "",
    y = ""
  ) +
  xlim(0, .3) +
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
  lemon::facet_rep_wrap(~ outcome, ncol = 1, repeat.tick.labels = TRUE) +
  ggtitle("Adjusted zero-sum index")

(plot1 + plot2) + 
  plot_layout(ncol = 2, guides = "collect") & 
  theme(legend.position = "top") &
  labs(x = "Coefficient on zero-sum index") 

ggsave(file.path(fig_dir, "hq2", "gelbach_zs_attitudes.pdf"), width = 10, height = 7.5)

################################################################################
# 2-statement

plt_df <- map_dfr(
  c("redist_index_z", "race_index_z", "women_index_z", "immig_index_z"),
  gelbach_decomp,
  "zs_2statement_con_z",
  x2_cols
) |>
  pivot_longer(
    cols = all_of(x2_cols)
  ) |>
  mutate(
    name = factor(
      name,
      levels = paste0(c("luck_effort", "mobility", "universalism", "tradition",
                        "trust_dum", "trust_gov", "religion_imp"), "_z"),
      labels = c("Luck more imp. than effort", "Perceived mobility",
                 "More universalist", "Tradition is important", "Generalized trust",
                 "Trust in government", "Importance of religion")
    ),
    outcome = factor(
      outcome,
      levels = paste0(c("redist_index", "race_index", "women_index", "immig_index"), "_z"),
      labels = c("Pro-redistribution index", "Race attitudes index", "Gender attitudes index", "Anti-immigration index")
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

plt_df_minus_mc <- map_dfr(
  names(outcome_focal_var_pairs_2statement),    
  ~ gelbach_decomp(.x, outcome_focal_var_pairs_2statement[[.x]], x2_cols)  
  |>
    pivot_longer(
      cols = all_of(x2_cols)
    ) |>
    mutate(
      name = factor(
        name,
        levels = paste0(c("luck_effort", "mobility", "universalism", "tradition",
                          "trust_dum", "trust_gov", "religion_imp"), "_z"),
        labels = c("Luck more imp. than effort", "Perceived mobility",
                   "More universalist", "Tradition is important", "Generalized trust",
                   "Trust in government", "Importance of religion")
      ),
      outcome = factor(
        outcome,
        levels = paste0(c("redist_index", "race_index", "women_index", "immig_index"), "_z"),
        labels = c("Pro-redistribution index", "Race attitudes index", "Gender attitudes index", "Anti-immigration index")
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
)

create_blank_data <- function(outcome, name_levels, x2_cols) {
  tibble(
    outcome = "Gender attitudes index",
    name = factor(name_levels, levels = levels(plt_df_minus_mc$name)),
    value = NA_real_,
    short = NA_real_,
    long = NA_real_,
    xmin = NA_real_,
    xmax = NA_real_
  )
}

name_levels <- c(
  "Luck more imp. than effort",
  "Perceived mobility",
  "More universalist",
  "Tradition is important",
  "Generalized trust",
  "Trust in government",
  "Importance of religion"
)
blank_data <- create_blank_data("women_index_z", name_levels, x2_cols)

desired_order <- c(
  "Pro-redistribution index",
  "Race attitudes index",
  "Gender attitudes index",
  "Anti-immigration index"
)

plt_df_minus_mc <- plt_df_minus_mc |> filter(outcome != "Gender attitudes index")

plt_df_minus_mc <- plt_df_minus_mc |>
  bind_rows(blank_data) |>
  arrange(factor(outcome, levels = desired_order), name) |>
  mutate(outcome = factor(
    outcome,
    levels = c(
      "Pro-redistribution index",
      "Race attitudes index",
      "Gender attitudes index",
      "Anti-immigration index"
    ),
  )) 

# Plot 1 (with mechanical question)
plot1 <- ggplot(plt_df, aes(x = xmin, xend = xmax, y = name, yend = name)) +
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
    aes(x = xmin, xend = xmin, y = name, yend = lag_name), linetype = "dotted", alpha = .7
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.spacing = unit(1, "lines"),
    plot.title = element_text(size = 11, face = "bold", hjust = 0.5)    )+
  labs(
    x = "",
    y = "",
    title="Zero-sum index"
  ) +
  labs(
    x = "",
    y = ""
  ) +
  xlim(-.025, .3) +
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
  lemon::facet_rep_wrap(~ outcome, ncol = 1, repeat.tick.labels = TRUE) +
  ggtitle("Zero-sum index")


# Plot 2 (without mechanical question)
plot2 <- ggplot(plt_df_minus_mc, aes(x = xmin, xend = xmax, y = name, yend = name)) +
  geom_segment(arrow = arrow(type = "closed", length = unit(.2, "lines")), alpha = .6) +
  geom_point(
    aes(x = long, y = name, color = "#1b9e77", shape = "16"),
    size = 2,
    data = plt_df_minus_mc |> filter(seq(1, n()) == n())
  ) +
  geom_point(
    aes(x = short, y = name, color = "#d95f02", shape = "17"),
    size = 2,
    data = plt_df_minus_mc |> filter(seq(1, n()) == 1)
  ) +
  geom_segment(
    data = plt_df_minus_mc |> mutate(lag_name = lag(name)) |> filter(seq(1, n()) != 1),
    aes(x = xmin, xend = xmin, y = name, yend = lag_name), linetype = "dotted", alpha = .7
  ) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.spacing = unit(1, "lines"),
    plot.title = element_text(size = 11, face = "bold", hjust = 0.5)
  ) +
  labs(
    x = "",
    y = ""
  ) +
  xlim(-.025, .3) +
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
  lemon::facet_rep_wrap(~ outcome, ncol = 1, repeat.tick.labels = TRUE) +
  ggtitle("Adjusted zero-sum index")

(plot1 + plot2) +
  plot_layout(ncol = 2, guides = "collect") &
  theme(legend.position = "top") &
  labs(x = "Coefficient on zero-sum index")

ggsave(
  file.path(fig_dir, "2statement", "gelbach_zs_attitudes.pdf"),
  width = 10,
  height = 7.5
)
