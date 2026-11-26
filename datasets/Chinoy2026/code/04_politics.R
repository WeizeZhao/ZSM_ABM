rm(list = ls())

here::i_am(file.path("code", "04_politics.R"))
library(here)
source(here("code", "config.R"))

################################################################################
# Load survey data

df <- read_parquet(here("data", "analysis", "analysis.parquet")) |>
  mutate(
    across(
      c(
        zs_minus_income,
        zs_minus_ethnic,
        zs_2statement_minus_citizen,
        zs_2statement_minus_income,
        zs_2statement_minus_ethnic,
        zs_hq1_minus_citizen,
        zs_hq1_minus_income,
        zs_hq1_minus_ethnic,
        zs_hq2_minus_citizen,
        zs_hq2_minus_income,
        zs_hq2_minus_ethnic
      ), 
      list(
        unif = \(x) (x - min(x, na.rm = T)) / (max(x, na.rm = T) - min(x, na.rm = T)),
        quartile = \(x) ntile(x, 4),
        z = \(x) scale(x)[,1]
      )
    )
  )

################################################################################
# Politics bar charts

df |>
  mutate(party = case_when(
    democrat == 4 | democrat == 5 ~ "Democrat",
    democrat == 1 | democrat == 2 ~ "Republican",
    TRUE ~ "Other"
  )) |>
  count(party, zs4_quartile) |>
  filter(!is.na(zs4_quartile)) |>
  group_by(zs4_quartile) |>
  mutate(p = n/sum(n), se = sqrt( (p * (1-p)) / sum(n))) |>
  filter(party != "Other") |>
  ggplot(aes(fill = party, y = p, ymin = p - 1.96 * se, ymax = p + 1.96 * se, x = zs4_quartile)) +
  geom_col(width = .7, position = "dodge", alpha = .8) +
  geom_errorbar(width = .1, position = position_dodge(.7), color = "#333333") +
  theme_minimal() +
  theme(
    legend.position = "top",
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    plot.title = element_markdown(hjust = 0.5, size = 12),
  ) +
  labs(
    x = "Zero-sum index quartile",
    y = "Proportion of respondents",
    title = "In politics, what do you consider yourself?",
    fill = ""
  ) +
  scale_fill_manual(values = c("#3e80bf", "#bd4a47"))

ggsave(file.path(fig_dir, "baseline", "zs_democrat.pdf"), width = 5, height = 3)

################################################################################
# Party density

for (zs_focal in c("zs4_unif", "zs4_hq1_unif", "zs4_hq2_unif", "zs_2statement_con_unif")) {
  
  sub_dir <- get_sub_dir(zs_focal)
  
  party_avg <- df |>
    mutate(party = case_when(
      democrat == 4 | democrat == 5 ~ "Democrat",
      democrat == 1 | democrat == 2 ~ "Republican",
      TRUE ~ "Other"
    )) |>
    filter(party != "Other") |>
    group_by(party) |>
    summarize(mean = mean(get(zs_focal), na.rm = T))
  
  df |>
    mutate(party = case_when(
      democrat == 4 | democrat == 5 ~ "Democrat",
      democrat == 1 | democrat == 2 ~ "Republican",
      TRUE ~ "Other"
    )) |>
    filter(party != "Other") |>
    ggplot(aes(x = get(zs_focal), color = party, fill = party)) +
    geom_density(bw = "nrd", alpha = .2, adjust = .9) +
    geom_vline(data = party_avg, aes(xintercept = mean, color = party),
               linetype = "dashed", show.legend=F) +
    theme_minimal() +
    theme(
      panel.grid.minor = element_blank(),
      legend.position = "top"
    ) +
    labs(
      x = "Zero-sum index",
      y = "Density",
      color = "",
      fill = ""
    ) +
    scale_fill_manual(values = c("#3e80bf", "#bd4a47")) +
    scale_color_manual(values = c("#3e80bf", "#bd4a47"))
  
  ggsave(file.path(fig_dir, sub_dir, "zs_density_party.pdf"), width = 6, height = 3.5)
}

################################################################################
# Party by domain

party_avg <- df |>
  mutate(party = case_when(
    democrat == 4 | democrat == 5 ~ "Democrat",
    democrat == 1 | democrat == 2 ~ "Republican",
    TRUE ~ "Other"
  )) |>
  filter(party != "Other") |>
  group_by(party) |>
  summarize(across(c(income_0s, ethnic_0s, citizen_0s, trade_0s), mean, na.rm = T)) |>
  pivot_longer(cols = -party) |>
  mutate(
    name = factor(
      name,
      levels = c("ethnic_0s", "citizen_0s", "trade_0s", "income_0s"),
      labels = c("Ethnic", "Citizenship", "Trade", "Income")
    )
  )

df |>
  filter(
    democrat <= 2 | democrat >= 4,
  ) |>
  mutate(
    party = ifelse(democrat >= 4, "Democrat", "Republican")
  ) |>
  select(party, income_0s, ethnic_0s, citizen_0s, trade_0s) |>
  pivot_longer(
    cols = ends_with("0s"),
  ) |>
  count(party, name, value) |>
  group_by(party, name) |>
  mutate(
    p = n / sum(n),
    name = factor(
      name,
      levels = c("ethnic_0s", "citizen_0s", "trade_0s", "income_0s"),
      labels = c("Ethnic", "Citizenship", "Trade", "Income")
    )
  ) |>
  ggplot(aes(x = value, y = p, fill = party)) +
  geom_bar(position="dodge", stat="identity", width = .8, alpha = .8) +
  geom_vline(data = party_avg, aes(xintercept = value, color = party),
             show.legend=F) +
  theme_minimal() +
  facet_wrap(~ name, nrow = 1, scales = "free_x") +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.x = element_blank(),
    legend.position = "top",
    strip.text.x = element_text(face = "bold"),
    panel.spacing = unit(1.5, "lines")
  ) +
  labs(
    x = "Agree with zero-sum statement",
    y = "Proportion of respondents",
    color = "",
    fill = ""
  ) +
  scale_fill_manual(values = c("#3e80bf", "#bd4a47")) +
  scale_color_manual(values = c("#3e80bf", "#bd4a47"))
ggsave(file.path(fig_dir, "baseline", "zs_domain_party.pdf"), width = 8, height = 3)

################################################################################
# Puzzles: Democrats voting for Trump, immigration for Democrats,
# redistribution for Republicans

for (zs_focal in c("zs4", "zs4_hq1", "zs4_hq2")) {
  
  if (zs_focal == "zs4") {
    sub_dir <- "baseline"
    zs_sec <- "zs"
  } else if (zs_focal == "zs4_hq1") {
    sub_dir <- "hq1"
    zs_sec <- "zs_hq1"
  } else if (zs_focal == "zs4_hq2") {
    sub_dir <- "hq2"
    zs_sec <- "zs_hq2"
  }
  
  zs_focal_quartile <- paste0(zs_focal, "_quartile")
  
  # Democrats voting for Trump
  df |>
    mutate(
      trump2016 = clinton == 0,
      trump2020 = biden == 0
    ) |>
    filter(democrat != 99, democrat > 3, !is.na(trump2016), !is.na(get(zs_focal_quartile))) |>
    group_by(democrat, zs_var = get(zs_focal_quartile)) |>
    summarize(p = mean(trump2016, na.rm = T), se = sqrt( (p * (1-p)) / n())) |>
    mutate(
      democrat = recode_factor(
        as.integer(democrat),
        `1` = "Strong Republican",
        `2` = "Moderate Republican",
        `3` = "Independent",
        `4` = "Moderate Democrat",
        `5` = "Strong Democrat"
      )
    ) |>
    ggplot(aes(fill = democrat, y = p, ymin = p - 1.96 * se, ymax = p + 1.96 * se, x = zs_var)) +
    geom_col(width = .75) +
    geom_errorbar(width = .1, color = "#333333") +
    theme_minimal() +
    facet_wrap(~ democrat, nrow = 1) +
    theme(
      legend.position = "none",
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      plot.title = element_markdown(hjust = 0.5, size = 12),
      panel.spacing = unit(2, "lines")
    ) +
    labs(
      x = "Zero-sum index quartile",
      y = "Proportion of respondents",
      title = "Voted for Trump in 2016"
    ) +
    scale_fill_manual(values = c("#6399cd","#326698"))
  ggsave(file.path(fig_dir, sub_dir, "dem_trump.pdf"), width = 6, height = 3.5)
  
  # Immigration index for Democrats
  zs_temp <- zs_focal
  zs_temp_quartile <- zs_focal_quartile
  
  plot1 <- df |>
    mutate(
      immig_index_unif = (immig_index - min(immig_index, na.rm = T)) /
        (max(immig_index, na.rm = T) - min(immig_index, na.rm = T))
    ) |>
    filter(democrat != 99, democrat > 3, !is.na(get(zs_temp_quartile)), !is.na(immig_index_unif)) |>
    group_by(democrat, zs_var = get(zs_temp_quartile)) |>
    summarize(
      est = mean(immig_index_unif, na.rm = T),
      se = sqrt(var(immig_index_unif, na.rm = T)/n())
    ) |>
    mutate(
      democrat = recode_factor(
        as.integer(democrat),
        `1` = "Strong Republican",
        `2` = "Moderate Republican",
        `3` = "Independent",
        `4` = "Moderate Democrat",
        `5` = "Strong Democrat"
      )
    ) |>
    ggplot(aes(fill = democrat, y = est, ymin = est - 1.96 * se, ymax = est + 1.96 * se, x = zs_var)) +
    geom_col(width = .75) +
    geom_errorbar(width = .1, color = "#333333") +
    theme_minimal() +
    facet_wrap(~ democrat, nrow = 1) +
    theme(
      legend.position = "none",
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      plot.title = element_markdown(hjust = 0.5, size = 12),
      panel.spacing = unit(2, "lines")
    ) +
    labs(
      x = "Zero-sum index quartile",
      y = "Mean (0 to 1)",
      title = "Anti-immigration index"
    ) +
    scale_fill_manual(values = c("#6399cd","#326698"))+
    scale_y_continuous(
      limits = c(0, 0.55),  # Slightly expand the y-axis range
      expand = expansion(mult = c(0, 0.01))  # Add some padding above the max
    )
  
  zs_temp <- paste0(zs_sec, "_minus_citizen") 
  zs_temp_quartile <-paste0(zs_temp, "_quartile")
  
  plot2 <- df |>
    mutate(
      immig_index_unif = (immig_index - min(immig_index, na.rm = T)) /
        (max(immig_index, na.rm = T) - min(immig_index, na.rm = T))
    ) |>
    filter(democrat != 99, democrat > 3, !is.na(get(zs_temp_quartile)), !is.na(immig_index_unif)) |>
    group_by(democrat, zs_var = get(zs_temp_quartile)) |>
    summarize(
      est = mean(immig_index_unif, na.rm = T),
      se = sqrt(var(immig_index_unif, na.rm = T)/n())
    ) |>
    mutate(
      democrat = recode_factor(
        as.integer(democrat),
        `1` = "Strong Republican",
        `2` = "Moderate Republican",
        `3` = "Independent",
        `4` = "Moderate Democrat",
        `5` = "Strong Democrat"
      )
    ) |>
    ggplot(aes(fill = democrat, y = est, ymin = est - 1.96 * se, ymax = est + 1.96 * se, x = zs_var)) +
    geom_col(width = .75) +
    geom_errorbar(width = .1, color = "#333333") +
    theme_minimal() +
    facet_wrap(~ democrat, nrow = 1) +
    theme(
      legend.position = "none",
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      plot.title = element_markdown(hjust = 0.5, size = 12),
      panel.spacing = unit(2, "lines")
    ) +
    labs(
      x = "Adjusted zero-sum index quartile",
      y = "Mean (0 to 1)",
      title = "Anti-immigration index"
    ) +
    scale_fill_manual(values = c("#6399cd","#326698"))+scale_y_continuous(
      limits = c(0, 0.55),  # Slightly expand the y-axis range
      expand = expansion(mult = c(0, 0.01))  # Add some padding above the max
    )
  
  plot1 + plot2 + plot_layout(ncol = 2)
  ggsave(file.path(fig_dir, sub_dir, "dem_immig.pdf"), width = 9, height = 3)
  
  res_dem <- feols(
    c(trump2016) ~ .[paste0(zs_focal, "_unif")] + female*age + female*age^2 +
      i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + education + hhincome + democrat + csw(race, current_state),
    data = df |>
      filter(democrat > 3, democrat != 99) |>
      mutate(
        trump2016 = clinton == 0,
        trump2020 = biden == 0
      ),
    vcov = "hetero"
  )
  
  res_immig_dem <- feols(
    immig_index_unif ~ .[paste0(zs_focal, "_unif")] + female * age + female * age^2 +
      i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000")|
      wave + born_us + education + hhincome + democrat + csw(race, current_state),
    data = df |>
      filter(democrat > 3, democrat != 99) |>
      mutate(
        trump2016 = clinton == 0,
        trump2020 = biden == 0
      ),
    vcov = "hetero"
  )
  
  res_immig_dem_without <- feols(
    immig_index_unif ~ .[paste0(zs_sec, "_minus_citizen_unif")] + female * age + female * age^2 +
      i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000")|
      wave + born_us + education + hhincome + democrat + csw(race, current_state),
    data = df |>
      filter(democrat > 3, democrat != 99) |>
      mutate(
        trump2016 = clinton == 0,
        trump2020 = biden == 0
      ),
    vcov = "hetero"
  )
  
  # Redistribution index for Republicans
  
  zs_temp <- zs_focal
  zs_temp_quartile <- zs_focal_quartile
  
  plot1 <- df |>
    mutate(
      redist_index_unif = (redist_index - min(redist_index, na.rm = T)) /
        (max(redist_index, na.rm = T) - min(redist_index, na.rm = T))
    ) |>
    filter(democrat != 99, democrat < 3, !is.na(get(zs_temp_quartile)), !is.na(redist_index_unif)) |>
    group_by(democrat, zs_var = get(zs_temp_quartile)) |>
    summarize(
      est = mean(redist_index_unif, na.rm = T),
      se = sqrt(var(redist_index_unif, na.rm = T)/n())
    ) |>
    mutate(
      democrat = recode_factor(
        as.integer(democrat),
        `1` = "Strong Republican",
        `2` = "Moderate Republican",
        `3` = "Independent",
        `4` = "Moderate Democrat",
        `5` = "Strong Democrat"
      )
    ) |>
    ggplot(aes(fill = democrat, y = est, ymin = est - 1.96 * se, ymax = est + 1.96 * se, x = zs_var)) +
    geom_col(width = .75) +
    geom_errorbar(width = .1, color = "#333333") +
    theme_minimal() +
    facet_wrap(~ fct_rev(democrat), nrow = 1) +
    theme(
      legend.position = "none",
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      plot.title = element_markdown(hjust = 0.5, size = 12),
      panel.spacing = unit(2, "lines")
    ) +
    labs(
      x = "Zero-sum index quartile",
      y = "Mean (0 to 1)",
      title = "Pro-redistribution index"
    ) +
    scale_y_continuous(
      limits = c(0, 0.75),  # Slightly expand the y-axis range
      expand = expansion(mult = c(0, 0.01))  # Add some padding above the max
    ) +
    scale_fill_manual(values = c("#bd4a47", "#c96366"))
  
  zs_temp<- paste0(zs_sec, "_minus_income") 
  zs_temp_quartile <-paste0(zs_temp, "_quartile")
  
  plot2 <- df |>
    mutate(
      redist_index_unif = (redist_index - min(redist_index, na.rm = T)) /
        (max(redist_index, na.rm = T) - min(redist_index, na.rm = T))
    ) |>
    filter(democrat != 99, democrat < 3, !is.na(get(zs_temp_quartile)), !is.na(redist_index_unif)) |>
    group_by(democrat, zs_var = get(zs_temp_quartile)) |>
    summarize(
      est = mean(redist_index_unif, na.rm = T),
      se = sqrt(var(redist_index_unif, na.rm = T)/n())
    ) |>
    mutate(
      democrat = recode_factor(
        as.integer(democrat),
        `1` = "Strong Republican",
        `2` = "Moderate Republican",
        `3` = "Independent",
        `4` = "Moderate Democrat",
        `5` = "Strong Democrat"
      )
    ) |>
    ggplot(aes(fill = democrat, y = est, ymin = est - 1.96 * se, ymax = est + 1.96 * se, x = zs_var)) +
    geom_col(width = .75) +
    geom_errorbar(width = .1, color = "#333333") +
    theme_minimal() +
    facet_wrap(~ fct_rev(democrat), nrow = 1) +
    theme(
      legend.position = "none",
      panel.grid.minor = element_blank(),
      panel.grid.major.x = element_blank(),
      plot.title = element_markdown(hjust = 0.5, size = 12),
      panel.spacing = unit(2, "lines")
    ) +
    labs(
      x = "Adjusted zero-sum index (income omitted) quartile",
      y = "Mean (0 to 1)",
      title = "Pro-redistribution index"
    ) +
    scale_y_continuous(
      limits = c(0, 0.75),  
      expand = expansion(mult = c(0, 0.01))  
    ) +
    scale_fill_manual(values = c("#bd4a47", "#c96366"))
  
  plot1 + plot2 + plot_layout(ncol = 2)
  ggsave(file.path(fig_dir, sub_dir, "rep_redist.pdf"), width = 9, height = 3)
  
  if (zs_focal == "zs4") {
    res_rep <- feols(
      redist_index_unif ~ zs4_unif + female*age + female*age^2 +
        i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + education + hhincome + democrat + csw(race, current_state),
      data = df |> filter(democrat < 3, democrat != 99),
      vcov = "hetero"
    )
    
    res_rep_without <- feols(
      redist_index_unif ~ zs_minus_income_unif + female*age + female*age^2 +
        i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + education + hhincome + democrat + csw(race, current_state),
      data = df |> filter(democrat < 3, democrat != 99),
      vcov = "hetero"
    )
    
    etable(
      res_dem,
      res_immig_dem,
      res_immig_dem_without[2],
      res_rep,
      res_rep_without[2],
      keep = c('zero-sum', "Zero-sum"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 8),
        "-Wave fixed effects" = rep("\\checkmark", 8),
        "-State fixed effects" =rep("\\checkmark", 8),
        "-Race fixed effects" = c("", "\\checkmark","","\\checkmark","\\checkmark","","\\checkmark","\\checkmark")
      ),
      headers = list(":_:Sample" = list("Democrats" = 2, "Democrats" = 3, "Republicans" = 3)),
      
      file = file.path(
        tab_dir,
        sub_dir,
        "puzzles.tex"
      ),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
  }
}
