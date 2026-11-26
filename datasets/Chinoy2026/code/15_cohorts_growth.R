rm(list = ls())

here::i_am(file.path("code", "15_cohorts_growth.R"))
library(here)
source(here("code", "config.R"))

################################################################################
# Load WID and survey data

wid <- read_delim(here("data", "raw", "wid", "WID_data_US.csv"))

year_bin_size <- 5

df <- read_parquet(here("data", "analysis", "analysis.parquet")) |>
  mutate(
    year_bin = floor(yob / year_bin_size) * year_bin_size
  )

################################################################################
# Figure: bottom 50%

scale <- 900
offset <- .45

wid |>
  filter(
    variable == "aptincj992",
    percentile == "p0p50"
  ) |>
  mutate(
    change_0_10 = 100 * (lead(value, n = 10) - lead(value, n = 0)) / lead(value, n = 0),
    change_0_20 = 100 * (lead(value, n = 20) - lead(value, n = 0)) / lead(value, n = 0),
    change_0_30 = 100 * (lead(value, n = 30) - lead(value, n = 0)) / lead(value, n = 0),
    change_10_20 = 100 * (lead(value, n = 20) - lead(value, n = 10)) / lead(value, n = 10),
    decade = floor(year / year_bin_size) * year_bin_size
  ) |>
  filter(year >= 1940, year <= 2004) |>
  group_by(decade) |>
  summarize(change = mean(change_0_20)) |>
  left_join(
    df |>
      filter(yob >= 1940, yob <= 2004) |>
      mutate(
        relincome3 = case_when(
          u18_relincome == 3 ~ 0,
          u18_relincome > 3 ~ 1,
          u18_relincome <= 3 ~ -1
        ),
        decade = floor(yob / year_bin_size) * year_bin_size
      ) |>
      group_by(decade) |>
      summarize(zs = mean(zs4_unif, na.rm = T), n = n()),
    by = "decade"
  ) |>
  mutate(
    label = paste0(decade, "-", decade + 5)
  ) |>
  ggplot(aes(x = decade, y = zs)) +
  geom_point(aes(color = "Zero-sum index")) +
  geom_line(aes(color = "Zero-sum index", linetype = "Zero-sum index")) +
  geom_point(aes(y = offset + change / scale, color = "Pct. change in bottom 50% income")) +
  geom_line(aes(y = offset + change / scale, color = "Pct. change in bottom 50% income", linetype = "Pct. change in bottom 50% income")) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.grid.minor.y = element_blank(),
    legend.position = "top"
  ) +
  scale_y_continuous(sec.axis = sec_axis(~(. - offset)*scale, name="Pct. change in bottom 50% income")) +
  scale_x_continuous(breaks = seq(1940, 2000, 10)) +
  scale_color_manual(values = c("black", "#648FFF")) +
  labs(
    x = "Birth cohort",
    y = "Zero-sum index (0 to 1)",
    color = "",
    linetype = ""
  )
ggsave(file.path(fig_dir, "baseline", "zs_inc_change_0_20_p0p50.pdf"), width = 6, height = 3.5)

################################################################################
# Figure: bottom 90%

scale <- 500
offset <- .42

wid |>
  filter(
    variable == "aptincj992",
    percentile == "p0p90"
  ) |>
  mutate(
    change_0_10 = 100 * (lead(value, n = 10) - lead(value, n = 0)) / lead(value, n = 0),
    change_0_20 = 100 * (lead(value, n = 20) - lead(value, n = 0)) / lead(value, n = 0),
    change_0_30 = 100 * (lead(value, n = 30) - lead(value, n = 0)) / lead(value, n = 0),
    change_10_20 = 100 * (lead(value, n = 20) - lead(value, n = 10)) / lead(value, n = 10),
    decade = floor(year / year_bin_size) * year_bin_size
  ) |>
  filter(year >= 1940, year <= 2004) |>
  group_by(decade) |>
  summarize(change = mean(change_0_20)) |>
  left_join(
    df |>
      filter(yob >= 1940, yob <= 2004) |>
      mutate(
        relincome3 = case_when(
          u18_relincome == 3 ~ 0,
          u18_relincome > 3 ~ 1,
          u18_relincome <= 3 ~ -1
        ),
        decade = floor(yob / year_bin_size) * year_bin_size
      ) |>
      group_by(decade) |>
      summarize(zs = mean(zs4_unif, na.rm = T), n = n()),
    by = "decade"
  ) |>
  mutate(
    label = paste0(decade, "-", decade + 5)
  ) |>
  ggplot(aes(x = decade, y = zs)) +
  geom_point(aes(color = "Zero-sum index")) +
  geom_line(aes(color = "Zero-sum index", linetype = "Zero-sum index")) +
  geom_point(aes(y = offset + change / scale, color = "Pct. change in bottom 90% income")) +
  geom_line(aes(y = offset + change / scale, color = "Pct. change in bottom 90% income", linetype = "Pct. change in bottom 90% income")) +
  theme_minimal() +
  theme(
    panel.grid.minor.x = element_blank(),
    panel.grid.minor.y = element_blank(),
    legend.position = "top"
  ) +
  scale_y_continuous(sec.axis = sec_axis(~(. - offset)*scale, name="Pct. change in bottom 90% income")) +
  scale_x_continuous(breaks = seq(1940, 2000, 10)) +
  scale_color_manual(values = c("black", "#648FFF")) +
  labs(
    x = "Birth cohort",
    y = "Zero-sum index (0 to 1)",
    color = "",
    linetype = ""
  )
ggsave(file.path(fig_dir, "baseline", "zs_inc_change_0_20_p0p90.pdf"), width = 6, height = 3.5)

################################################################################
# Regression table

res <- feols(
  zs4_unif ~ i(year_bin, ref = "1940") + female |
    wave + born_us + education + hhincome + democrat + csw0(current_state, race),
  data = df |>
    filter(yob >= 1940, yob <= 2004),
  vcov = "hetero"
)

etable(
  res,
  keep = "%year_bin",
  extralines = list(
    "-Demographic controls" = rep("\\checkmark", 3),
    "-Wave fixed effects" = rep("\\checkmark", 3),
    "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 1),
    "-Race fixed effects" = rep(c("", "", "\\checkmark"), 1)
  ),
  file = file.path(
    tab_dir,
    "baseline",
    "cohorts.tex"
  ),
  # Common args
  tex = TRUE,
  signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
  se.row = FALSE,
  replace = TRUE
)