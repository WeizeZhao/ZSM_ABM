rm(list = ls())

here::i_am(file.path("code", "17_real_stakes.R"))
library(here)
source(here("code", "config.R"))

df <- read_parquet(here("data", "analysis", "analysis.parquet")) |>
  # We only asked the real-stakes questions in wave 7
  filter(wave == 7) |>
  mutate(
    petitionyes = petition == 1,
    zs_incentivized_some = zs_incentivized == 2,
    donation_total = donation_1 + donation_2 + donation_3,
    donation_any = donation_total > 0
  )

# Incentivized ZS question
res1 <- feols(
  c(zs4_unif, redist_index_unif, race_index_unif) ~ zs_incentivized_some +
    female * age + female * age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + hhincome + education + current_state + sw0(democrat),
  data = df,
  vcov = "hetero"
)

etable(
  res1[[1]],
  res1[[4]],
  res1[[2]],
  res1[[5]],
  res1[[3]],
  res1[[6]],
  keep = c("ZS"),
  extralines = list(
    "-Demographic controls" = rep("\\checkmark", 6),
    "-State fixed effects" = rep("\\checkmark", 6),
    "-Race fixed effects" = rep("\\checkmark", 6),
    "-Party fixed effects" = rep(c("", "\\checkmark"), 3)
  ),
  depvar = TRUE,
  file = file.path(tab_dir, "baseline", "incentivized_zs.tex"),
  tex = TRUE,
  signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
  se.row = FALSE,
  replace = TRUE
)

# Petition question
res2 <- feols(
  c(zs4_unif, redist_index_unif, race_index_unif) ~ petitionyes + 
    female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + hhincome + education + current_state + sw0(democrat),
  data = df,
  vcov = "hetero"
)

etable(
  res2[[1]],
  res2[[4]],
  res2[[2]],
  res2[[5]],
  res2[[3]],
  res2[[6]],
  keep = c("petition"),
  extralines = list(
    "-Demographic controls" = rep("\\checkmark", 6),
    "-Wave fixed effects" = rep("\\checkmark", 6),
    "-State fixed effects" = rep("\\checkmark", 6),
    "-Party fixed effects" = rep(c("", "\\checkmark"), 3)
  ),
  depvar = TRUE,
  file = file.path(tab_dir, "baseline", "petition.tex"),
  tex = TRUE,
  signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
  se.row = FALSE,
  replace = TRUE
)

# Donation question (extensive margin)
res3 <- feols(
  c(zs4_unif, redist_index_unif, race_index_unif) ~ donation_any +
    female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
    wave + race + born_us + hhincome + education + current_state + sw0(democrat),
  data = df,
  vcov = "hetero"
)

etable(
  res3[[1]],
  res3[[4]],
  res3[[2]],
  res3[[5]],
  res3[[3]],
  res3[[6]],
  keep = c("Donated"),
  extralines = list(
    "-Demographic controls" = rep("\\checkmark", 6),
    "-State fixed effects" = rep("\\checkmark", 6),
    "-Race fixed effects" = rep("\\checkmark", 6),
    "-Party fixed effects" = rep(c("", "\\checkmark"), 3)
  ),
  depvar = TRUE,
  file = file.path(tab_dir, "baseline", "donation_any.tex"),
  tex = TRUE,
  signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
  se.row = FALSE,
  replace = TRUE
)
