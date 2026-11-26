rm(list = ls())

here::i_am(file.path("code", "09_immigration.R"))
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
  # All together
  
  res <- feols(
    .[zs_focal] ~ first_gen + second_gen + third_gen +
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + democrat + hhincome + education + csw0(current_state, race),
    data = df,
    vcov = "hetero"
  )
  
  etable(
    res,
    keep = c("%gen"),
    extralines = list(
      "-Demographic controls" = rep("\\checkmark", 3),
      "-Wave fixed effects" = rep("\\checkmark", 3),
      "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 1),
      "-Race fixed effects" = rep(c("", "", "\\checkmark"), 1)
    ),
    file = file.path(tab_dir, sub_dir, "immigration.tex"),
    # Common args
    tex = TRUE,
    signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
    se.row = FALSE,
    replace = TRUE
  )
  
  if (zs_focal == "zs4_unif") {
    
    ##############################################################################
    # Separate regressions
    
    res <- feols(
      .[zs_focal] ~ sw(first_gen, second_gen, third_gen) +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + democrat + hhincome + education + csw0(current_state, race),
      data = df,
      vcov = "hetero"
    )
    
    etable(
      res[rhs = TRUE, fixef = FALSE],
      keep = c("%gen"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 9),
        "-Wave fixed effects" = rep("\\checkmark", 9),
        "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 3),
        "-Race fixed effects" = rep(c("", "", "\\checkmark"), 3)
      ),
      file = file.path(tab_dir, sub_dir, "immigration_separate.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
  
    ##############################################################################
    # Figure: immigrant generation vs. ZS
    df |>
      mutate(
        immig_gen = factor(case_when(
          first_gen == TRUE ~ "Immigrant",
          second_gen == TRUE ~ "Child of<br>immigrant",
          third_gen == TRUE ~ "Grandchild of<br>immigrant",
          TRUE ~ "Others"
        ),
        levels = c("Immigrant", "Child of<br>immigrant", "Grandchild of<br>immigrant", "Others") # Explicit order
        )
      ) |>
      group_by(immig_gen) |>
      summarize(
        y = mean(get(zs_focal), na.rm = TRUE),
        se = sqrt(var(get(zs_focal), na.rm = TRUE) / n()),
        ymin = y - 1.96 * se,
        ymax = y + 1.96 * se
      ) |>
      ggplot(aes(x = immig_gen, y = y, ymin = ymin, ymax = ymax)) +
      geom_errorbar(width = .1, color = "#333333") +
      geom_point(color = "#333333") +
      theme_minimal() +
      labs(
        x = "Immigrant generation",
        y = "Zero-sum index (0 to 1)"
      ) +
      theme(
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank(),
        axis.text.x = element_markdown(size=11),
        axis.title.x = element_markdown(size=12, margin=margin(t=10)),
        axis.title.y = element_markdown(size=11, margin=margin(r=10)))
    
    ggsave(file.path(fig_dir, sub_dir, "immigration.pdf"), width = 5, height = 2.5)
  }
}