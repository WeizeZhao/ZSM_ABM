rm(list = ls())

here::i_am(file.path("code", "07_mobility.R"))
library(here)
source(here("code", "config.R"))

################################################################################
# Load survey data and define mobility variables

df <- read_parquet(here("data", "analysis", "analysis.parquet")) |>
  mutate(
    across(ends_with("relincome"), \(x) na_if(x, 99)),
    self_mobility = now_relincome - u18_relincome,
    dad_mobility = u18_relincome - dad_relincome,
    mum_mobility = u18_relincome - mum_relincome,
    pgdad_mobility = dad_relincome - pgdad_relincome,
    mgmum_mobility = mum_relincome - mgmum_relincome,
    
    self_dad_mobility = now_relincome - dad_relincome,
    self_pgdad_mobility = now_relincome - pgdad_relincome,
    self_mgmum_mobility = now_relincome - mgmum_relincome
  )

################################################################################
# Loop over ZS measures

for (zs_focal in c("zs4_unif", "zs4_hq1_unif", "zs4_hq2_unif")) {

  sub_dir <- get_sub_dir(zs_focal)
  
  # All together (controlling for current relative income)
  res <- feols(
    .[zs_focal] ~ sw(self_mobility + dad_mobility + pgdad_mobility, self_pgdad_mobility) +
      female*age + female*age^2 | wave + born_us + democrat + education + csw0(current_state, race),
    data = df,
    vcov = "hetero"
  )
  
  res_relincome <- feols(
    .[zs_focal] ~ sw(self_mobility + dad_mobility + pgdad_mobility, self_pgdad_mobility) +
      female*age + female*age^2 + now_relincome | wave + born_us + democrat + education + current_state +  race ,
    data = df,
    vcov = "hetero"
  )
  
  etable(
    res[1][rhs = TRUE, fixef = FALSE],
    res[3][rhs = TRUE, fixef = FALSE],
    res[5][rhs = TRUE, fixef = FALSE],
    res_relincome[1][rhs = TRUE],
    
    res[2][rhs = TRUE, fixef = FALSE],
    res[4][rhs = TRUE, fixef = FALSE],
    res[6][rhs = TRUE, fixef = FALSE],
    res_relincome[2][rhs = TRUE],
    
    keep = c("mobility"),
    extralines = list(
      "-Demographic controls" = rep("\\checkmark", 8),
      "-Wave fixed effects" = rep("\\checkmark", 8),
      "-State fixed effects" = rep(c("",rep("\\checkmark", 3)), 2),
      "-Race fixed effects" = rep(c("","",rep("\\checkmark",2)), 2),
      "-Relative income control" = rep(c("","","","\\checkmark"), 2)
    ),
    file = file.path(tab_dir, sub_dir, "mobility_with_relincome.tex"),
    tex = TRUE,
    signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
    se.row = FALSE,
    replace = TRUE
  )
  
  if (zs_focal == "zs4_unif") {
  
    ################################################################################
    # Figure: mobility vs. ZS
    
    df |> 
      select(zs = all_of(zs_focal), self_mobility, self_dad_mobility, self_pgdad_mobility) |>
      pivot_longer(contains("mobility")) |>
      group_by(name, value) |>
      summarize(
        y = mean(zs, na.rm = T),
        se = sqrt(var(zs, na.rm = T) / n()),
        ymin = y - 1.96 * se,
        ymax = y + 1.96 * se
      ) |>
      ungroup() |>
      filter(abs(value) < 4) |>
      mutate(
        name = recode_factor(
          name,
          "self_mobility" = "Parents to respondent mobility",
          "self_dad_mobility" = "Grandparents to respondent mobility",
          "self_pgdad_mobility" = "Great-grandpar. to respondent mobility"
        )
      ) |>
      ggplot(aes(x = value, y = y, ymin = ymin, ymax = ymax)) +
      geom_errorbar(width = .1, color = "#333333") +
      geom_point(color = "#333333") +
      geom_smooth(method = "lm", se = FALSE, linewidth = .75) +
      theme_minimal() +
      labs(
        x = "Mobility",
        y = "Zero-sum index (0 to 1)"
      ) +
      theme(
        panel.grid.minor.x = element_blank(),
        panel.grid.minor.y = element_blank(),
        panel.spacing = unit(1.5, "lines"),
      ) +
      facet_wrap(~ name)
    
    ggsave(file.path(fig_dir, sub_dir, "mobility.pdf"), width = 8, height = 2.5)
    
    ##############################################################################
    # Separate regressions
    
    res <- feols(
      .[zs_focal] ~ sw(self_mobility, dad_mobility, pgdad_mobility) +
        female*age + female*age^2 | wave + born_us + democrat + education + csw(current_state, race) ,
      data = df,
      vcov = "hetero"
    )
    
    res_relincome <- feols(
      .[zs_focal] ~ sw(self_mobility, dad_mobility, pgdad_mobility) +
        female*age + female*age^2 + now_relincome | wave + born_us + democrat + education + current_state + race ,
      data = df,
      vcov = "hetero"
    )
    
    etable(
      res[rhs="self_mobility"][1],
      res[rhs="self_mobility"][2],
      res_relincome[rhs="self_mobility"][1],
      
      res[rhs="dad_mobility"][1],
      res[rhs="dad_mobility"][2],
      res_relincome[rhs="dad_mobility"][1],
      
      res[rhs="pgdad_mobility"][1],
      res[rhs="pgdad_mobility"][2],
      res_relincome[rhs="pgdad_mobility"][1],
      
      keep = c("mobility"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 9),
        "-Wave fixed effects" = rep("\\checkmark", 9),
        "-State fixed effects" = rep("\\checkmark", 9),
        "-Race fixed effects" = rep(c("",rep("\\checkmark",2)), 3),
        "-Relative income control" = rep(c("","","\\checkmark"), 3)
      ),
      file = file.path(tab_dir, sub_dir, "mobility_separate.tex"),
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
  
    ##############################################################################
    # Immigration and enslavement controls
    
    res1 <- feols(
      .[zs_focal] ~ self_pgdad_mobility + sw0(slave_dum) +
        female*age + female*age^2 + now_relincome | wave + born_us + democrat + education + current_state + race,
      data = df,
      vcov = "hetero"
    )
    
    res2 <- feols(
      .[zs_focal] ~ self_pgdad_mobility + slave_dum + first_gen + second_gen + third_gen +
        female*age + female*age^2 + now_relincome | wave + born_us + democrat + education + current_state + race,
      data = df,
      vcov = "hetero"
    )
    
    etable(
      res1, res2,
      keep = c("mobility", "%gen", "Enslaved"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 3),
        "-Wave fixed effects" = rep("\\checkmark", 3),
        "-State fixed effects" = rep("\\checkmark", 3),
        "-Race fixed effects" = rep("\\checkmark", 3),
        "-Relative income control" = rep("\\checkmark", 3)
        
      ),
      file = file.path(tab_dir, sub_dir, "mobility_immig_enslaved.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
    
    ##############################################################################
    # All together (controlling for current absolute income)
    
    res <- feols(
      .[zs_focal] ~ sw(self_mobility + dad_mobility + pgdad_mobility, self_pgdad_mobility) +
        female*age + female*age^2 | wave + born_us + democrat + education + csw0(current_state, race),
      data = df,
      vcov = "hetero"
    )
    
    res_income <- feols(
      .[zs_focal] ~ sw(self_mobility + dad_mobility + pgdad_mobility, self_pgdad_mobility) +
        female*age + female*age^2 + hhincome | wave + born_us + democrat + education + current_state +  race ,
      data = df,
      vcov = "hetero"
    )
    
    etable(
      res[1][rhs = TRUE, fixef = FALSE], 
      res[3][rhs = TRUE, fixef = FALSE], 
      res[5][rhs = TRUE, fixef = FALSE],    
      res_income[1][rhs = TRUE],                          # Column 4 (res_relincome 1st regression)
      # Column 6# Column 3 # Column 1
      res[2][rhs = TRUE, fixef = FALSE],                     # Column 2
      res[4][rhs = TRUE, fixef = FALSE],                     # Column 5
      res[6][rhs = TRUE, fixef = FALSE],                     # Column 7
      res_income[2][rhs = TRUE],                          # Column 8 (res_relincome 2nd regression)
      keep = c("mobility"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 8),
        "-Wave fixed effects" = rep("\\checkmark", 8),
        "-State fixed effects" = rep(c("",rep("\\checkmark", 3)), 2),
        "-Race fixed effects" = rep(c("","",rep("\\checkmark",2)), 2),
        "-Current income control" = rep(c("","","","\\checkmark"), 2)
      ),
      file = file.path(tab_dir, sub_dir, "mobility_with_income.tex"),
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
    
    ##############################################################################x
    # Separately for upward and downward mobility
    
    res <- feols(
      .[zs_focal] ~ self_pgdad_mobility +
        female*age + female*age^2  | wave + born_us + democrat + education + csw0(current_state, race),
      data = df |>
        mutate(
          up = self_pgdad_mobility > 0,
          down = self_pgdad_mobility < 0
        ) |>
        filter(up == TRUE | down == TRUE),
      split = ~ up,
      vcov = "hetero"
    )
    
    res_relincome <- feols(
      .[zs_focal] ~ self_pgdad_mobility +
        female*age + female*age^2 + now_relincome | wave + born_us + democrat + education + current_state + race,
      data = df |>
        mutate(
          up = self_pgdad_mobility > 0,
          down = self_pgdad_mobility < 0
        ) |>
        filter(up == TRUE | down == TRUE),
      split = ~ up,
      vcov = "hetero"
    )
    
    etable(
      res[1],
      res[2],
      res[3],
      res_relincome[1],
      res[4],
      res[5],
      res[6],
      res_relincome[2],
      keep = c("mobility"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 8),
        "-Wave fixed effects" = rep("\\checkmark", 8),
        "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark","\\checkmark"), 2),
        "-Race fixed effects" = rep(c("", "", "\\checkmark","\\checkmark"), 2),
        "-Relative income control" = rep(c("", "", "","\\checkmark"), 2)
        
      ),
      headers = list(
        ":_:" = list("Downward" = 4, "Upward" = 4)
      ),
      file = file.path(tab_dir, sub_dir, "mobility_up_down.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
    
    ##############################################################################
    # Separately for men and women
    
    res <- feols(
      .[zs_focal] ~ sw(self_mobility + dad_mobility + pgdad_mobility, self_pgdad_mobility) +
        age + age^2 +now_relincome| wave + born_us + democrat + education + current_state + race,
      data = df,
      vcov = "hetero",
      fsplit = ~ female
    )
    
    etable(
      res,
      keep = c("mobility"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 6),
        "-Wave fixed effects" = rep("\\checkmark", 6),
        "-State fixed effects" = rep("\\checkmark", 6),
        "-Race fixed effects" = rep("\\checkmark", 6),
        "-Relative income control" = rep("\\checkmark", 6)
        
      ),
      file = file.path(tab_dir, sub_dir, "mobility_gender.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE,
      headers = list(":_:" = list("All" = 2, "Male" = 2, "Female" = 2))
    )
    
    ##############################################################################
    # Mom and maternal grandmother mobility, separately for men and women
    
    res <- feols(
      .[zs_focal] ~ sw(self_mobility + mum_mobility + mgmum_mobility, self_mgmum_mobility) +
        age + age^2 +now_relincome | wave + born_us + democrat + education + current_state + race,
      data = df,
      vcov = "hetero",
      fsplit = ~ female
    )
    
    etable(
      res,
      keep = c("mobility"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 6),
        "-Wave fixed effects" = rep("\\checkmark", 6),
        "-State fixed effects" = rep("\\checkmark", 6),
        "-Race fixed effects" = rep("\\checkmark", 6),
        "-Relative income control" = rep("\\checkmark", 6)
        
      ),
      file = file.path(tab_dir, sub_dir, "mobility_maternal_gender.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE,
      headers = list(":_:" = list("All" = 2, "Male" = 2, "Female" = 2))
    )
    
    ##############################################################################
    # Restrict age
    
    res <- feols(
      .[zs_focal] ~ sw(self_mobility + dad_mobility + pgdad_mobility, self_pgdad_mobility) +
        female*age + female*age^2 | wave + born_us + democrat + education + csw0(current_state, race),
      data = df |> filter(age > 40),
      vcov = "hetero"
    )
    
    res_relincome <- feols(
      .[zs_focal] ~ sw(self_mobility + dad_mobility + pgdad_mobility, self_pgdad_mobility) +
        female*age + female*age^2 + now_relincome| wave + born_us + democrat + education + current_state + race,
      data = df |> filter(age > 40),
      vcov = "hetero"
    )
    
    etable(
      res[1][rhs = TRUE, fixef = FALSE], 
      res[3][rhs = TRUE, fixef = FALSE], 
      res[5][rhs = TRUE, fixef = FALSE],    
      res_relincome[1][rhs = TRUE],          
      
      res[2][rhs = TRUE, fixef = FALSE],                     
      res[4][rhs = TRUE, fixef = FALSE],                    
      res[6][rhs = TRUE, fixef = FALSE],                     
      res_relincome[2][rhs = TRUE],
      
      keep = c("mobility"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 8),
        "-Wave fixed effects" = rep("\\checkmark", 8),
        "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark","\\checkmark"), 2),
        "-Race fixed effects" = rep(c("", "", "\\checkmark","\\checkmark"), 2),
        "-Relative income control" = rep(c("", "", "","\\checkmark"), 2)
      ),
      file = file.path(tab_dir, sub_dir, "mobility_age40.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
    
    ##############################################################################
    # Drop if measure refers to relative income outside of the US
    
    res <- feols(
      .[zs_focal] ~ sw(self_mobility + dad_mobility + pgdad_mobility, self_pgdad_mobility) +
        female*age + female*age^2 | wave + born_us + democrat + education + csw0(current_state, race),
      data = df |>
        mutate(
          self_mobility = ifelse(first_gen & !is.na(self_mobility), NA, self_mobility),
          dad_mobility = ifelse((first_gen | (dad_us == 0)) & !is.na(dad_mobility), NA, dad_mobility),
          pgdad_mobility = ifelse(((dad_us == 0) | (pgdad_us == 0)) & !is.na(pgdad_mobility), NA, pgdad_mobility),
          self_pgdad_mobility = ifelse((first_gen | (pgdad_us == 0)) & !is.na(self_pgdad_mobility), NA, self_pgdad_mobility)
        ),
      vcov = "hetero"
    )
    
    res_relincome <- feols(
      .[zs_focal] ~ sw(self_mobility + dad_mobility + pgdad_mobility, self_pgdad_mobility) +
        female*age + female*age^2 +now_relincome| wave + born_us + democrat + education + current_state + race,
      data = df |>
        mutate(
          self_mobility = ifelse(first_gen & !is.na(self_mobility), NA, self_mobility),
          dad_mobility = ifelse((first_gen | (dad_us == 0)) & !is.na(dad_mobility), NA, dad_mobility),
          pgdad_mobility = ifelse(((dad_us == 0) | (pgdad_us == 0)) & !is.na(pgdad_mobility), NA, pgdad_mobility),
          self_pgdad_mobility = ifelse((first_gen | (pgdad_us == 0)) & !is.na(self_pgdad_mobility), NA, self_pgdad_mobility)
        ),
      vcov = "hetero"
    )
    
    etable(
      res[1],
      res[3],
      res[5],
      res_relincome[1],
      res[2],
      res[4],
      res[6],
      res_relincome[2],
      keep = c("mobility"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 8),
        "-Wave fixed effects" = rep("\\checkmark", 8),
        "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark","\\checkmark"), 2),
        "-Race fixed effects" = rep(c("", "", "\\checkmark","\\checkmark"), 2),
        "-Relative income control" = rep(c("", "", "","\\checkmark"), 2)
      ),
      file = file.path(tab_dir, sub_dir, "mobility_us_only.tex"),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
  }
}