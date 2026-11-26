rm(list = ls())

here::i_am(file.path("code", "10_county_enslaved_share.R"))
library(here)
source(here("code", "config.R"))

# Include number of clusters in fit statistics
set_etable_ncluster()

################################################################################
# Load survey data

est_df <- read_parquet(here("data", "analysis", "analysis_county.parquet"))

################################################################################
# Loop over ZS measures

for (zs_focal in c("zs4_unif", "zs4_hq1_unif", "zs4_hq2_unif")) {
  
  sub_dir <- get_sub_dir(zs_focal)
  
  ##############################################################################
  # Binscatters
  
  if (zs_focal == "zs4_unif") {
    binscatter_res <- function(y, x, vcov, data) {
      res1 <- binsreg(
        data[[y]],
        data[[x]],
        data = data,
        nbins = 40,
        polyreg = 1,
        masspoints = "off"
      )
      
      res2 <- feols(as.formula(paste0(y, "~", x)),
                    data = data,
                    vcov = as.formula(vcov))
      
      slope <- res2$coefficients[[x]]
      se <- res2$se[[x]]
      
      caption <- paste0("Slope = ",
                        sprintf("%.03f", slope),
                        " (",
                        sprintf("%.03f", se),
                        ")")
      
      list(
        dots = res1$data.plot$`Group Full Sample`$data.dots,
        poly = res1$data.plot$`Group Full Sample`$data.poly,
        cb = if (!is.null(res1$data.plot$`Group Full Sample`$data.cb)) {
          res1$data.plot$`Group Full Sample`$data.cb
        } else {
          NULL
        },
        caption = caption
      )
    }
    
    res1 <- binscatter_res(
      zs_focal,
      "slave_sh_1860_u19",
      "cluster ~ u19_fips",
      est_df
    )
    
    res2 <- binscatter_res(
      zs_focal,
      "slave_sh_1860_parents",
      "twoway ~ dadu17_fips + mumu17_fips",
      est_df
    )
    
    res3 <- binscatter_res(
      zs_focal,
      "slave_sh_1860_gparents",
      "fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips",
      est_df
    )
    
    dots <- bind_rows(
      res1$dots |> mutate(who = "Respondent"),
      res2$dots |> mutate(who = "Parents"),
      res3$dots |> mutate(who = "Grandparents")
    ) |>
      mutate(who = factor(who, levels = c(
        "Respondent", "Parents", "Grandparents"
      )))
    
    poly <- bind_rows(
      res1$poly |> mutate(who = "Respondent"),
      res2$poly |> mutate(who = "Parents"),
      res3$poly |> mutate(who = "Grandparents")
    ) |>
      mutate(who = factor(who, levels = c(
        "Respondent", "Parents", "Grandparents"
      )))
    
    caption <- bind_rows(
      tibble(label = res1$caption) |> mutate(who = "Respondent"),
      tibble(label = res2$caption) |> mutate(who = "Parents"),
      tibble(label = res3$caption) |> mutate(who = "Grandparents")
    ) |>
      mutate(who = factor(who, levels = c(
        "Respondent", "Parents", "Grandparents"
      )),
      x = 0.72,
      y = 0.484)
    
    plot <- ggplot() +
      geom_point(data = dots, aes(x = x, y = fit), color = "#333333") +
      geom_line(
        data = poly,
        aes(x = x, y = fit),
        color = "#648FFF",
        linewidth = 0.75
      ) +
      geom_richtext(
        data = caption,
        aes(x = x, y = y, label = label, group = who),
        inherit.aes = FALSE,
        fill = NA, label.color = NA,  # no background, no border
        size = 3, hjust = 1, vjust = 1,
        text.color = "black"
      ) +
      labs(x = "1860 enslaved share in childhood county", y = "Zero-sum index (0 to 1)") +
      theme_minimal() +
      theme(
        panel.grid.minor.x = element_blank(),
        panel.grid.minor.y = element_blank(),
        panel.spacing = unit(1.5, "lines")
      ) +
      facet_wrap( ~ who) +
      xlim(0, 0.75) +
      ylim(0.48, 0.57)
    
    ggsave(
      file.path(fig_dir, sub_dir, "enslaved_share.pdf"),
      plot,
      width = 8,
      height = 3
    )
  }
  
  ##############################################################################
  # Parents and grandparents average slave share
  
  res1 <- feols(
    .[zs_focal] ~ slave_sh_1860_u19 +
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + csw(current_state, race, slave_dum),
    data = est_df,
    vcov = cluster ~ u19_fips
  )
  
  res2 <- feols(
    .[zs_focal] ~ slave_sh_1860_parents +
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + csw(current_state, race, slave_dum),
    data = est_df,
    vcov = twoway ~ dadu17_fips + mumu17_fips
  )
  
  res3 <- feols(
    .[zs_focal] ~ slave_sh_1860_gparents +
      female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
      wave + born_us + democrat + hhincome + education + csw(current_state, race, slave_dum),
    data = est_df,
    vcov = fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips
  )
  
  mean_x <-
    c(res1 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$slave_sh_1860_u19)),
      res2 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$slave_sh_1860_parents)),
      res3 |> sapply(\(x) mean(est_df[x$obs_selection$obsRemoved,]$slave_sh_1860_gparents))) |>
    as.numeric() |>
    sprintf(fmt = "%.03f") 
  
  
  sd_x <-
    c(res1 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$slave_sh_1860_u19)),
      res2 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$slave_sh_1860_parents)),
      res3 |> sapply(\(x) sd(est_df[x$obs_selection$obsRemoved,]$slave_sh_1860_gparents))) |>
    as.numeric() |>
    sprintf(fmt = "%.03f")
  
  etable(
    res1,
    res2,
    res3,
    keep = c("enslaved share"),
    extralines = list(
      "-Demographic controls" = rep("\\checkmark", 9),
      "-Wave fixed effects" = rep("\\checkmark", 9),
      "-State fixed effects" =rep("\\checkmark", 9),
      "-Race fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 3),
      "-Enslaved ancestor" = rep(c("", "","\\checkmark"), 3),
      "_Indep. variable mean" = mean_x,
      "_Indep. variable std. dev." = sd_x
    ),
    file = file.path(
      tab_dir,
      sub_dir,
      "enslaved_share_self_parents_gparents.tex"
    ),
    # Common args
    tex = TRUE,
    signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
    se.row = FALSE,
    replace = TRUE
  )
  
  if (zs_focal == "zs4_unif") {
  
    res4 <- feols(
      .[zs_focal] ~ slave_sh_1860_u19 + slave_sh_1860_parents + slave_sh_1860_gparents +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race, slave_dum),
      data = est_df,
      vcov = cluster ~ u19_fips
    )
    
    etable(
      res1,
      res2,
      res3,
      res4,
      keep = c("enslaved share"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 16),
        "-Wave fixed effects" = rep("\\checkmark", 16),
        "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark", "\\checkmark"), 4),
        "-Race fixed effects" = rep(c("", "", "\\checkmark", "\\checkmark"), 4),
        "-Enslaved ancestor" = rep(c("", "", "", "\\checkmark"), 4)
      ),
      file = file.path(
        tab_dir,
        sub_dir,
        "enslaved_share_self_parents_gparents_all_together.tex"
      ),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )

    ##############################################################################
    # Fathers and grandfathers, with control for respondent
    # enslavement history
    
    res1 <- feols(
      .[zs_focal] ~ slave_sh_1860_u19 +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw(current_state, race, slave_dum),
      data = est_df,
      vcov = cluster ~ u19_fips
    )
    
    res2 <- feols(
      .[zs_focal] ~ slave_sh_1860_dad +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw(current_state, race, slave_dum),
      data = est_df,
      vcov = twoway ~ dadu17_fips + mumu17_fips
    )
    
    res3 <- feols(
      .[zs_focal] ~ slave_sh_1860_pgdad + 
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw(current_state, race, slave_dum),
      data = est_df,
      vcov = fourway ~ pgdad_fips + pgmum_fips + mgdad_fips + mgmum_fips
    )
    
    etable(
      res1,
      res2,
      res3,
      keep = c("enslaved share"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 9),
        "-Wave fixed effects" = rep("\\checkmark", 9),
        "-State fixed effects" = rep("\\checkmark", 9),
        "-Race fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 3),
        "-Enslaved ancestor" = rep(c("", "", "\\checkmark"), 3)
      ),
      file = file.path(
        tab_dir,
        sub_dir,
        "enslaved_share_self_dad_pgdad.tex"
      ),
      # # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
    
    ##############################################################################
    # Self, father, grandfather in same regression
    
    res4 <- feols(
      .[zs_focal] ~ slave_sh_1860_u19 + slave_sh_1860_dad + slave_sh_1860_pgdad +
        female*age + female*age^2 + i(hhincome, age, ref = "7000") + i(hhincome, age^2, ref = "7000") |
        wave + born_us + democrat + hhincome + education + csw0(current_state, race, slave_dum),
      data = est_df,
      vcov = threeway ~ u19_fips + dadu17_fips + pgdad_fips
    )
    
    etable(
      res1,
      res2,
      res3,
      res4,
      keep = c("enslaved share"),
      extralines = list(
        "-Demographic controls" = rep("\\checkmark", 16),
        "-Wave fixed effects" = rep("\\checkmark", 16),
        "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark", "\\checkmark"), 4),
        "-Race fixed effects" = rep(c("", "", "\\checkmark", "\\checkmark"), 4),
        "-Enslaved ancestor" = rep(c("", "", "", "\\checkmark"), 4)
      ),
      file = file.path(
        tab_dir,
        sub_dir,
        "enslaved_share_self_dad_pgdad_all_together.tex"
      ),
      # Common args
      tex = TRUE,
      signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
      se.row = FALSE,
      replace = TRUE
    )
  }
}