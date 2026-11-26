if (!require("groundhog", character.only = TRUE)) {
  install.packages("groundhog")
}

library("groundhog")

pkgs <- c(
  "tidyverse",
  "haven",
  "arrow",
  "labelled",
  "fastDummies",
  "glue",
  "fixest",
  "binsreg",
  "broom",
  "factoextra",
  "Hmisc",
  "EFAtools",
  "kableExtra",
  "latex2exp",
  "knitr",
  "ltm", # needed for cronbach.alpha
  "statebins",
  "ggtext",
  "corrr",
  "patchwork",
  "grid",
  "gridExtra",
  "lemon",
  "conflicted"
)

groundhog.library(pkgs, "2025-04-28")