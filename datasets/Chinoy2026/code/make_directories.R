rm(list = ls())

here::i_am(file.path("code", "make_directories.R"))
library(here)
source(here("code", "config.R"))

dir.create(file.path(base_dir, "data", "analysis"), showWarnings = FALSE)

dir.create(file.path(base_dir, "results"), showWarnings = FALSE)

fig_dir <- file.path(base_dir, "results", "figures")
dir.create(fig_dir, showWarnings = FALSE)

for (subdir in c("summary", "baseline", "2statement", "hq1", "hq2", "wvs")) {
  dir.create(file.path(fig_dir, subdir), showWarnings = FALSE)
}

tab_dir <- file.path(base_dir, "results", "tables")
dir.create(tab_dir, showWarnings = FALSE)

for (subdir in c("summary", "baseline", "2statement", "hq1", "hq2", "wvs")) {
  dir.create(file.path(tab_dir, subdir), showWarnings = FALSE)
}