rm(list = ls())

here::i_am(file.path("code", "08_occupation_mobility.R"))
library(here)
source(here("code", "config.R"))

# Include number of clusters in fit statistics
set_etable_ncluster()

################################################################################
# Load survey data

df <- read_parquet(here("data", "analysis", "analysis.parquet"))

n_original <- nrow(df)

# Load occupation data
occ <- read_csv(
  file.path(base_dir, "data", "raw", "occupation_standing", "occupation_standing.csv")
)

occ_measures <- c("occscore", "sei", "presgl", "erscor50", "edscor50", "npboss50")

occ <- occ |>
  select(
    job,
    job_cleaned = job_cleaned_0,
    code_bls_detailed = code_bls_detailed_0,
    code_bls_broad = code_bls_broad_0,
    all_of(occ_measures)
  ) |>
  distinct(job, .keep_all = TRUE) |>
  mutate(
    across(c(erscor50, edscor50, npboss50), \(x) na_if(x, 999.9))
  )

# Mean occupational standing measures by broad BLS code
occ <- occ |>
  left_join(
    occ |>
      distinct(code_bls_detailed, .keep_all = TRUE) |>
      group_by(code_bls_broad) |>
      summarize(
        across(all_of(occ_measures),
               list("b" = \(x) mean(x, na.rm = TRUE)))
      ),
    by = "code_bls_broad"
  )
  
df <- df |>
  rename(resp_job = job) |>
  select(
    responseid,
    resp_job, dad_job, mum_job, pgdad_job, pgmum_job, mgdad_job, mgmum_job
  ) |>
  pivot_longer(-responseid, values_to = "job") |>
  separate(name, into = c("person", "foo"), extra = "merge") |>
  select(-foo) |>
  mutate(job = tolower(job)) |>
  left_join(occ, by = "job") |>
  pivot_wider(
    id_cols = responseid,
    names_from = person,
    values_from = c(code_bls_detailed, code_bls_broad, 
                    all_of(occ_measures), all_of(paste0(occ_measures, "_b")))
  ) |>
  right_join(
    df,
    by = "responseid"
  )

stopifnot(nrow(df) == n_original)

for (var in c(occ_measures, paste0(occ_measures, "_b"))) {
  df[[paste0(var, "_parents")]] <- rowMeans(
    df[, paste0(var, c("_dad", "_mum"))], na.rm = TRUE)
  df[[paste0(var, "_gparents")]] <- rowMeans(
    df[, paste0(var, c("_pgdad", "_pgmum", "_mgdad", "_mgmum"))], na.rm = TRUE)
}

################################################################################
# Regressions using occupation score based on broad BLS codes

res1 <- feols(
  zs4_unif ~ occscore_b_resp_dad + occscore_b_dad_pgdad +
    female*age + female*age^2 |
    wave + born_us + democrat + education + csw0(current_state, race),
  data = df |>
    mutate(
      across(starts_with("occscore"), \(x) x / 60),
      occscore_b_resp_dad = occscore_b_resp - occscore_b_dad,
      occscore_b_dad_pgdad = occscore_b_dad - occscore_b_pgdad,
    ),
  vcov = threeway ~ code_bls_broad_resp + code_bls_broad_dad + code_bls_broad_pgdad
)

res2 <- feols(
  zs4_unif ~ occscore_b_resp_pgdad + 
    female*age + female*age^2 |
    wave + born_us + democrat + education + csw0(current_state, race),
  data = df |>
    mutate(
      across(starts_with("occscore"), \(x) x / 60),
      occscore_b_resp_pgdad = occscore_b_resp - occscore_b_pgdad,
    ),
  vcov = twoway ~ code_bls_broad_resp + code_bls_broad_pgdad
)

etable(
  res1, res2,
  keep = "mobility",
  extralines = list(
    "-Demographic controls" = rep("\\checkmark", 6),
    "-Wave fixed effects" = rep("\\checkmark", 6),
    "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 2),
    "-Race fixed effects" = rep(c("", "", "\\checkmark"), 2)
  ),
  file = file.path(tab_dir, "baseline", "occ_mobility.tex"),
  # Common args
  tex = TRUE,
  signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
  se.row = FALSE,
  replace = TRUE
)

################################################################################
# Regressions using PC based on broad BLS codes

# Generate PC measures
for (person in c("resp", "dad", "mum", "parents", "pgdad", "pgmum", "mgdad", "mgmum", "gparents")) {
  
  res <- prcomp(
    as.formula(paste0("~ ", paste0(occ_measures, "_b_", person), collapse = " + ")),
    center = TRUE,
    scale = TRUE,
    data = df
  )
  
  name <- paste0("pc_b_", person)
  
  if (all(res$rotation[,1] < 0)) {
    df[[name]] <- -1 * predict(res, df)[, 1]
    res$rotation <- -1 *res$rotation
  } else {
    df[[name]] <- predict(res, df)[, 1]
  }
}

res1 <- feols(
  zs4_unif ~ pc_b_resp_dad + pc_b_dad_pgdad + 
    female*age + female*age^2 |
    wave + born_us + democrat + education + csw0(current_state, race),
  data = df |>
    mutate(
      across(starts_with("pc"), \(x) x / 60),
      pc_b_resp_dad = pc_b_resp - pc_b_dad,
      pc_b_dad_pgdad = pc_b_dad - pc_b_pgdad,
    ),
  vcov = threeway ~ code_bls_broad_resp + code_bls_broad_dad + code_bls_broad_pgdad
)

res2 <- feols(
  zs4_unif ~ pc_b_resp_pgdad +
    female*age + female*age^2 |
    wave + born_us + democrat + education + csw0(current_state, race),
  data = df |>
    mutate(
      across(starts_with("pc"), \(x) x / 60),
      pc_b_resp_pgdad = pc_b_resp - pc_b_pgdad,
    ),
  vcov = twoway ~ code_bls_broad_resp + code_bls_broad_pgdad
)

etable(
  res1, res2,
  keep = "mobility",
  extralines = list(
    "-Demographic controls" = rep("\\checkmark", 6),
    "-Wave fixed effects" = rep("\\checkmark", 6),
    "-State fixed effects" = rep(c("", "\\checkmark", "\\checkmark"), 2),
    "-Race fixed effects" = rep(c("", "", "\\checkmark"), 2)
  ),
  file = file.path(tab_dir, "baseline", "occ_mobility_pc.tex"),
  # Common args
  tex = TRUE,
  signif.code = c("***" = 0.01, "**" = 0.05, "*" = 0.10),
  se.row = FALSE,
  replace = TRUE
)
