rm(list = ls())

here::i_am(file.path("code", "01_merge_county_data.R"))
library(here)
source(here("code", "config.R"))

df <- read_parquet(here("data", "analysis", "analysis.parquet"))

n_responses <- nrow(df)

slave_share <- read_csv(
  here("data", "raw", "enslaved", "enslaved_1860.csv")
) |>
  mutate(
    statefp = substr(GISJOIN, 2, 3),
    countyfp = substr(GISJOIN, 5, 7),
    fips = as.integer(paste0(statefp, countyfp)),
    slave_sh_1860 = AHB001/ (AHB001 + AHB002)
  ) |>
  distinct(fips, .keep_all = TRUE) |>
  select(fips, slave_sh_1860)

foreign_share <- read_dta(
    here(
      "data",
      "raw",
      "foreign",
      "Main_Tables.dta"
    ),
    col_select = c("fips_code", "foreign_avg")
  ) |>
    select(fips = fips_code, foreign_sh_1860_1920 = foreign_avg)

southern_white <- read_dta(
  here(
    "data",
    "raw",
    "southern_migration",
    "Southern_migration_1850-40_whites.dta"
  ),
  col_select = c("statefip", "county", "South", "year", "pct_Southerners_white")
)

southern_black <- read_dta(
  here(
    "data",
    "raw",
    "southern_migration",
    "Southern_migration_1850-40_blacks.dta"
  ),
  col_select = c("statefip", "county", "year", "pct_Southerners_black")
)

# NB: Defined only for non-Southern counties
southern_share <- southern_white |>
  left_join(southern_black, by = c("statefip", "county", "year")) |>
  mutate(fips = as.integer(paste0(
    formatC(
      statefip,
      width = 2,
      format = "d",
      flag = "0"
    ),
    formatC(
      county / 10,
      width = 3,
      format = "d",
      flag = "0"
    )
  ))) |>
  filter(South == 0, year >= 1900, year <= 1940) |>
  group_by(fips) |>
  summarize(
    south_wh_sh_1900_1940 = mean(pct_Southerners_white) / 100,
    south_bl_sh_1900_1940 = mean(pct_Southerners_black) / 100,
  )

# Confederate culture data
cci <- read_dta(
  here("data", "raw", "confederate_culture", "map_inputs.dta"),
  col_select = c("icpsrfip", "cci_score_1900s")
) |>
  mutate(
    icpsrfip = formatC(
      icpsrfip,
      width = 6,
      format = "d",
      flag = "0"
    ),
    fips = as.integer(paste0(
      substr(icpsrfip, 1, 2), substr(icpsrfip, 4, 6)
    ))
  ) |>
  select(fips, cci = cci_score_1900s)

county_df <- full_join(slave_share, foreign_share, by = "fips") |>
  full_join(southern_share, by = "fips") |>
  full_join(cci, by = "fips") |>
  # enslaved share is 0 if missing, but note that this doesn't include AK, HI, PR
  mutate(slave_sh_1860 = replace_na(slave_sh_1860, 0))

# PR, AK, and HI are not in the county data, so they will be set to missing
stopifnot(!any(floor(county_df$fips / 1000) %in% c(2, 15, 72)))

county_vars <- c(
  "slave_sh_1860",
  "foreign_sh_1860_1920",
  "south_wh_sh_1900_1940",
  "south_bl_sh_1900_1940",
  "cci"
)

# Merge with survey data
merged_df <- df |>
  select(
    responseid,
    u19_fips,
    dadu17_fips,
    mumu17_fips,
    pgdad_fips,
    mgdad_fips,
    pgmum_fips,
    mgmum_fips
  ) |>
  pivot_longer(-responseid, values_to = "fips") |>
  separate(name, into = c("loc", "var"), extra = "merge") |>
  mutate(loc = str_replace(loc, "u17", "")) |>
  filter(!is.na(fips)) |>
  mutate(
    # Oglala Lakota County, South Dakota was renamed from Shannon County in 2014
    fips = ifelse(fips == 46102, 46113, fips)
  ) |>
  left_join(county_df, by = "fips") |>
  pivot_wider(
    id_cols = responseid,
    names_from = loc,
    values_from = all_of(county_vars)
  ) |>
  right_join(df, by = "responseid") |>
  mutate(across(
    c(
      dadu17_fips,
      mumu17_fips,
      pgdad_fips,
      pgmum_fips,
      mgdad_fips,
      mgmum_fips
    ),
    \(x) replace_na(x, 0)
  ))

for (var in county_vars) {
  merged_df[[paste0(var, "_parents")]] <- rowMeans(merged_df[, paste0(var, c("_dad", "_mum"))], na.rm = TRUE)
  merged_df[[paste0(var, "_gparents")]] <- rowMeans(merged_df[, paste0(var, c("_pgdad", "_pgmum", "_mgdad", "_mgmum"))], na.rm = TRUE)
}

stopifnot(nrow(merged_df) == n_responses)

write_parquet(merged_df,
              here("data", "analysis", "analysis_county.parquet"))
