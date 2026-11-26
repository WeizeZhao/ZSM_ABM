#!/bin/bash

Rscript make_directories.R
Rscript 00_make_analysis_data.R
Rscript 01_merge_county_data.R
Rscript 02_sum_stats.R
Rscript 03_zs_descriptives.R
Rscript 04_politics.R
Rscript 05_policies.R
Rscript 06_race_enslavement.R
Rscript 07_mobility.R
Rscript 08_occupation_mobility.R
Rscript 09_immigration.R
Rscript 10_county_enslaved_share.R
Rscript 11_county_foreign_share.R
Rscript 12_southern_whites.R
Rscript 13_confederate_culture.R
Rscript 14_wvs.R
Rscript 15_cohorts_growth.R
Rscript 16_gelbach.R
Rscript 17_real_stakes.R