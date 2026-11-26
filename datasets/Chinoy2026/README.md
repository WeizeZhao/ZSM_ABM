# README for Zero-Sum Thinking and the Roots of U.S. Political Divides (AER-2024-0692)

## Overview

The code in this replication package constructs the analysis data from the survey responses and auxiliary data in `data/raw`. Then, it runs the analysis to generate all figures and tables in the paper.

The entire pipeline can be run using `code/run_all.sh`, which sets up the required directory structure and calls 18 R scripts. The code should run for about 10 minutes.

## Data availability and provenance

The main data used is an original survey conducted by the authors over 7 waves between 2020 and 2023. This data is included in the replication package as `data/raw/zs_survey_aer.dta`. The survey instrument is available in an appendix to the paper, but note that only the variables used in this study are included in the replication file.

We supplement this survey data with the following publicly-available data, including:
- World Values Survey.
- World Inequality Database.
- World Bank.
- CPS ASEC, via IPUMS.
- 1860 decennial census, via IPUMS.

We also use data from previous papers, including:
- Foreign share by county (from Sequeira et al. 2020).
- Southern migration data (from Bazzi et al. 2023a).
- Confederate Culture Index (from Bazzi et al. 2023b).

### Statement about rights

We certify that the authors of the manuscript have legitimate access to and permission to use the data used in this manuscript. 

We certify that the authors of the manuscript have documented permission to redistribute/publish the data contained within this replication package. Appropriate permissions are documented in the [LICENSE.txt](LICENSE.txt) file.

### License for data

The survey data is licensed under a Creative Commons/CC-BY-NC license. See LICENSE.txt for details.

### Summary of availability

All data is publicly available. The main survey data is available in this repository. Other public-access datasets are freely available on the Internet.

### Details on each data source

| name                                       | filename                               | location                     | provided | citation                  |
|--------------------------------------------|----------------------------------------|------------------------------|----------|---------------------------|
| Survey about zero-sum thinking             | zs_survey_aer.dta                      | data/raw                     | TRUE     | N/A                       |
| World Values Survey Time Series 1981-2022  | WVS_Time_Series_1981-2022_rds_v5_0.rds | data/raw/wvs                 | FALSE    | Inglehart et al. (2022)   |
| GDP per capita                             | wb_gdp_per_capita_constant.csv         | data/raw/wb                  | TRUE     | World Bank                |
| Country codes                              | iso3.csv                               | data/raw/wb                  | TRUE     | World Bank                |
| World Inequality Database                  | WID_data_US.csv                        | data/raw/wid                 | TRUE     | World Inequality Database |
| 1860 share enslaved                        | enslaved_1860.csv                      | data/raw/enslaved            | TRUE     | Manson et al. (2024)      |
| Foreign share by county, 1860-1920         | Main_Tables.dta                        | data/raw/foreign             | TRUE     | Sequeira et al. (2020)    |
| Migration of white Southerners             | Southern_migration_1850-40_whites.dta  | data/raw/southern_migration  | TRUE     | Bazzi et al. (2023a)      |
| Migration of Black Southerners             | Southern_migration_1850-40_blacks.dta  | data/raw/southern_migration  | TRUE     | Bazzi et al. (2023a)      |
| Confederate Culture Index                  | map_inputs.dta                         | data/raw/confederate_culture | TRUE     | Bazzi et al. (2023b)      |
| CPS ASEC                                   | cps_asec.csv.gz                        | data/raw/cps                 | TRUE     | Flood et al. (2024)       |

- The main survey data used in this paper is in this archive. The data were collected by the authors, and are available under a Creative Commons Non-commercial license. The questionnaire is available in the appendix to the paper, but note that only the variables used in this study are included in the replication file.
  - Data file: `data/raw/zs_survey_aer.dta`
- The World Values Survey Time Series 1981-2022 (version 5.0) was downloaded from the [WVS website](https://www.worldvaluessurvey.org/WVSDocumentationWVL.jsp). We use the `.Rds` format. Save the file in the `data/raw/wvs/` folder. The data can be freely used for research, but redistribution is prohibited, so replicators must download the data themselves.
  - Data file: `data/raw/wvs/WVS_Time_Series_1981-2022_rds_v5_0.rds` (not provided)
- The data on foreign share by county from 1860-1920 is from Sequeira et al. (2020), and was obtained from those authors and included here with their permission.
  - Data file: `data/raw/foreign/Main_Tables.dta`
- The data on the number of enslaved individuals by county from the 1860 decennial census is publicly available and was downloaded from the [IPUMS NHGIS](https://www.nhgis.org/) website. Per their terms, we include the data extract needed to reproduce our results. To download another copy of the data, navigate to the IPUMS site and create an account, then create a new extract request. Select the dataset "1860 Census: Population, Agriculture & Other Data [US, States & Counties]" (`1860_cPAX`), tables "NT1. Total Population" and "NT16. Slave Status", and the "County" geographic level. Then submit the request and, once it is processed, download the data extract.
  - Data file: `data/raw/enslaved/enslaved_1860.csv`
- The data on Southern migration between 1850 and 1940 is from Bazzi et al. (2023a), and can be generated using their [replication package](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/KLIPEM). Per their license, we include the two files we need to reproduce our results. To generate a new copy of these files, download the Bazzi et al. (2023a) replication package, change the global root directory in the `0_master-results.do` script, and run that script. The two relevant files will be created in `Data - generated/Migration/`.
  - Data files: `data/raw/southern_migration/Southern_migration_1850-40_blacks.dta` and `data/raw/southern_migration/Southern_migration_1850-40_whites.dta`
- The data on Confederate culture is from Bazzi et al. (2023b), and was obtained from those authors and included here with their permission.
  - Data file: `data/raw/confederate_culture/map_inputs.dta`
- The CPS ASEC data is publicly available and was downloaded from the [IPUMS CPS](https://cps.ipums.org/cps/) website. Per their terms, we include the data extract needed to reproduce our results. To download another copy of the data, navigate to the IPUMS site and create an account, then create a new extract request. Select the 2022 ASEC sample and the following variables: `AGE, SEX, RACE, MARST, HISPAN, EMPSTAT, CLASSWKR, EDUC, FTOTVAL`. Then submit the request and, once it is processed, download the data extract.
  - Data file: `data/raw/cps/cps_asec.csv`
- The data on GDP per capita was downloaded from the [World Bank website](https://data.worldbank.org/indicator/NY.GDP.PCAP.KD).
  - Data file: `data/wb/wb_gdp_per_capita_constant.csv`
- The World Inequality Database data was downloaded from the [WID website](https://wid.world/). We use only the US file, which is included here with permission. To obtain another copy of this file, download the full dataset by navigating to the Data page and clicking "DOWNLOAD FULL DATASET." The US file is contained within the full dataset.
  - Data file: `data/raw/wid/WID_data_US.csv`

## Computational requirements

### Software requirements

The file `libraries.R` contains all dependencies and is loaded by each analysis script. It uses the `groundhog` package to install the required dependencies as of `2025-04-28`, which are:

- R 4.4.0
  - tidyverse 2.0.0
  - haven 2.5.4
  - arrow 19.0.1.1
  - labelled 2.14.0
  - fastDummies 1.7.5
  - glue 1.8.0
  - fixest 0.12.1
  - binsreg 1.1
  - broom 1.0.8
  - factoextra 1.0.7
  - Hmisc 5.2-3
  - EFAtools 0.4.6
  - kableExtra 1.4.0
  - latex2exp 0.9.6
  - knitr 1.50
  - ltm 1.2-0
  - statebins 1.4.0
  - ggtext 0.1.2
  - corrr 0.4.4
  - patchwork 1.3.0
  - gridExtra 2.3
  - lemon 0.5.0
  - conflicted 1.2.0

### Controlled randomness

No pseudo random generator is used in the analysis described here.

### Memory, runtime, and storage requirements

#### Summary

Approximate time needed to reproduce the analyses on a standard 2025 laptop: 10-60 minutes

Approximate storage space needed: 250 MB - 2 GB

#### Details

The code was last run on a 10-core Intel-based laptop with MacOS version 15.3. 

## Description of code

`code/run_all.sh` runs all the scripts below.

- `code/make_directories.R` ensures that the necessary directories are created.
- `code/00_make_analysis_data.R` processes the raw survey data and creates the main analysis data file, which is stored in `data/analysis/analysis.parquet`.
- `code/01_merge_county_data.R` merges the main analysis data with county-level variables and creates another analysis file, which is needed for some tables and figures, which is stored in `data/analysis/analysis_county.parquet`.

Then, the following files produce all the tables and figures in the paper and appendices:

- `code/02_sum_stats.R`
- `code/03_zs_descriptives.R`
- `code/04_politics.R`
- `code/05_policies.R`
- `code/06_race_enslavement.R`
- `code/07_mobility.R`
- `code/08_occupation_mobility.R`
- `code/09_immigration.R`
- `code/10_county_enslaved_share.R`
- `code/11_county_foreign_share.R`
- `code/12_southern_whites.R`
- `code/13_confederate_culture.R`
- `code/14_wvs.R`
- `code/15_cohorts_growth.R`
- `code/16_gelbach.R`
- `code/17_real_stakes.R`

### License for code

The code is licensed under a BSD license. See [LICENSE.txt](LICENSE.txt) for details.

## Instructions to replicators

- Download the World Values Survey data using the instructions above, and save the file in the `data/raw/wvs/` folder as indicated.
- Navigate to the `code` directory, and use `source run_all.sh` to run all steps in sequence.
  - Note that some tables and figures will be placed in the appropriate subdirectories of `results/tables/` and `results/figures/` based on the sample (baseline, hq1, hq2, or 2statement) they use.

## List of tables and programs

The provided code reproduces all tables and figures in the paper, with the exception of Figure 1, which is not based on any data.

### Main text:

| figure_or_table | number | title                                                                              | file_name                                                                | script                   |
|-----------------|--------|------------------------------------------------------------------------------------|--------------------------------------------------------------------------|--------------------------|
| Figure          | 1      | Block Diagram of Survey Flow                                                       | survey_flow.pdf                                                          | N/A                      |
| Figure          | 2      | Distributions of Responses to Zero-Sum Questions                                   | baseline/zs_histograms.pdf                                               | 03_zs_descriptives       |
| Figure          | 3      | Average Zero-Sum Index by Demographic Group                                        | baseline/demographics.pdf                                                | 03_zs_descriptives       |
| Figure          | 4      | Density of Zero-Sum Index By Party                                                 | baseline/zs_density_party.pdf                                            | 04_politics              |
| Figure          | 5      | Zero-Sum Thinking and Policy Views                                                 | baseline/policies.pdf                                                    | 05_policies              |
| Table           | 1      | Zero-Sum Thinking and Policy Views: Interactions                                   | baseline/zs_policy_hetero_full                                           | 05_policies              |
| Figure          | 6      | Comparing Zero-Sum Thinking to Other Core Beliefs: Standardized Coefficients       | baseline/policies_standardized_coefs                                     | 05_policies              |
| Figure          | 7      | Zero-Sum Thinking and Political Affiliation Across the World                       | wvs/wvs_binscatter                                                       | 14_wvs                   |
| Figure          | 8      | Zero-Sum Thinking and Policy Views Across the World                                | wvs/wvs_policy                                                           | 14_wvs                   |
| Figure          | 9      | Democrats Voting for Trump by Zero-Sum Quartile                                    | baseline/dem_trump                                                       | 04_politics              |
| Figure          | 10a    | Zero-Sum Thinking and Within-Party Differences                                     | baseline/dem_immig                                                       | 04_politics              |
| Figure          | 10b    | Zero-Sum Thinking and Within-Party Differences                                     | baseline/rep_redist                                                      | 04_politics              |
| Figure          | 11     | Economic Growth and Zero-Sum Thinking, By Birth Cohort                             | baseline/zs_inc_change_0_20_p0p50                                        | 15_cohorts_growth        |
| Figure          | 12     | Relationship Between GDP Growth in Childhood and Zero-Sum Thinking                 | wvs/wvs_gdp_binscatter                                                   | 14_wvs                   |
| Figure          | 13     | Zero-Sum Thinking and Ancestral Economic Mobility                                  | baseline/mobility                                                        | 07_mobility              |
| Table           | 2      | Zero-Sum Thinking and Ancestral Economic Mobility                                  | baseline/mobility_with_relincome                                         | 07_mobility              |
| Figure          | 14     | Zero-Sum Thinking and Immigration                                                  | baseline/immigration                                                     | 09_immigration           |
| Table           | 3      | Zero-Sum Thinking and Immigration                                                  | baseline/immigration                                                     | 09_immigration           |
| Table           | 4      | Zero-Sum Thinking and County Foreign Share 1860-1920                               | baseline/foreign_share_1860_1920_self_parents_gparents_immigrant_control | 11_county_foreign_share  |
| Table           | 5      | Zero-Sum Thinking and Race                                                         | baseline/race                                                            | 06_race_enslavement      |
| Table           | 6      | Zero-Sum Thinking and Ancestral Enslavement                                        | baseline/enslaved                                                        | 06_race_enslavement      |
| Table           | 7      | Zero-Sum Thinking and Ancestral Enslavement, By Episode                            | baseline/enslaved_episode                                                | 06_race_enslavement      |
| Figure          | 15     | Relationships Between County Enslaved Share and Zero-Sum Thinking                  | baseline/enslaved_share                                                  | 10_county_enslaved_share |
| Table           | 8      | Zero-Sum Thinking and Growing Up in Counties With Historical Enslavement           | baseline/enslaved_share_self_parents_gparents                            | 10_county_enslaved_share |
| Table           | 9      | Zero-Sum Thinking and Growing Up in Counties With In-Migration from the U.S. South | baseline/sw_share_self_parents_gparents                                  | 12_southern_whites       |
| Table           | 10     | Zero-Sum Thinking and Growing Up in Counties With Confederate Culture              | baseline/cci_self_parents_gparents                                       | 13_confederate_culture   |

### Appendix:

| figure_or_table | number | title                                                                                                                                                                    | file_name                                                              | script                   |
|-----------------|--------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|--------------------------|
| Figure          | A1     | Survey Duration by Wave                                                                                                                                                  | summary/duration_histograms                                            | 02_sum_stats             |
| Table           | A1     | Covariate Balance for Survey and U.S. Population                                                                                                                         | summary/balance_survey                                                 | 02_sum_stats             |
| Table           | A2     | Attrition                                                                                                                                                                | summary/attrition                                                      | 02_sum_stats             |
| Table           | A3     | Predictors of Attrition                                                                                                                                                  | summary/attrition_reg                                                  | 02_sum_stats             |
| Table           | A4     | Covariate Balance for Attrition                                                                                                                                          | summary/balance_attrition                                              | 02_sum_stats             |
| Table           | A5     | Covariate Balance for Respondents Missing Ancestors' Information                                                                                                         | summary/missing_ancestors_balance                                      | 02_sum_stats             |
| Table           | B2     | PCA Factor Loadings for Index Variables                                                                                                                                  | baseline/pca_loadings_other                                            | 00_make_analysis_data    |
| Table           | B3     | Summary Statistics for Survey Variables                                                                                                                                  | summary/summary_variables                                              | 02_sum_stats             |
| Table           | B4     | Summary Statistics for County-Level Variables                                                                                                                            | summary/summary_variables_county                                       | 02_sum_stats             |
| Table           | C1     | Correlations Among Zero-Sum Questions                                                                                                                                    | summary/zs_cors                                                        | 03_zs_descriptives       |
| Table           | C2     | Correlations Among Location Questions                                                                                                                                    | summary/location_cors                                                  | 02_sum_stats             |
| Table           | C3     | Correlations with Other Fundamental Attitudes                                                                                                                            | baseline/zs_other_attitudes_cors                                       | 03_zs_descriptives       |
| Figure          | C1     | Average Zero-Sum Index by Respondent's State of Residence                                                                                                                | baseline/current_state.pdf                                             | 03_zs_descriptives       |
| Figure          | C2     | Responses to Zero-Sum Questions by Party                                                                                                                                 | baseline/zs_domain_party                                               | 04_politics              |
| Figure          | C3     | Zero-Sum Thinking and Policy Views, By Domain                                                                                                                            | baseline/policies_all                                                  | 05_policies              |
| Table           | C4     | Multivariate Regression of Zero-Sum Thinking on Individual Characteristics                                                                                               | summary/demographics_reg                                               | 03_zs_descriptives       |
| Figure          | C4     | Zero-Sum Thinking and Policy Views -- Other Policy Outcomes                                                                                                              | baseline/policies_other_outcomes.pdf                                   | 05_policies              |
| Table           | C5     | Zero-Sum Thinking and Puzzles Related to U.S. Politics and Policies                                                                                                      | baseline/puzzles                                                       | 04_politics              |
| Figure          | C5     | Gelbach Decompositions of Policy Views                                                                                                                                   | baseline/gelbach_zs_attitudes                                          | 16_gelbach               |
| Figure          | C6     | Zero-Sum Index and World Values Survey Measure of Zero-Sum Thinking                                                                                                      | wvs/wvs_zsvalidation                                                   | 14_wvs                   |
| Figure          | C7     | Gelbach Decompositions of Policy Views Across the World                                                                                                                  | wvs/wvs_gelbach                                                        | 14_wvs                   |
| Table           | C6     | Zero-Sum Thinking by Birth Cohort                                                                                                                                        | baseline/cohorts                                                       | 15_cohorts_growth        |
| Figure          | C8     | Economic Growth and Zero-Sum Thinking, By Birth Cohort, Bottom 90\% Income Distribution                                                                                  | baseline/zs_inc_change_0_20_p0p90.pdf                                  | 15_cohorts_growth        |
| Table           | C7     | Zero-Sum Thinking and Ancestral Economic Mobility, Respondents 40 and Older                                                                                              | baseline/mobility_age40                                                | 07_mobility              |
| Table           | C8     | Zero-Sum Thinking and Ancestral Economic Mobility, Variables Included Individually                                                                                       | baseline/mobility_separate                                             | 07_mobility              |
| Table           | C9a    | Zero-Sum Thinking and Occupational Mobility                                                                                                                              | baseline/occ_mobility                                                  | 08_occupation_mobility   |
| Table           | C9b    | Zero-Sum Thinking and Occupational Mobility                                                                                                                              | baseline/occ_mobility_pc                                               | 08_occupation_mobility   |
| Table           | C10    | Zero-Sum Thinking and Ancestral Economic Mobility, Controlling for Current Income                                                                                        | baseline/mobility_with_income                                          | 07_mobility              |
| Table           | C11    | Zero-Sum Thinking and Ancestral Economic Mobility: U.S. Only                                                                                                             | baseline/mobility_us_only                                              | 07_mobility              |
| Table           | C12    | Zero-Sum Thinking and Mobility, With Enslaved Ancestors and Immigrant Generation Controls                                                                                | baseline/mobility_immig_enslaved                                       | 07_mobility              |
| Table           | C13    | Zero-Sum Thinking and Ancestral Economic Mobility, By Gender of Respondent                                                                                               | baseline/mobility_gender                                               | 07_mobility              |
| Table           | C14    | Zero-Sum Thinking and Ancestral Economic Mobility, Mother's Line, By Gender of Respondent                                                                                | baseline/mobility_maternal_gender                                      | 07_mobility              |
| Table           | C15    | Zero-Sum Thinking and Ancestral Economic Mobility, Separately for Downward and Upward Mobility                                                                           | baseline/mobility_up_down                                              | 07_mobility              |
| Table           | C16    | Zero-Sum Thinking and Immigration, Variables Included Individually                                                                                                       | baseline/immigration_separate                                          | 09_immigration           |
| Table           | C17    | Zero-Sum Thinking and County Foreign Share 1860-1920, Respondents With Grandparents Born Between 1870 and 1920                                                           | baseline/foreign_share_1860_1920_self_parents_gparents_grownup18701920 | 11_county_foreign_share  |
| Table           | C18    | Zero-Sum Thinking and Race, With Enslaved Ancestors Controls                                                                                                             | baseline/race_enslaved_control                                         | 06_race_enslavement      |
| Table           | C19    | Zero-Sum Thinking and Growing Up in Counties With Historical Enslavement: Fathers and Grandfathers                                                                       | baseline/enslaved_share_self_dad_pgdad                                 | 10_county_enslaved_share |
| Table           | C20a   | Zero-Sum Thinking and Growing Up in Counties With In-Migration from the U.S. South and Confederate Culture, With Controls for Southern Black Share and Enslaved Ancestor | baseline/sw_share_self_parents_gparents_sb_enslaved_control            | 12_southern_whites       |
| Table           | C20b   | Zero-Sum Thinking and Growing Up in Counties With In-Migration from the U.S. South and Confederate Culture, With Controls for Southern Black Share and Enslaved Ancestor | baseline/cci_self_parents_gparents_enslaved_control                    | 13_confederate_culture   |
| Table           | C21    | Zero-Sum Thinking and Growing Up in Counties With Confederate Culture: Separately for Black and White Respondents                                                        | baseline/cci_race                                                      | 13_confederate_culture   |
| Table           | C22a   | Zero-Sum Thinking and Growing Up in Counties With In-Migration from the U.S. South and Confederate Culture: Fathers and Grandfathers                                     | baseline/sw_share_self_dad_pgdad.tex                                   | 12_southern_whites       |
| Table           | C22b   | Zero-Sum Thinking and Growing Up in Counties With In-Migration from the U.S. South and Confederate Culture: Fathers and Grandfathers                                     | baseline/cci_self_dad_pgdad.tex                                        | 13_confederate_culture   |
| Table           | D1     | PCA Factor Loadings: First and Second Principal Components                                                                                                               | hq1/pca_zs_main                                                        | 00_make_analysis_data    |
| Figure          | D1     | Distributions of Responses to Zero-Sum Questions                                                                                                                         | hq1/zs_histograms                                                      | 03_zs_descriptives       |
| Figure          | D2     | Average Zero-Sum Index by Demographic Group                                                                                                                              | hq1/demographics                                                       | 03_zs_descriptives       |
| Figure          | D3     | Density of Zero-Sum Index By Party                                                                                                                                       | hq1/zs_density_party                                                   | 04_politics              |
| Figure          | D4     | Zero-Sum Thinking and Policy Views                                                                                                                                       | hq1/policies                                                           | 05_policies              |
| Figure          | D5     | Gelbach Decompositions of Policy Views                                                                                                                                   | hq1/gelbach_zs_attitudes                                               | 16_gelbach               |
| Figure          | D6     | Democrats Voting for Trump by Zero-Sum Quartile                                                                                                                          | hq1/dem_trump                                                          | 04_politics              |
| Figure          | D7a    | Zero-Sum Thinking and Within-Party Differences                                                                                                                           | hq1/dem_immig                                                          | 04_politics              |
| Figure          | D7b    | Zero-Sum Thinking and Within-Party Differences                                                                                                                           | hq1/rep_redist                                                         | 04_politics              |
| Table           | D2     | Zero-Sum Thinking and Ancestral Economic Mobility                                                                                                                        | hq1/mobility_with_relincome                                            | 07_mobility              |
| Table           | D3     | Zero-Sum Thinking and Immigration                                                                                                                                        | hq1/immigration                                                        | 09_immigration           |
| Table           | D4     | Zero-Sum Thinking and County Foreign Share 1860-1920, With Immigrant Generation Controls                                                                                 | hq1/foreign_share_1860_1920_self_parents_gparents_immigrant_control    | 11_county_foreign_share  |
| Table           | D5     | Zero-Sum Thinking and Race                                                                                                                                               | hq1/race                                                               | 06_race_enslavement      |
| Table           | D6     | Zero-Sum Thinking and Ancestral Enslavement                                                                                                                              | hq1/enslaved                                                           | 06_race_enslavement      |
| Table           | D7     | Zero-Sum Thinking and Growing Up in Counties With Historical Enslavement                                                                                                 | hq1/enslaved_share_self_parents_gparents                               | 10_county_enslaved_share |
| Table           | D8     | Zero-Sum Thinking and Growing Up in Counties With In-Migration from the U.S. South                                                                                       | hq1/sw_share_self_parents_gparents                                     | 12_southern_whites       |
| Table           | D9     | Zero-Sum Thinking and Growing Up in Counties With Confederate Culture                                                                                                    | hq1/cci_self_parents_gparents                                          | 13_confederate_culture   |
| Table           | D10    | PCA Factor Loadings: First and Second Principal Components                                                                                                               | hq2/pca_zs_main                                                        | 00_make_analysis_data    |
| Figure          | D8     | Distributions of Responses to Zero-Sum Questions                                                                                                                         | hq2/zs_histograms                                                      | 03_zs_descriptives       |
| Figure          | D9     | Average Zero-Sum Index by Demographic Group                                                                                                                              | hq2/demographics                                                       | 03_zs_descriptives       |
| Figure          | D10    | Density of Zero-Sum Index By Party                                                                                                                                       | hq2/zs_density_party                                                   | 04_politics              |
| Figure          | D11    | Zero-Sum Thinking and Policy Views                                                                                                                                       | hq2/policies                                                           | 05_policies              |
| Figure          | D12    | Gelbach Decompositions of Policy Views                                                                                                                                   | hq2/gelbach_zs_attitudes                                               | 16_gelbach               |
| Figure          | D13    | Democrats Voting for Trump by Zero-Sum Quartile                                                                                                                          | hq2/dem_trump                                                          | 04_politics              |
| Figure          | D14a   | Zero-Sum Thinking and Within-Party Differences                                                                                                                           | hq2/dem_immig                                                          | 04_politics              |
| Figure          | D14b   | Zero-Sum Thinking and Within-Party Differences                                                                                                                           | hq2/rep_redist                                                         | 04_politics              |
| Table           | D11    | Zero-Sum Thinking and Ancestral Economic Mobility                                                                                                                        | hq2/mobility_with_relincome                                            | 07_mobility              |
| Table           | D12    | Zero-Sum Thinking and Immigration                                                                                                                                        | hq2/immigration                                                        | 09_immigration           |
| Table           | D13    | Zero-Sum Thinking and County Foreign Share 1860-1920, With Immigrant Generation Controls                                                                                 | hq2/foreign_share_1860_1920_self_parents_gparents_immigrant_control    | 11_county_foreign_share  |
| Table           | D14    | Zero-Sum Thinking and Race                                                                                                                                               | hq2/race                                                               | 06_race_enslavement      |
| Table           | D15    | Zero-Sum Thinking and Ancestral Enslavement                                                                                                                              | hq2/enslaved                                                           | 06_race_enslavement      |
| Table           | D16    | Zero-Sum Thinking and Growing Up in Counties With Historical Enslavement                                                                                                 | hq2/enslaved_share_self_parents_gparents                               | 10_county_enslaved_share |
| Table           | D17    | Zero-Sum Thinking and Growing Up in Counties With In-Migration from the U.S. South                                                                                       | hq2/sw_share_self_parents_gparents                                     | 12_southern_whites       |
| Table           | D18    | Zero-Sum Thinking and Growing Up in Counties With Confederate Culture                                                                                                    | hq2/cci_self_parents_gparents                                          | 13_confederate_culture   |
| Figure          | E1     | Distributions of Responses to Zero-Sum Questions                                                                                                                         | 2statement/zs_histograms                                               | 03_zs_descriptives       |
| Table           | E1     | PCA Factor Loadings: First and Second Principal Components                                                                                                               | 2statement/pca_zs_main                                                 | 00_make_analysis_data    |
| Figure          | E2     | Relationship Between Baseline Zero-Sum Index and Two-Statement Zero-Sum Index                                                                                            | 2statement/2statement_binscatter                                       | 00_make_analysis_data    |
| Figure          | E3     | Average Zero-Sum Index by Demographic Group                                                                                                                              | 2statement/demographics                                                | 03_zs_descriptives       |
| Figure          | E4     | Density of Zero-Sum Index By Party                                                                                                                                       | 2statement/zs_density_party                                            | 04_politics              |
| Figure          | E5     | Zero-Sum Thinking and Policy Views                                                                                                                                       | 2statement/policies                                                    | 05_policies              |
| Figure          | E6     | Gelbach Decompositions of Policy Views                                                                                                                                   | 2statement/gelbach_zs_attitudes                                        | 16_gelbach               |
| Table           | F1     | Incentivized Zero-Sum Question                                                                                                                                           | baseline/incentivized_zs                                               | 17_real_stakes           |
| Table           | F2     | Donation to Racial Injustice Charities                                                                                                                                   | baseline/donation_any                                                  | 17_real_stakes           |
| Table           | F3     | Petition to Raise Tax Rate                                                                                                                                               | baseline/petition                                                      | 17_real_stakes           |

## References

- Bazzi, Samuel, Andreas Ferrara, Martin Fiszbein, Thomas Pearson, and Patrick A. Testa. 2023. “Replication Data for: ‘The Other Great Migration: Southern Whites and the New Right.’” Harvard Dataverse. https://doi.org/10.7910/DVN/KLIPEM.
- Bazzi, Samuel, Andreas Ferrara, Martin Fiszbein, Thomas Pearson, and Patrick Testa. 2023. “Data for: ‘The Confederate Diaspora.’”
- Flood, Sarah, Miriam King, Renae Rodgers, Steven Ruggles, and J. Robert Warren. 2022. “Integrated Public Use Microdata Series, Current Population Survey: Version 10.0 [dataset].”
- Inglehart, R., C. Haerpfer, A. Moreno, C. Welzel, K. Kizilova, J. Diez-Medrano, M. Lagos, P. Norris, E. Ponarin and B. Puranen (eds.). 2022. World Values Survey: All Rounds – Country-Pooled Datafile Version 3.0. Madrid, Spain & Vienna, Austria: JD Systems Institute & WVSA Secretariat. https://doi.org/10.14281/18241.17.
- Manson, Steven, Jonathan Schroeder, David Van Riper, Katherine Knowles, Tracy Kugler, Finn Roberts, and Steven Ruggles. 2024. “IPUMS National Historical Geographic Information System: Version 19.0 [dataset].”
- Sequeira, Sandra, Nathan Nunn, and Nancy Qian. 2020. "Data for: ‘Immigrants and the Making of America.’"
- World Bank. "GDP per capita (constant 2010 US$)." The World Bank Group. Accessed August 19, 2021. https://data.worldbank.org/indicator/NY.GDP.PCAP.KD.
- World Inequality Database. 2024. World Inequality Database. Accessed May 7, 2025. https://wid.world.

---

## Acknowledgements

This README is adapted from the example [here](https://github.com/social-science-data-editors/template_README/blob/development/template-README.md), written by Lars Vilhuber, Miklós Koren, Joan Llull, Marie Connolly, and Peter Morrow.
