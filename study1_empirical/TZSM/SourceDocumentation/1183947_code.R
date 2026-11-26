library(dplyr)

library(here)

library(tidyverse)

library(readr)
library(apaTables)
library(psych)

# Loading Sample J

sj <- read_csv(here("data", "s14.csv"))

#R1_P1_sends  -- Round 1, Player 1 (< participant) amount sent
colnames(sj)

# Simple Test
test <- lm(sj$R1_P1_sends ~ sj$zsm_mean)
summary(test)

# Examining Correlates 
colnames(sj)

covariates <- select(sj, 8:19) 
covariates <- select(covariates, -att_check)
colnames(covariates)

apa.cor.table(covariates)

# With Correlated Covariates 
test <- lm(sj$R1_P1_sends ~ sj$zsm_mean + sj$sex_numeric)
summary(test)

# With All Covariates - Note: 60 participants chose not to report income so this reduces sample by 60 participants 
test <- lm(scale(sj$R1_P1_sends) ~ scale(sj$zsm_mean) + sj$sex_numeric + scale(sj$income_numeric) + scale(sj$education) + scale(sj$age) + sj$real_player)
summary(test)

motive_corr_table <- select(sj, zsm_mean,  R1_P1_sends, R2_P1_sendsback, P1_final, contains("motive"))
apa.cor.table(motive_corr_table)

#Earn as many tickets as possible
test <- lm(scale(sj$game_motives_1) ~ scale(sj$zsm_mean) + sj$sex + scale(sj$income_numeric) + scale(sj$education) + scale(sj$age))
summary(test)

#Earn more than the other player
test <- lm(scale(sj$game_motives_2) ~ scale(sj$zsm_mean) + sj$sex + scale(sj$income_numeric) + scale(sj$education) + scale(sj$age))
summary(test)

#
test <- lm(scale(sj$game_motives_3) ~ scale(sj$zsm_mean) + sj$sex + scale(sj$income_numeric) + scale(sj$education) + scale(sj$age))
summary(test)

# 
test <- lm(scale(sj$game_motives_4) ~ scale(sj$zsm_mean) + sj$sex + scale(sj$income_numeric) + scale(sj$education) + scale(sj$age))
summary(test)

final_earning_test <- lm(sj$P1_final ~ sj$zsm_mean)
summary(final_earning_test)

final_earning_test <- lm(scale(sj$P1_final) ~ scale(sj$zsm_mean))
summary(final_earning_test)

final_earning_test <- lm(scale(sj$P1_final) ~ scale(sj$zsm_mean) + sj$sex)
summary(final_earning_test)

final_earning_test <- lm(sj$P1_final ~ sj$zsm_mean + sj$sex)
summary(final_earning_test)

describe(sj$P1_final)

describe(sj$zsm_mean)

2.76 + 0.98 # Mean + 1 SD

2.76 - 0.98 # Mean + 1 SD

high_zsm_df <- filter(sj, sj$zsm_mean > 3.74)
low_zsm_df <- filter(sj, sj$zsm_mean < 1.78)

describe(high_zsm_df$P1_final)

describe(low_zsm_df$P1_final)

# Mean differences: 223.82 - 184.09 = 39.74 
# Median differences: 200-158 = 42
 
 
describe(high_zsm_df$R1_P1_sends) # Median = 33

describe(low_zsm_df$R1_P1_sends) # Median = 50

hist(high_zsm_df$R1_P1_sends)

hist(low_zsm_df$R1_P1_sends)

summary(high_zsm_df$R1_P1_sends>50) # 23.6% of those high in ZSM sent more than 50% / or 76% sent less than 50%

summary(high_zsm_df$R1_P1_sends==100)  #14%

summary(high_zsm_df$R1_P1_sends==0) # 12%

summary(low_zsm_df$R1_P1_sends>50) # 37%

summary(low_zsm_df$R1_P1_sends==100)  #25%

summary(low_zsm_df$R1_P1_sends==0) # 6%