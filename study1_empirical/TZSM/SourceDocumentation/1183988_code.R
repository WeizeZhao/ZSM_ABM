 library(here)
 library(readr)
 library(psych)
 library(tidyverse)

hb <- read_csv(here( "data", "s1a.csv"))

h_df <- select(hb, ends_with(".H"))
b_df <- select(hb, ends_with(".B"))

h_df_binary <- h_df - 1
b_df_binary <- b_df - 1

hostile_sum <- rowSums(h_df_binary)
benign_sum <- rowSums(b_df_binary)

hostile_mean <- rowMeans(h_df_binary)
benign_mean <- rowMeans(b_df_binary)

Hostile.Bias.Sum <- hostile_sum - benign_sum

Hostile.Bias.Mean <- hostile_mean - benign_mean

nfc_df <- select(hb, starts_with("NFClo"))
psych::alpha(nfc_df)

hb$need_for_closure_mean <- rowMeans(nfc_df)

# Simple Test
test <- lm(hb$Hostile.Bias.Mean ~ hb$zsm_mean)
summary(test)

#Standardized Estimates
test <- lm(scale(hb$Hostile.Bias.Mean) ~ scale(hb$zsm_mean))
summary(test)

confint(test)

# Robustness Checks

# Controlling for Need for Closure
test <- lm(scale(hb$Hostile.Bias.Mean) ~ scale(hb$zsm_mean) + scale(hb$need_for_closure_mean))
summary(test)

# Demographic covariates
test <- lm(scale(hb$Hostile.Bias.Mean) ~ scale(hb$zsm_mean) + scale(hb$age) + scale(hb$income) + hb$sex + scale(hb$education) + hb$race)
summary(test)

# Adding demographic and Need for closure
test <- lm(scale(hb$Hostile.Bias.Mean) ~ scale(hb$zsm_mean) + scale(hb$age) + scale(hb$income) + hb$sex +  scale(hb$education) + hb$race + scale(hb$need_for_closure_mean))
summary(test)

ggplot(hb, aes(hb$zsm_mean, scale(hb$Hostile.Bias.Mean))) +
  geom_smooth(method = lm, color = "red") +
  xlab("Zero-Sum Mindset") +
  ylab("Hostile Attribution Bias (Standardized)") +
  theme_classic() +
  geom_jitter() +
  theme(axis.text = element_text(size = 14),
        axis.title.x = element_text(size = 18),
        axis.title.y = element_text(size = 18))