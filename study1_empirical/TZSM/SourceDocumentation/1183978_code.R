library(here)
library(readr)
library(psych)
library(tidyverse)
library(apaTables)

hb1 <- read_csv(here("data","s12.csv"))

hb1$condition <- as.factor(hb1$condition)
hb1$condition <- relevel(hb1$condition, "non_zero_sum")

summary(hb1$condition)

# Define the reverse_key() function
reverse_key <- function(x) {
  8 - x
}

hab_df <- select(hb1, contains("story_"), -contains("retalia"))
colnames(hab_df)

# Apply reverse_key() to variables ending with "_benign" and rename with "_recoded"
hb1 <- hb1 %>%
  mutate(across(ends_with("_benign"), ~ reverse_key(.x), .names = "{.col}_recoded"))


# Checking for perfect negative correlation to confirm recoding

cor.test(hb1$zs_story_2_benign_recoded, hb1$zs_story_2_benign) 

hb1_df <- select(hb1, ends_with("hostile") | ends_with("benign_recoded"))

colnames(hb1_df)

# Combining Columns with Corresponding Questions 

hb1$story_1_hostile_attribution <- coalesce(hb1_df$zs_story_1_hostile, hb1_df$nzs_story_1_hostile)
hb1$story_1_benign_attribution_recoded <- coalesce(hb1_df$zs_story_1_benign_recoded, hb1_df$nzs_story_1_benign_recoded)

hb1$story_2_hostile_attribution <- coalesce(hb1_df$zs_story_2_hostile, hb1_df$nzs_story_2_hostile)
hb1$story_2_benign_attribution_recoded <- coalesce(hb1_df$zs_story_2_benign_recoded, hb1_df$nzs_story_2_benign_recoded)

hb1$story_3_hostile_attribution <- coalesce(hb1_df$zs_story_3_hostile, hb1_df$nzs_story_3_hostile)
hb1$story_3_benign_attribution_recoded <- coalesce(hb1_df$zs_story_3_benign_recoded, hb1_df$nzs_story_3_benign_recoded)

hb1$story_4_hostile_attribution <- coalesce(hb1_df$zs_story_4_hostile, hb1_df$nzs_story_4_hostile)
hb1$story_4_benign_attribution_recoded <- coalesce(hb1_df$zs_story_4_benign_recoded, hb1_df$nzs_story_4_benign_recoded)

hostile_attributions_df <- select(hb1, contains("attribution"))

# Hostile Attributions Scale Reliability

hostile_omega <-psych::omega(hostile_attributions_df)

hostile_omega$omega.tot

hostile_alpha <- psych::alpha(hostile_attributions_df)
hostile_alpha$total

hb1$hostile_bias_mean <- rowMeans(hostile_attributions_df)

library(tidyverse)

summary_stats <- hb1 %>%
  group_by(condition) %>%
  summarise(mean_retaliate = mean(retaliate_mean, na.rm = TRUE),
            sd_retaliate = sd(retaliate_mean, na.rm = TRUE),
            se_retaliate = sd(retaliate_mean, na.rm = TRUE) / sqrt(n()),
            mean_hostile_bias = mean(hostile_bias_mean, na.rm = TRUE),
            sd_hostile_bias = sd(hostile_bias_mean, na.rm = TRUE),
            se_hostile_bias = sd(hostile_bias_mean, na.rm = TRUE) / sqrt(n()))

print(summary_stats)

# Load the necessary packages
library(tidyverse)

# Perform the t-test
t_test_results <- hb1 %>%
  group_by(condition) %>%
  summarise(
    mean_hostile_bias = mean(hostile_bias_mean),
    sd_hostile_bias = sd(hostile_bias_mean),
    se_hostile_bias = sd(hostile_bias_mean) / sqrt(n())
  ) %>%
  ungroup() %>%
  mutate(condition = as.factor(condition))

# Conduct the t-test
t_test <- t.test(hostile_bias_mean ~ condition, data = hb1)
t_test_2 <- t.test(retaliate_mean~ condition, data = hb1)

# Extract the t-value, degrees of freedom, and p-value from the t-test results
t_value <- t_test$statistic
df <- t_test$parameter
p_value <- t_test$p.value

# Print the t-test results, t-value, degrees of freedom, and p-value
print(t_test_results)

cat("\n")

cat("T-value: ", t_value, "\n")

cat("Degrees of Freedom: ", df, "\n")

cat("P-value: ", p_value, "\n")

cohen.d(hb1$hostile_bias_mean, hb1$condition)

cohen.d(hb1$retaliate_mean, hb1$condition)

cohen.d(hb1$zsm_mean, hb1$condition)

test <- lm(hb1$hostile_bias_mean ~  hb1$zsm_mean + hb1$condition)
summary(test)

#Standardized
test <- lm(scale(hb1$hostile_bias_mean) ~  scale(hb1$zsm_mean) + as.factor(hb1$condition))
summary(test)

# Interaction
test <- lm(hb1$hostile_bias_mean ~ hb1$condition * hb1$zsm_mean)
summary(test)

#Standardized
test <- lm(scale(hb1$hostile_bias_mean) ~ as.factor(hb1$condition) * scale(hb1$zsm_mean))
summary(test)

nrow(hb1)

test <- lm(hb1$retaliate_mean ~ hb1$condition + hb1$zsm_mean)
summary(test)

test <- lm(scale(hb1$retaliate_mean) ~ as.factor(hb1$condition) + scale(hb1$zsm_mean))
summary(test)

test <- lm(scale(hb1$retaliate_mean) ~ as.factor(hb1$condition) + scale(hb1$zsm_mean) + hb1$sex + hb1$age + hb1$education + hb1$income)
summary(test)

# Fit the linear regression model
test <- lm(hb1$retaliate_mean ~ hb1$condition * hb1$zsm_mean)


# Create dummy variables for the categorical variable "condition"
condition_dummies <- model.matrix(~ hb1$condition - 1)

# Fit the linear regression model using the dummy variables and the interaction term
test <- lm(hb1$retaliate_mean ~ condition_dummies * hb1$zsm_mean)

# Extract the coefficient estimates from the model
coefficients <- coef(test)

# Calculate the standard deviation of the predictor variable
sd_zsm_mean <- sd(hb1$zsm_mean)

# Calculate the standardized beta coefficients
standardized_coefficients <- coefficients / c(sd_zsm_mean, sd_zsm_mean)

# Perform the t-test
t_test_results <- hb1 %>%
  group_by(condition) %>%
  summarise(
    mean_retaliation = mean(retaliate_mean),
    sd_retaliate_ = sd(retaliate_mean),
    se_retaliate = sd(retaliate_mean) / sqrt(n())
  ) %>%
  ungroup() %>%
  mutate(condition = as.factor(condition))

# Conduct the t-test
t_test <- t.test(retaliate_mean ~ condition, data = hb1)

# Extract the t-value, degrees of freedom, and p-value from the t-test results
t_value <- t_test$statistic
df <- t_test$parameter
p_value <- t_test$p.value

# Print the t-test results, t-value, degrees of freedom, and p-value
print(t_test_results)

cat("\n")

cat("T-value: ", t_value, "\n")

cat("Degrees of Freedom: ", df, "\n")

cat("P-value: ", p_value, "\n")

#Unstandardized
test_1 <- lm(hb1$retaliate_mean ~ hb1$condition * hb1$zsm_mean)
summary(test_1)

#hb1$condition <- if_else(hb1$condition =="non_zero_sum", 0,1)
test_2 <- lm(scale(hb1$retaliate_mean) ~ as.factor(hb1$condition) * scale(hb1$zsm_mean))
summary(test_2)

test <- lm(scale(hb1$hostile_bias_mean) ~ scale(hb1$zsm_mean) * hb1$condition)
summary(test)

ggplot(hb1, aes(hb1$zsm_mean, hb1$hostile_bias_mean, color = condition)) + geom_smooth(method =lm)

cohen.d(hb1$zsm_mean, hb1$condition)

cohen.d(hb1$retaliate_mean, hb1$condition)

test <- lm(scale(hb1$retaliate_mean) ~ hb1$condition)
summary(test)

levels(as.factor(hb$att_check)) # Inspecting unique entries

nrow(hb) #total n

hb <- filter(hb, hb$att_check == "six" | hb$att_check == "Six" | hb$att_check == "6"  | hb$att_check == "6 (six)" | hb$att_check == "6 Six" | hb$att_check == "Six." | hb$att_check == "SIX" | hb$att_check == "6 or six" | hb$att_check == "friday has six letters") 

levels(as.factor(hb$att_check))

nrow(hb) # remaining number of participants

summary(as.factor(hb$condition))

nrow(hb)

# Describe Condition Allocations
hb$condition <- as.factor(hb$condition)

levels(hb$condition)

summary((hb$condition)) #Noting an unused blank level 

hb$condition <- droplevels(hb$condition)
levels(hb$condition) 

describe(hb$age)

summary(as.factor(hb$race))/nrow(hb)

summary(as.factor(hb$sex))/nrow(hb)

nrow(hb)

# Creating a dataframe with ratings of situationally-specific zero-sum beliefs

manip_check_df <- select(hb, contains("man_ch"))

colnames(manip_check_df) # Coalescing matching items across conditions

hb$mc_marathon_1 <- coalesce(manip_check_df$zs_marathon_man_ch_1, manip_check_df$nzs_marathon_man_ch1)

hb$mc_marathon_2 <- coalesce(manip_check_df$zs_marathon_man_ch_2, manip_check_df$nzs_marathon_man_ch2)

hb$mc_job_1   <- coalesce(manip_check_df$zs_job_man_ch_1, manip_check_df$nzs_job_man_ch1)

hb$mc_job_2   <- coalesce(manip_check_df$zs_job_man_ch_2, manip_check_df$nzs_job_man_ch2)

hb$mc_politics_1 <- coalesce(manip_check_df$zs_politics_man_ch_1, manip_check_df$nzs_politics_man_ch1)

hb$mc_politics_2 <- coalesce(manip_check_df$zs_politics_man_ch_2, manip_check_df$nzs_politics_man_ch2)

hb$mc_academic_1 <- coalesce(manip_check_df$zs_academic_man_ch_1, manip_check_df$nzs_academic_man_ch1)

hb$mc_academic_2 <- coalesce(manip_check_df$zs_academic_man_ch_2, manip_check_df$nzs_academic_man_ch2)

manip_check_df <- select(hb, starts_with("mc_"))

summary(complete.cases(manip_check_df))

psych::alpha(manip_check_df)

omega_man_ch <- psych::omega(manip_check_df)

omega_man_ch$omega.tot

# Creating composite score of zero-sum beliefs
hb$zs_beliefs_mean <- rowMeans(manip_check_df)

manipulation_check_results <- hb %>%
  group_by(condition) %>%
  summarise(
    mean_zs_beliefs_mean = mean(zs_beliefs_mean, na.rm =T),
    sd_zs_beliefs_mean = sd(zs_beliefs_mean, na.rm = T),
    se_zs_beliefs_mean = sd(zs_beliefs_mean, na.rm = T) / sqrt(n())
  ) %>%
  ungroup() %>%
  mutate(condition = as.factor(condition))

manipulation_check_results 

# Calculate Cohen's d using two different packages
psych::cohen.d(hb$zs_beliefs_mean, hb$condition)

effsize::cohen.d(hb$zs_beliefs_mean, hb$condition) 

# Conducting t-test comparing zero-sum beliefs between conditions
t_test <- t.test(zs_beliefs_mean ~ condition, data = hb)

# Extract the t-value, degrees of freedom, and p-value from the t-test results
t_value <- t_test$statistic
df <- t_test$parameter
p_value <- t_test$p.value

# Print the t-test results, t-value, degrees of freedom, and p-value
print(t_test)

cat("\n")

cat("T-value: ", t_value, "\n")

cat("Degrees of Freedom: ", df, "\n")

cat("P-value: ", p_value, "\n")

# Define the reverse_key() function
reverse_key <- function(x) {
  8 - x
}

hab_df <- select(hb, contains("story_"))
colnames(hab_df)

# Apply reverse_key() to variables ending with "_benign" and rename with "_recoded"
hb <- hb %>%
  mutate(across(ends_with("_benign"), ~ reverse_key(.x), .names = "{.col}_recoded"))

# View the updated dataset
colnames(hb)

# Checking for perfect negative correlation to confirm recoding

cor.test(hb$zs_story_2_benign_recoded, hb$zs_story_2_benign) 

hb_df <- select(hb, ends_with("hostile") | ends_with("benign_recoded"))

colnames(hb_df)

# Also checking  reliability to confirm reverse coding

attributions_zs_df <- select(hb_df, starts_with("zs_")) # checking these separately since there will be missing values due to random assignment to conditions

psych::alpha(attributions_zs_df)

omega_hb_nzs <- psych::omega(attributions_zs_df)

omega_hb_nzs$omega.tot  

attributions_nzs_df <- select(hb_df, starts_with("nzs_"))
alpha_hb_nzs <- psych::alpha(attributions_nzs_df, check.keys = F)
alpha_hb_nzs$total

omega_hb_nzs <- psych::omega(attributions_nzs_df, nfactors = 1)
omega_hb_nzs$omega.tot 

hb$story_1_hostile_attribution <- coalesce(hb_df$zs_story_1_hostile, hb_df$nzs_story_1_hostile)
hb$story_1_benign_attribution_recoded <- coalesce(hb_df$zs_story_1_benign_recoded, hb_df$nzs_story_1_benign_recoded)

hb$story_2_hostile_attribution <- coalesce(hb_df$zs_story_2_hostile, hb_df$nzs_story_2_hostile)
hb$story_2_benign_attribution_recoded <- coalesce(hb_df$zs_story_2_benign_recoded, hb_df$nzs_story_2_benign_recoded)

hb$story_3_hostile_attribution <- coalesce(hb_df$zs_story_3_hostile, hb_df$nzs_story_3_hostile)
hb$story_3_benign_attribution_recoded <- coalesce(hb_df$zs_story_3_benign_recoded, hb_df$nzs_story_3_benign_recoded)

hb$story_4_hostile_attribution <- coalesce(hb_df$zs_story_4_hostile, hb_df$nzs_story_4_hostile)
hb$story_4_benign_attribution_recoded <- coalesce(hb_df$zs_story_4_benign_recoded, hb_df$nzs_story_4_benign_recoded)

hostile_attributions_df <- select(hb, contains("attribution"))


#Composite Index
hb$hostile_bias_mean <- rowMeans(hostile_attributions_df)
hb_omega <- psych::omega(hostile_attributions_df)

hb_omega$omega.tot

zs_retaliation_df <- select(hb, contains("retalia") & starts_with("zs_"))
omega_retaliation <- psych::omega(zs_retaliation_df, na.rm = T)

omega_retaliation$omega.tot

nzs_retaliation_df <- select(hb, contains("retalia") & starts_with("nzs_"))
omega_retaliation <- psych::omega(nzs_retaliation_df, na.rm = T)

omega_retaliation$omega.tot

#combining matching items from the conditions 
hb$story_1_retaliation <- coalesce(hb$zs_story_1_retaliate, hb$nzs_story_1_retaliat) 
hb$story_2_retaliation <- coalesce(hb$zs_story_2_retaliate, hb$nzs_story_2_retaliat) 
hb$story_3_retaliation <- coalesce(hb$zs_story_3_retaliate, hb$nzs_story_3_retaliat) 
hb$story_4_retaliation <- coalesce(hb$zs_story_4_retaliate, hb$nzs_story_4_retaliat) 

retaliation_df <- select(hb, contains("retaliation"), -contains("mean"))

ret_omega <- psych::omega(retaliation_df)

ret_omega$omega.tot

hb$retaliate_mean <- rowMeans(retaliation_df, na.rm = T)

summary_stats <- hb %>%
  group_by(condition) %>%
  summarise(mean_retaliate = mean(retaliate_mean, na.rm = TRUE),
            sd_retaliate = sd(retaliate_mean, na.rm = TRUE),
            se_retaliate = sd(retaliate_mean, na.rm = TRUE) / sqrt(n()),
            mean_hostile_bias = mean(hostile_bias_mean, na.rm = TRUE),
            sd_hostile_bias = sd(hostile_bias_mean, na.rm = TRUE),
            se_hostile_bias = sd(hostile_bias_mean, na.rm = TRUE) / sqrt(n()))

print(summary_stats)

# Conduct the t-test
t_test <- t.test(hostile_bias_mean ~ condition, data = hb)
t_test_2 <- t.test(retaliate_mean ~ condition, data = hb)

# Extract the t-value, degrees of freedom, and p-value from the t-test results
t_value <- t_test$statistic
df <- t_test$parameter
p_value <- t_test$p.value

# Summarize Results
t_test_results <- hb %>%
  group_by(condition) %>%
  summarise(
    mean_hostile_bias = mean(hostile_bias_mean),
    sd_hostile_bias = sd(hostile_bias_mean),
    se_hostile_bias = sd(hostile_bias_mean) / sqrt(n())
  ) %>%
  ungroup() %>%
  mutate(condition = as.factor(condition))


# Print the t-test results, t-value, degrees of freedom, and p-value
print(t_test_results)

cat("\n")

cat("T-value: ", t_value, "\n")

cat("Degrees of Freedom: ", df, "\n")

cat("P-value: ", p_value, "\n")

cohen.d(hb$hostile_bias_mean, hb$condition)

cohen.d(hb$retaliate_mean, hb$condition)

cohen.d(hb$zsm_mean, hb$condition)

#Creating separate dataframe for non-zero-sum condition
non_zs_condition_df <- filter(hb, hb$condition =="non_zero_sum")
nrow(non_zs_condition_df)

zs_condition_df <- filter(hb, hb$condition =="zero_sum")
nrow(zs_condition_df)

# Main Hypothesis Test
test <- lm(hb$hostile_bias_mean ~  hb$zsm_mean + hb$condition)
summary(test)

#Standardized
test <- lm(scale(hb$hostile_bias_mean) ~  scale(hb$zsm_mean) + as.factor(hb$condition))
summary(test)

# Examining Interaction
test <- lm(hb$hostile_bias_mean ~ hb$condition * hb$zsm_mean)
summary(test)

ggplot(hb, aes(hb$zsm_mean, hb$hostile_bias_mean, color = hb$condition)) + geom_smooth(method = lm)

# Interaction Standardized
test <- lm(scale(hb$hostile_bias_mean) ~ hb$condition * scale(hb$zsm_mean))
summary(test)

apa.reg.table(test)

# Non-Zero-Sum Condition Only Estimates
test <- lm(scale(hostile_bias_mean) ~  scale(zsm_mean), data = non_zs_condition_df)
summary(test)

ggplot(hb, aes(hb$zsm_mean, hb$retaliate_mean, color = hb$condition)) + geom_smooth(method = lm)

ggplot(hb, aes(hb$zsm_mean, hb$zs_beliefs_mean, color = hb$condition)) + geom_smooth(method = lm)

ggplot(hb, aes(hb$zsm_mean, hb$hostile_bias_mean, color = hb$condition)) + geom_smooth(method = lm)

# Main Hypothesis test: unstandardized estimates
test <- lm(hb$retaliate_mean ~ hb$zsm_mean + hb$condition)
summary(test)

# Main Hypothesis test: standardized estimates
test <- lm(scale(hb$retaliate_mean) ~ scale(hb$zsm_mean))
summary(test)

test <- lm(scale(hb$retaliate_mean) ~ as.factor(hb$condition) + scale(hb$zsm_mean))
summary(test)

# Perform the t-test
t_test_results <- hb %>%
  group_by(condition) %>%
  summarise(
    mean_retaliation = mean(retaliate_mean),
    sd_retaliate_ = sd(retaliate_mean),
    se_retaliate = sd(retaliate_mean) / sqrt(n())
  ) %>%
  ungroup() %>%
  mutate(condition = as.factor(condition))


# Conduct the t-test
t_test <- t.test(retaliate_mean ~ condition, data = hb)

# Extract the t-value, degrees of freedom, and p-value from the t-test results
t_value <- t_test$statistic
df <- t_test$parameter
p_value <- t_test$p.value

# Print the t-test results, t-value, degrees of freedom, and p-value
print(t_test_results)

cat("\n")

cat("T-value: ", t_value, "\n")

cat("Degrees of Freedom: ", df, "\n")

cat("P-value: ", p_value, "\n")

#Unstandardized
test_1 <- lm(hb$retaliate_mean ~ hb$condition * hb$zsm_mean)
summary(test_1)

# Standardized
# Create dummy variables for the categorical variable "condition"
condition_dummies <- model.matrix(~ hb$condition - 1)

# Fit the linear regression model using the dummy variables and the interaction term
test <- lm(hb$retaliate_mean ~ condition_dummies * hb$zsm_mean)

summary(test)

# Extract the coefficient estimates from the model
coefficients <- coef(test)

# Calculate the standard deviation of the predictor variable
sd_zsm_mean <- sd(hb$zsm_mean)

# Calculate the standardized beta coefficients
standardized_coefficients <- coefficients / c(sd_zsm_mean, sd_zsm_mean)


#Standardized
hb$condition_binary <- if_else(hb$condition =="non_zero_sum", 0,1)

test_2 <- lm(scale(hb$retaliate_mean) ~ hb$condition * scale(hb$zsm_mean))
summary(test_2)

ggplot(hb, aes(hb$zsm_mean, hb$retaliate_mean, color = condition)) +geom_smooth()

cohen.d(hb$retaliate_mean, hb$condition)

test_1 <- lm(scale(non_zs_condition_df$zs_beliefs_mean) ~ scale(non_zs_condition_df$zsm_mean))
summary(test_1)

test_1 <- lm(scale(zs_condition_df$zsm_mean) ~ scale(zs_condition_df$zs_beliefs_mean))
summary(test_1)

test_2a <- lm(scale(hb$zs_beliefs_mean) ~ scale(hb$zsm_mean) + hb$condition)
test_2 <- lm(hb$zs_beliefs_mean ~ hb$zsm_mean * hb$condition)
#unstandardized estimates

summary(test_2a)

test_2b <- lm(scale(hb$zs_beliefs_mean) ~  hb$condition_binary + scale(hb$zsm_mean) ) #standardized estimates

summary(test_2b)

low_zsm_threshold <- mean(hb$zsm_mean) - (1 * sd(hb$zsm_mean))
high_zsm_threshold <- mean(hb$zsm_mean) + (1 * sd(hb$zsm_mean))


hb$zsm_binary <- "Middle"
hb$zsm_binary <- if_else(hb$zsm_mean < low_zsm_threshold, "Low ZSM", hb$zsm_binary)
hb$zsm_binary <- if_else(hb$zsm_mean > high_zsm_threshold, "High ZSM", hb$zsm_binary)

hb_dichotomized <- filter(hb, !hb$zsm_binary == "Middle")
hb_high_zsm <- filter(hb, hb$zsm_binary == "High ZSM")
hb_low_zsm <- filter(hb, hb$zsm_binary == "Low ZSM")

nrow(hb_high_zsm)

nrow(hb_low_zsm)

psych::cohen.d(hb_high_zsm$zs_beliefs_mean, hb_high_zsm$condition)

psych::cohen.d(hb_low_zsm$zs_beliefs_mean, hb_low_zsm$condition)

test <- lm(scale(hb$zsm_mean) ~ hb$condition * hb$zs_beliefs_mean)
summary(test)

ggplot(hb, aes(hb$zsm_mean, hb$zs_beliefs_mean, color = condition)) + geom_smooth(method = lm)

test <- lm(hb$retaliate_mean ~ hb$condition)
summary(test)

test <- lm(hb$retaliate_mean ~ hb$condition * hb$zs_beliefs_mean)
summary(test)

test <- lm(hb$retaliate_mean ~ hb$hostile_bias_mean)
summary(test)

test <- lm(scale(hb$retaliate_mean) ~ hb$condition * scale(hb$zsm_mean))
summary(test)

test <- lm(hb$retaliate_mean ~ hb$hostile_bias_mean + hb$condition)
summary(test)

test <- lm(hb$retaliate_mean ~ hb$hostile_bias_mean + hb$condition + hb$zsm_mean)
summary(test)

ggplot(hb, aes(hb$zsm_mean, hb$retaliate_mean, color = condition)) + geom_smooth(method = lm)

ggplot(hb, aes(hb$hostile_bias_mean, hb$retaliate_mean, color = condition)) + geom_smooth(method = lm)

ggplot(hb, aes(hb$zs_beliefs_mean, hb$retaliate_mean, color = condition)) + geom_smooth(method = lm)

ggplot(hb, aes(hb$zsm_mean, hb$zs_beliefs_mean, color = condition)) + geom_smooth(method = lm)

cor.test(hb$zsm_mean, hb$zs_beliefs_mean)

cor.test(zs_condition_df$zsm_mean, zs_condition_df$zs_beliefs_mean)

cor.test(non_zs_condition_df$zsm_mean, non_zs_condition_df$zs_beliefs_mean)

ggplot(hb, aes(hb$zsm_mean, hb$zs_beliefs_mean, color = condition)) + geom_jitter() +geom_smooth(method = lm) + theme_classic() + xlab("Zero-Sum Mindset") + ylab("Situational Zero-Sum Beliefs")

library(ggplot2)

# We use a single call to 'geom_smooth' and specify linetype and color in the 'aes' function.
ggplot(hb, aes(x = zsm_mean, y = zs_beliefs_mean)) + 
  geom_jitter(aes(color = condition), size = 1, alpha = 0.5) +  # Adjust size and alpha as needed
  geom_smooth(
    method = lm, aes(linetype = condition, color = condition), 
    se = TRUE, 
    show.legend = TRUE
  ) +
  scale_color_manual(
    values = c("red1", "darkgray"),
    labels = c("Zero-Sum Condition", "Non-Zero-Sum Condition"),
    name = "Condition"
  ) +
  scale_linetype_manual(
    values = c("solid", "dotted"),
    labels = c("Non-Zero-Sum Condition", "Zero-Sum Condition"),
    name = "Condition"
  ) +
  theme_classic() +
  xlab("Zero-Sum Mindset") +
  ylab("Situational Zero-Sum Beliefs")

ggplot(hb, aes(x = zsm_mean, y = hostile_bias_mean))  +  # Adjust size and alpha as needed
  geom_smooth(
    method = lm, aes(linetype = condition, color = condition), 
    se = TRUE, 
    show.legend = TRUE
  )  +
  scale_linetype_manual(
    values = c("solid", "dotted"),
    labels = c("Non-Zero-Sum Condition", "Zero-Sum Condition"),
    name = "Condition"
  ) +
  theme_classic() +
  xlab("Zero-Sum Mindset") +
  ylab("Situational Zero-Sum Beliefs") +
  scale_color_manual(
    values = c( "red2", "darkgray"),
    labels = c("Zero-Sum Condition", "Non-Zero-Sum Condition"),
    name = "Condition"
  )

ggplot(hb, aes(x = zsm_mean, y = hostile_bias_mean))  +  # Adjust size and alpha as needed
  geom_smooth(
    method = lm, aes(linetype = condition, color = condition), 
    se = TRUE, 
    show.legend = TRUE
  )  +
  scale_linetype_manual(
    values = c("solid", "dotted"),
    labels = c("Non-Zero-Sum Condition", "Zero-Sum Condition"),
    name = "Condition"
  ) +
  theme_classic() +
  xlab("Zero-Sum Mindset") +
  ylab("Hostile Attributions") +
  scale_color_manual(
    values = c( "red2", "darkgray"),
    labels = c("Zero-Sum Condition", "Non-Zero-Sum Condition"),
    name = "Condition"
  )

ggplot(hb, aes(x = zsm_mean, y = zs_beliefs_mean))  +  # Adjust size and alpha as needed
  geom_smooth(
    method = lm, aes(linetype = condition, color = condition), 
    se = TRUE, 
    show.legend = TRUE
  )  +
  scale_linetype_manual(
    values = c("solid", "dotted"),
    labels = c("Non-Zero-Sum Condition", "Zero-Sum Condition"),
    name = "Condition"
  ) +
  theme_classic() +
  xlab("Zero-Sum Mindset") +
  ylab("Situational Zero-Sum Beliefs") +
  scale_color_manual(
    values = c( "red2", "darkgray"),
    labels = c("Zero-Sum Condition", "Non-Zero-Sum Condition"),
    name = "Condition"
  )