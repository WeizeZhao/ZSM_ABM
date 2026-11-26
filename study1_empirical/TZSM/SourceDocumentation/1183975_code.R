library(here)
library(tidyverse)
library(psych)
library(readr)
library(stats)
library(dplyr)
library(stargazer)
library(apaTables)
library(car)

s3 <- read_csv(here("data", "s3.csv")) 
s6 <- read_csv(here("data", "s6.csv"))
s8 <- read_csv(here("data", "s8.csv"))
s9 <- read_csv(here("data", "s9.csv"))
s13 <- read_csv(here("data", "s13.csv"))

cor.test(s3$zsm_mean, s3$zs_beliefs_US_politics_mean)

cor.test(s8$zsm_mean, s8$zs_beliefs_India_Pakistan_mean) # India

cor.test(s9$zsm_mean, s9$zs_beliefs_India_Pakistan_mean) # Pakistan

# Creating dataframe with zero-sum beliefs
zs_df <- select(s6, starts_with("zs_"), -contains("mean"))
colnames(zs_df)

psych::omega(zs_df, nfactors = 1)

zs_means <- select(s6, zsm_mean, starts_with("zs_") & contains("mean") )

colnames(zs_means)

psych::omega(zs_means, nfactors = 1)

# Zero-Order Correlations between Zero-sum mindset and specific zero-sum beliefs
apaTables::apa.cor.table(zs_means)

s6$participant_id <- 1:nrow(s6)
zs_means <- select(s6,  starts_with("zs_" ) & contains("mean"), participant_id)

zs_means <- filter(zs_means, complete.cases(zs_means))
# Load the necessary package
library(tidyverse)

# Reshape the data using pivot_longer()
reshaped_data <- zs_means %>%
  pivot_longer(cols = starts_with("zs_"),
               names_to = "belief_domain",
               values_to = "score")

# Print the reshaped data
print(reshaped_data)

# Load the necessary package
library(ez)

# Perform repeated measures ANOVA using ezANOVA()
anova_result <- ezANOVA(data = reshaped_data, dv = score,
                        wid = participant_id, within = belief_domain, detailed = TRUE)

# Print the ANOVA table
print(anova_result)

# Perform repeated measures ANOVA using ezANOVA()
anova_result <- ezANOVA(data = reshaped_data, dv = score,
                        wid = participant_id, within = belief_domain, detailed = TRUE)

# Print the ANOVA table
print(anova_result)

# The corrected p-values obtained from these corrections are both less than the chosen significance level (p < 0.05), indicating a significant effect of belief_domain on the scores even after accounting for the violation of sphericity.

# The results suggest that there are significant differences in scores across the belief domains within participants, regardless of the specific correction method used.

# As composite -- describing variance explained
domain_specific_zs_beliefs_df <- select(s6, zs_empathy_mean, zs_jobs_mean, zs_respect_mean, zs_status_mean)
s6$domain_specific_zsbeliefs_mean <- rowMeans(domain_specific_zs_beliefs_df)


# Model Comparison

#Filtering out missing values for model comparison
s6_complete <- s6 %>%
  filter(complete.cases(select(., sex, income, education, age, political_lean, race, zsm_mean, A, O, C, N, E, domain_specific_zsbeliefs_mean, p_abundant)))

nrow(s6)

nrow(s6_complete)

# Simple Model

test_1 <- lm(scale(domain_specific_zsbeliefs_mean) ~ scale(zsm_mean), data = s6_complete)
summary(test_1)

# Full Model 
test_2 <- lm(scale(domain_specific_zsbeliefs_mean) ~ scale(zsm_mean) + scale(p_abundant) + scale(p_changing) + scale(p_cooperative) + scale(p_harmless) + scale(p_hierarchical) + scale(p_improvable) + scale(A) + scale(O) + scale(C) + scale(E) + scale(N) + scale(income) + scale(age) + scale(education) + as.factor(race) + as.factor(sex) + as.factor(political_lean), data = s6_complete)

summary(test_2)

# Full Model Sans Zero-Sum Mindset
test_2b <- lm(scale(domain_specific_zsbeliefs_mean) ~  scale(p_abundant) + scale(p_changing) + scale(p_cooperative) + scale(p_harmless) + scale(p_hierarchical) + scale(p_improvable) + scale(A) + scale(O) + scale(C) + scale(E) + scale(N) + scale(income) + scale(age) + scale(education) + as.factor(race) + as.factor(sex) + as.factor(political_lean), data = s6_complete)
summary(test_2b)

# Full Model Reversed sans domain-specific beliefs

test_2_r <- lm(scale(zsm_mean) ~ scale(domain_specific_zsbeliefs_mean) + scale(p_abundant) + scale(p_changing) + scale(p_cooperative) + scale(p_harmless) + scale(p_hierarchical) + scale(p_improvable) + scale(A) + scale(O) + scale(C) + scale(E) + scale(N) + scale(income) + scale(age) + scale(education) + as.factor(race) + as.factor(sex) + as.factor(political_lean), data = s6_complete)

summary(test_2_r)

# Compute VIF for each predictor
vif_values <- car::vif(test_2)

# Check if any VIF values are greater than 10
high_vif <- which(vif_values > 10)

# Generate a message based on the results
if(length(high_vif) == 0) {
  message <- "Based on the Variance Inflation Factor (VIF) values, there is no indication of problematic multicollinearity in the model."
} else {
  problematic_vars <- names(vif_values)[high_vif]
  message <- paste("Based on the Variance Inflation Factor (VIF) values, there is an indication of problematic multicollinearity for the following variables:", 
                   paste(problematic_vars, collapse = ", "), ". Consider examining the relationships among these variables or potentially revising the model.")
}

# Print the message
print(message)

# Regression Tables
#table <-apaTables::apa.reg.table(test_1, test_2, filename = "Study4_H4a_reg_table2.doc")

# Creating dataframe with zero-sum beliefs
zs_df <- select(s6, starts_with("zs_"), -contains("mean"))
colnames(zs_df)

psych::alpha(zs_df)

zs_means <- select(s6, zsm_mean, starts_with("zs_" ) & contains("mean") )

colnames(zs_means)

# Zero-Order Correlations between Zero-sum mindset and specific zero-sum beliefs
apaTables::apa.cor.table(zs_means)

s13$participant_id <- 1:nrow(s13)

zs_means <- select(s13, starts_with("zsb_" ) & !contains("econ"), participant_id)

zs_means <- filter(zs_means, complete.cases(zs_means))


# Reshape the data using pivot_longer()
reshaped_data <- zs_means %>%
  pivot_longer(cols = starts_with("zsb_"),
               names_to = "belief_domain",
               values_to = "score")

# Print the reshaped data
print(reshaped_data)

# Load the necessary package
library(ez)

# Perform repeated measures ANOVA using ezANOVA()
anova_result <- ezANOVA(data = reshaped_data, dv = score,
                        wid = participant_id, within = belief_domain, detailed = TRUE)

# Print the ANOVA table
print(anova_result)

# Perform repeated measures ANOVA using ezANOVA()
anova_result <- ezANOVA(data = reshaped_data, dv = score,
                        wid = participant_id, within = belief_domain, detailed = TRUE)

# Print the ANOVA table
print(anova_result)

# The corrected p-values obtained from these corrections are both less than the chosen significance level (p < 0.05), indicating a significant effect of belief_domain on the scores even after accounting for the violation of sphericity.

# The results suggest that there are significant differences in scores across the belief domains within participants, regardless of the specific correction method used.

# As composite -- describing variance explained
domain_specific_zs_beliefs_df <- select(s13, starts_with("zsb") & !contains("econ"))


s13$domain_specific_zsbeliefs_mean <- rowMeans(domain_specific_zs_beliefs_df)

psych::alpha(domain_specific_zs_beliefs_df)

psych::omega(domain_specific_zs_beliefs_df, nfactors = 1)

# Model Comparison

#Filtering out missing values for model comparison
s13_complete <- s13 %>%
  filter(complete.cases(select(., sex, income, education, age, political_lean, race, zsm_mean, A, O, C, N, E, domain_specific_zsbeliefs_mean)))

nrow(s13)

nrow(s13_complete)

s13_complete$sex <- if_else(s13_complete$sex == 1, "Male", "Female")

s13_complete$sex <- as.factor(s13_complete$sex)

levels(s13_complete$sex)

# Simple Model
test_1a <- lm(scale(domain_specific_zsbeliefs_mean) ~ scale(zsm_mean), data = s13_complete)
summary(test_1a)

summary(test_1a)

apa.reg.table(test_1a)

# Simple Model - Weighted Regression (For Nationally Representative Sample)
test_1b <- lm(scale(domain_specific_zsbeliefs_mean) ~ scale(zsm_mean), weights = weight, data = s13_complete)
summary(test_1b)

# Full Model 
test_2a <- lm(scale(domain_specific_zsbeliefs_mean) ~ scale(zsm_mean) + scale(A) + scale(O) + scale(C) + scale(E) + scale(N) + scale(income) + scale(age) + scale(education) + as.factor(race) + as.factor(sex) + as.factor(political_lean), data = s13_complete)
summary(test_2a)

# Full Model Weighted Regression
test_2b <- lm(scale(domain_specific_zsbeliefs_mean) ~ scale(zsm_mean) + scale(A) + scale(O) + scale(C) + scale(E) + scale(N) + scale(income) + scale(age) + scale(education) + as.factor(sex) + as.factor(race),weights = weight, data = s13_complete)
summary(test_2b)

#apa.reg.table(test_2b, filename = "Sample N - Domain-Specific Zero-Sum Beliefs.doc")

# Comparing with BFI only

test_2c <- lm(scale(domain_specific_zsbeliefs_mean) ~ scale(zsm_mean) + scale(A) + scale(O) + scale(C) + scale(E) + scale(N), data = s13_complete)
summary(test_2c)

test_2d <- lm(scale(domain_specific_zsbeliefs_mean) ~ scale(A) + scale(O) + scale(C) + scale(E) + scale(N), data = s13_complete)
summary(test_2d)

apa.reg.table(test_2d, test_2c)

test_2d <- lm(scale(zsm_mean) ~  scale(A) + scale(O) + scale(C) + scale(E) + scale(N), data = s13_complete)
summary(test_2d)

levels(s13_complete$sex)

# Simple Model - Weighted Regression (For Nationally Representative Sample)
test_1b <- lm(scale(domain_specific_zsbeliefs_mean) ~ scale(zsm_mean), weights = weight, data = s13_complete)
summary(test_1b)

# Comparing ZSM and Econ Domain 
test_3a <- lm(scale(domain_specific_zsbeliefs_mean) ~  econ_zsb_mean, weights = weight, data = s13_complete)
summary(test_3a)

test_3b <- lm(scale(domain_specific_zsbeliefs_mean) ~  zsm_mean + econ_zsb_mean, weights = weight, data = s13_complete)
summary(test_3b) 

apa.reg.table(test_3b)

# Compute VIF for each predictor
vif_values <- car::vif(test_3b)

# Check if any VIF values are greater than 10
high_vif <- which(vif_values > 10)

# Generate a message based on the results
if(length(high_vif) == 0) {
  message <- "Based on the Variance Inflation Factor (VIF) values, there is no indication of problematic multicollinearity in the model."
} else {
  problematic_vars <- names(vif_values)[high_vif]
  message <- paste("Based on the Variance Inflation Factor (VIF) values, there is an indication of problematic multicollinearity for the following variables:", 
                   paste(problematic_vars, collapse = ", "), ". Consider examining the relationships among these variables or potentially revising the model.")
}

# Print the message
print(message)

# Regression Tables

#table <-apaTables::apa.reg.table(test_1, test_2, filename = "Study4_H4a_reg_table_X.doc")

# Renaming and Scaling for Table Output

s3$Openness <- scale(s3$O_mean)
s3$Conscientiousness <- scale(s3$C_mean)
s3$Extraversion <- scale(s3$E_mean)
s3$Agreeableness <- scale(s3$A_mean)
s3$Neuroticism <- scale(s3$N_mean)

s3$`Need for Cognitive Closure` <- scale(s3$nfc_mean)
s3$`Zero-Sum Mindset` <- scale(s3$zsm_mean)
s3$Education <- scale(s3$education)
s3$Income <- scale(s3$income)
s3$Sex <- as.factor(s3$sex)
s3$Race <- as.factor(s3$race)
s3$`Political Orientation` <- scale(s3$political_orientatio)
s3$zs_beliefs_US_politics_mean <- scale(s3$zs_beliefs_US_politics_mean)



# Note: Missing age data at T1

s3_complete <- s3 %>%
  filter(complete.cases(select(., `Zero-Sum Mindset`, Agreeableness, Openness, Conscientiousness, Extraversion, Neuroticism, `Need for Cognitive Closure`,`Political Orientation`, Sex,  Race, Income, Education)))

nrow(s3)

nrow(s3_complete)

model_1 <- lm(zs_beliefs_US_politics_mean ~ `Zero-Sum Mindset`, data = s3_complete)

model_2 <- lm(zs_beliefs_US_politics_mean ~ `Zero-Sum Mindset`+ Agreeableness+ Openness+ Conscientiousness+ Extraversion+ Neuroticism+ `Need for Cognitive Closure`+ Race + Sex + Income + Education + `Political Orientation`, data = s3_complete)


#apa.reg.table(model_1, model_2, filename = "Study4_H4b_US_2.doc")

summary(model_1)

summary(model_2)

anova(model_1, model_2)

vif_values <- car::vif(model_2)

# Exclude degrees of freedom from the check
predictors <- names(vif_values)[-1]
vif_values <- vif_values[-1]

# Set the VIF threshold
vif_threshold <- 5

# Check if any predictors have a VIF greater than the threshold
high_vif_predictors <- predictors[vif_values > vif_threshold]

# Print the results
if (length(high_vif_predictors) > 0) {
  message("Multicollinearity detected. Predictors with VIF > ", vif_threshold, ": ", paste(high_vif_predictors, collapse = ", "))
} else {
  message("No significant multicollinearity detected.")
}

describe(s8$zs_beliefs_India_Pakistan)

# Renaming and Scaling for Table Output

s8$Openness <- scale(s8$O_mean)
s8$Conscientiousness <- scale(s8$C_mean)
s8$Extraversion <- scale(s8$E_mean)
s8$Agreeableness <- scale(s8$A_mean)
s8$Neuroticism <- scale(s8$N_mean)

s8$`Need for Cognitive Closure` <- scale(s8$nfc_mean)
s8$`Zero-Sum Mindset` <- scale(s8$zsm_mean)
s8$Age <- scale(s8$age)
s8$Education <- scale(s8$education)
s8$Income <- scale(s8$income)
s8$Sex <- as.factor(s8$sex)


s8_complete <- s8 %>%
  filter(complete.cases(select(., `Zero-Sum Mindset`, Agreeableness, Openness, Conscientiousness, Extraversion, Neuroticism, `Need for Cognitive Closure`, Sex, Age, Income, Education)))

nrow(s8)

nrow(s8_complete)

model_1 <- lm(scale(zs_beliefs_India_Pakistan) ~ `Zero-Sum Mindset`, data = s8_complete)


model_2 <- lm(scale(zs_beliefs_India_Pakistan) ~ `Zero-Sum Mindset`+ Agreeableness+ Openness+ Conscientiousness+ Extraversion+ Neuroticism+ `Need for Cognitive Closure`+ Sex + Age + Income + Education, data = s8_complete)


summary(model_1)

summary(model_2)

anova(model_1, model_2)

#apa.reg.table(model_1, model_2, filename = "h4b_India.doc")
apa.reg.table(model_1, model_2)

## Comparing with BFI only 
model_1 <- lm(scale(zs_beliefs_India_Pakistan) ~ `Zero-Sum Mindset`, data = s8_complete)

model_3 <- lm(scale(zs_beliefs_India_Pakistan) ~ `Zero-Sum Mindset`+ Agreeableness+ Openness+ Conscientiousness+ Extraversion+ Neuroticism, data = s8_complete)

apa.reg.table(model_1, model_3)

summary(model_3)

model_3 <- lm(scale(zs_beliefs_India_Pakistan) ~ `Zero-Sum Mindset`+ Agreeableness+ Openness+ Conscientiousness+ Extraversion+ Neuroticism, data = s8_complete)

model_3 <- lm(scale(zs_beliefs_India_Pakistan) ~ `Zero-Sum Mindset`+ Agreeableness+ Openness+ Conscientiousness+ Extraversion+ Neuroticism + acq_index, data = s8_complete)

summary(model_3)

# Compute VIF for each predictor
vif_values <- car::vif(model_2)

if (any(vif_values > 5)) {
  # Print a message indicating predictors with high VIF
  high_vif_predictors <- names(vif_values[vif_values > 5])
  message("Multicollinearity detected. Predictors with VIF > 5: ", paste(high_vif_predictors, collapse = ", "))
} else {
  message("No significant multicollinearity detected.")
}

describe(s9$zs_beliefs_India_Pakistan_mean)

# Renaming and Scaling for Table Output

s9$Openness <- scale(s9$O_mean)
s9$Conscientiousness <- scale(s9$C_mean)
s9$Extraversion <- scale(s9$E_mean)
s9$Agreeableness <- scale(s9$A_mean)
s9$Neuroticism <- scale(s9$N_mean)

s9$`Need for Cognitive Closure` <- scale(s9$nfc_mean)
s9$`Zero-Sum Mindset` <- scale(s9$zsm_mean)
s9$Age <- scale(s9$age)
s9$Education <- scale(s9$education)
s9$Income <- scale(s9$income)
s9$Sex <- as.factor(s9$sex)


s9_complete <- s9 %>%
  filter(complete.cases(select(., `Zero-Sum Mindset`, Agreeableness, Openness, Conscientiousness, Extraversion, Neuroticism, `Need for Cognitive Closure`, Sex, Age, Income, Education)))

nrow(s9)

nrow(s9_complete)

model_1 <- lm(scale(zs_beliefs_India_Pakistan_mean) ~ `Zero-Sum Mindset`, data = s9_complete)
summary(model_1)

model_2 <- lm(scale(zs_beliefs_India_Pakistan_mean) ~ `Zero-Sum Mindset`+ Agreeableness+ Openness+ Conscientiousness+ Extraversion+ Neuroticism+ `Need for Cognitive Closure`+ Sex + Age + Income+ Education, data = s9_complete)
summary(model_2)

anova(model_1, model_2)

#apa.reg.table(model_1, model_2, filename = "h4b_Pakistan.doc")


## Comparing with BFI only

model_3 <- lm(scale(zs_beliefs_India_Pakistan_mean) ~ `Zero-Sum Mindset`+ Agreeableness + Openness + Conscientiousness + Extraversion + Neuroticism, data = s9_complete)

summary(model_3)

# With acquiescence index

model_4 <- lm(scale(zs_beliefs_India_Pakistan_mean) ~ `Zero-Sum Mindset`+ Agreeableness + Openness + Conscientiousness + Extraversion + Neuroticism + acq_index, data = s9_complete)

summary(model_4)

# Compute VIF for each predictor
vif_values <- car::vif(model_2)

if (any(vif_values > 5)) {
  # Print a message indicating predictors with high VIF
  high_vif_predictors <- names(vif_values[vif_values > 5])
  message("Multicollinearity detected. Predictors with VIF > 5: ", paste(high_vif_predictors, collapse = ", "))
} else {
  message("No significant multicollinearity detected.")
}

#India
s8_corr_table <- select(s8, zsm_mean, O_mean, C_mean, E_mean, A_mean, N_mean)

#apa.cor.table(s8_corr_table, filename = "India - BFI Correlation Table.doc") #Note that this does not partial out acquiescence index


#Pakistan
s9_corr_table <- select(s9, zsm_mean, O_mean, C_mean, E_mean, A_mean, N_mean)

#apa.cor.table(s9_corr_table, filename = "Pakistan - BFI Correlation Table.doc") #Note that this does not partial out acquiescence index