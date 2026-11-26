library(here)
library(readr)
library(psych)
library(tidyverse)
library(apaTables)

cv <- read_csv(here("data", "s2.csv"))

library(psych)
t2 <- filter(cv, !is.na(cv$age_T2))
t1_only <- filter(cv, is.na(cv$age_T2))
nrow(t1_only) + nrow(t2) == nrow(cv)

t.test(t1_only$income_T1, t2$income_T1) # no differences in income

t.test(t1_only$education_T1, t2$education_T1) # higher education

t.test(t1_only$age, t2$age) # older people more likely to complete both timepoints

t.test(t1_only$`Socioeconomic Status`, t2$`Socioeconomic Status`)

# Descriptives
describe(cv$scarcity_means_cooperation_mean_T2)

hist(cv$scarcity_means_cooperation_mean_T2)

# Plot Relationship

ggplot(cv, aes(zsm_mean_T1, scarcity_means_cooperation_mean_T2)) + geom_smooth()

# In General

# Unstandardized
test <- lm(scale(cv$scarcity_means_cooperation_mean_T2) ~ scale(cv$zsm_mean_T1))
summary(test)

test <- lm(cv$scarcity_means_cooperation_mean_T2 ~ cv$zsm_mean_T1 + cv$age_T2 + cv$education_T2 + cv$income_T2 +cv$sex_T2  + cv$race)
summary(test)

# Standardized
test <- lm(scale(cv$scarcity_means_cooperation_mean_T2) ~ scale(cv$zsm_mean_T1) + scale(cv$age_T2) + cv$sex_T2  + scale(cv$education_T2) + scale(cv$income_T2) + cv$political_orientation)
summary(test)

# Standardized
test <- lm(scale(cv$scarcity_means_cooperation_mean_T2) ~ scale(cv$zsm_mean_T1) + scale(cv$age_T2) + cv$sex_T2 + cv$race + scale(cv$education_T2) + scale(cv$income_T2) + cv$political_orientation + cv$unemployed)

summary(test)

# During this Pandemic

test <- lm(scale(cv$strategy_statement_18_T2) ~ scale(cv$zsm_mean_T1)) # Simple
summary(test)

# Standardized
test <- lm(scale(cv$strategy_statement_18_T2) ~ scale(cv$zsm_mean_T1) + scale(cv$age_T2) + cv$sex_T2  + scale(cv$education_T2) + scale(cv$income_T2) + cv$political_orientation)
summary(test)

# With all controls

test <- lm(scale(cv$strategy_statement_18_T2) ~ scale(cv$zsm_mean_T1) + scale(cv$age_T2) + cv$sex_T2 + cv$race + scale(cv$education_T2) + scale(cv$income_T2) + cv$political_orientation + cv$unemployed)
summary(test)

# ZSM more imporant than age

test <- lm(scale(cv$compliance_importance_mean_T2) ~ scale(cv$zsm_mean_T1)) # Simple
summary(test)

# Standardized
test <- lm(scale(cv$compliance_importance_mean_T2) ~ scale(cv$zsm_mean_T1) + scale(cv$age_T2) + cv$sex_T2  + scale(cv$education_T2) + scale(cv$income_T2) + cv$political_orientation)
summary(test)

# With controls

test <- lm(scale(cv$compliance_importance_mean_T2) ~ scale(cv$zsm_mean_T1) + scale(cv$age_T2) + cv$sex_T2 + cv$race + scale(cv$education_T2) + scale(cv$income_T2) + cv$political_orientation + cv$unemployed)
summary(test)

test <- lm(scale(cv$compliance_importance_mean_T2) ~ scale(cv$zsm_mean_T1))
summary(test)

test <- lm(cv$compliance_importance_mean_T2 ~ cv$zsm_mean_T1 + cv$political_orientation)
summary(test)

test <- lm(scale(cv$compliance_importance_mean_T2) ~ scale(cv$zsm_mean_T1)  + scale(cv$age_T2) + cv$political_orientation + scale(cv$income_T2) + scale(cv$education_T2) + cv$sex_T2)
summary(test)

# ZSM more important than age

# Describe
summary(cv$shelter_T2) 

cv$shelter_T2

#about 80% of people cooperating with sheltering recommendations

# Identifying potential confounds to add as covariates


test <- glm(cv$shelter_T2 ~ cv$age  + cv$sex_T2 + cv$income_T1 + cv$race + cv$education_T1 + cv$unemployed + cv$political_orientation + cv$household_number_T2, family = binomial(link = "logit"))  # Age and political orientation appear most meaningful as demographic predictors of sheltering
summary(test) # AIC: 320.84

exp(test$coefficients)

test <- glm(cv$shelter_T2 ~ cv$zsm_mean_T1 + cv$age  + cv$sex + cv$income_T1 + cv$education_T1 + cv$unemployed + cv$political_orientation + cv$race, family = binomial(link = "logit"))
summary(test) # AIC: 314.32 -- Delta reduction = 6.52 by adding zero-sum mindset parameter 

exp(test$coefficients)

test <- glm(cv$shelter_T2 ~ cv$zsm_mean_T1)
summary(test)

#
test <- glm(cv$shelter_T2 ~ cv$zsm_mean_T1 + cv$political_orientation, family = binomial(link = "logit"))
summary(test)

test <- glm(cv$shelter_T2 ~ cv$zsm_mean_T1 + cv$age + cv$political_orientation, family = binomial(link = "logit"))
summary(test)

exp(test$coefficients)

describe(cv$compliance_social_d_T2)

hist(cv$compliance_social_d_T2)

#Quasi-Poisson Models for count data and to address dispersion

#Examining possible confounders
test <- glm(cv$compliance_social_d_T2 ~ cv$age  + cv$race + cv$sex + cv$income_T2 + cv$education_T2 + cv$unemployed + cv$political_orientation, family = quasipoisson()) 
summary(test)

# Adding Zero-Sum Mindset
test <- glm(cv$compliance_social_d_T2 ~ cv$zsm_mean_T1 + cv$age + cv$sex + cv$race + cv$income_T2 + cv$education_T2  + cv$unemployed + cv$political_orientation, family = quasipoisson()) 
summary(test)

exp(test$coefficients)

test <- glm(cv$compliance_social_d_T2 ~ cv$zsm_mean_T1, family = quasipoisson()) # stronger with controls that without -- suggesting possible suppression effects
summary(test)

test <- glm(cv$compliance_social_d_T2 ~ cv$zsm_mean_T1 + cv$political_orientation, family = quasipoisson())
summary(test) #appears suppressed by political orientation, education, and age and race but not particularly by sex or income

ggplot(cv, aes(cv$zsm_mean_T1, cv$compliance_social_d_T2)) +geom_smooth(method ='lm' ) + ylab("Violations of Social Distancing") + xlab("Zero-Sum Mindset")

describe(cv$compliance_social_d_T2)

hist(cv$compliance_social_d_T2)

library(here)
library(readr)
library(tidyverse)
library(psych)

# Loading Data


bl1 <- read_csv(here("data", "s10.csv"))
bl2 <- read_csv(here("data", "s11.csv"))

test <- lm(scale(bl1$scarcity_cooperation_mean) ~ scale(bl1$zsm_mean))
summary(test)

test <- lm(scale(bl1$scarcity_cooperation_mean) ~ scale(bl1$zsm_mean) +  scale(bl1$age) + scale(bl1$income) + scale(bl1$education)  + bl1$sex )
summary(test)

test <- lm(scale(bl2$scarcity_cooperation_mean) ~ scale(bl2$zsm_mean))
summary(test)

test <- lm(scale(bl2$scarcity_cooperation_mean) ~ scale(bl2$zsm_mean) +  scale(bl2$age) + scale(bl2$income) + scale(bl2$education)  + bl2$sex)
summary(test)

cor.test(bl1$scarcity_coop, bl1$scarcity_coop_Recode)

(.17*2)/(1+.17)

cor.test(bl2$scarcity_coop, bl2$scarcity_coop_Recode)

(.45*2)/(1+.45)

cor.test(bl1$ph_compliance_2, bl1$ph_compli_1_Recoded)

(.56*2)/1.56

cor.test(bl2$ph_compliance_2, bl2$ph_compli_1_Recoded)

.66*2/1.66

# Pilots
test <- lm(scale(bl1$strategy_slider_18) ~ scale(bl1$zsm_mean))
summary(test)

test <- lm(scale(bl1$strategy_slider_18) ~ scale(bl1$zsm_mean) + scale(bl1$income) + scale(bl1$education) + scale(bl1$age) + bl1$sex)
summary(test)

#ZSM Stronger than Age

# City Survey
test <- lm(scale(bl2$strategy_slider_18) ~ scale(bl2$zsm_mean))
summary(test)

test <- lm(scale(bl2$strategy_slider_18) ~ scale(bl2$zsm_mean) + scale(bl2$age) + bl2$income + bl2$education  + bl2$sex)
summary(test)

# ZSM Stronger Than Age

test <- lm(scale(bl1$public_health_compliance_mean) ~ scale(bl1$zsm_mean))
summary(test)

test <- lm(scale(bl1$public_health_compliance_mean) ~ scale(bl1$zsm_mean) +  scale(bl1$age) + scale(bl1$income) + scale(bl1$education)  + bl1$sex)
summary(test)

#ZSM Stronger than Age

test <- lm(scale(bl2$public_health_compliance_mean) ~ scale(bl2$zsm_mean))
summary(test)

test <- lm(scale(bl2$public_health_compliance_mean) ~ scale(bl2$zsm_mean) + scale(bl2$income) + scale(bl2$education) + scale(bl2$age) + bl2$sex)
summary(test)

# ZSM stronger than age

# Simple Test
test <- glm(bl1$vaccine_binary ~ bl1$zsm_mean, family = binomial(link = "logit"))
summary(test)

exp(test$coefficients)

exp(confint(test))

# Examining potential demographic confounds/covariates
test <- glm(bl1$vaccine_binary ~ bl1$age + bl1$sex  + bl1$education + bl1$income , family = binomial(link = "logit")) 
summary(test) 

exp(test$coefficients)

exp(confint(test))

# Robust Test
test <- glm(bl1$vaccine_binary ~ bl1$zsm_mean + bl1$age + bl1$sex + bl1$education + bl1$income , family = binomial(link = "logit")) 
summary(test) 

exp(test$coefficients)

exp(confint(test))

summary(as.factor(bl2$vaccine_binary)) # no = 171, yes = 1041, NA = 154

bl2$vaccine_binary <- if_else(bl2$vaccine_binary == "yes", 1,0)
summary(as.factor(bl2$vaccine_binary))

# Simple Test

bl2$vaccine_binary

test <- glm(bl2$vaccine_binary ~ bl2$zsm_mean, family = binomial(link = "logit"))
summary(test)

exp(test$coefficients)

exp(confint(test))

# Examining potential demographic confounds/covariates
test <- glm(bl2$vaccine_binary ~ bl2$age + bl2$sex + bl2$education + bl2$income , family = binomial(link = "logit")) 
summary(test) 

exp(test$coefficients)

exp(confint(test))

# Robust Test
test <- glm(bl2$vaccine_binary ~ bl2$zsm_mean + bl2$age + bl2$sex + bl2$education + bl2$income , family = binomial(link = "logit")) 
summary(test) 

exp(test$coefficients)

exp(confint(test))

test <- glm(bl2$vaccine_binary ~ bl2$zsm_mean + bl2$age + bl2$sex + bl2$education + bl2$income, family = binomial(link = "logit")) 
summary(test) 