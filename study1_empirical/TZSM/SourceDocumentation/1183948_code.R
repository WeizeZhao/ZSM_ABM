cor.test(h5a$zsm_mean, h5a$cooperation_under_scarcity_mean)

cor_table_df <- select(h5a, zsm_mean, cooperation_under_scarcity_mean, starts_with("p_"), O, C, E, A, N, age, sex, political_lean, income, education, political_lean)

apa.cor.table(cor_table_df)

# Controlling for  demographics
test <- lm(scale(h5a$cooperation_under_scarcity_mean) ~ scale(h5a$zsm_mean) + scale(h5a$age) + scale(h5a$income) + scale(h5a$education) + as.factor(h5a$race) + as.factor(h5a$political_lean))  

summary(test)

# Controlling for primal world beliefs

test <- lm(scale(h5a$cooperation_under_scarcity_mean) ~ scale(h5a$zsm_mean) + scale(h5a$p_changing) + scale(h5a$p_interconnected) + scale(h5a$p_abundant) + scale(h5a$p_hierarchical)  + scale(h5a$p_just) + scale(h5a$p_cooperative) + scale(h5a$p_improvable) + scale(h5a$p_harmless))

summary(test)

# Controlling for BFI
test <- lm(scale(h5a$cooperation_under_scarcity_mean) ~ scale(h5a$zsm_mean) + scale(h5a$O) + scale(h5a$C) + scale(h5a$E)+ scale(h5a$A) + scale(h5a$N))  

summary(test)

# Controlling for primals and BFI and demographics
test <- lm(scale(h5a$cooperation_under_scarcity_mean) ~ scale(h5a$zsm_mean) + scale(h5a$p_changing) + scale(h5a$p_interconnected) + scale(h5a$p_abundant) + scale(h5a$p_hierarchical)  + scale(h5a$p_just) + scale(h5a$p_cooperative) + scale(h5a$p_improvable) + scale(h5a$p_harmless) + scale(h5a$O) + scale(h5a$C) + scale(h5a$E)+ scale(h5a$A) + scale(h5a$N) + scale(h5a$age) + scale(h5a$income) + scale(h5a$education) + as.factor(h5a$race) + as.factor(h5a$political_lean))  

summary(test)

vif_values <- car::vif(test)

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

comp_df <- select(h5b, zsm_mean, starts_with("comp") & ends_with("mean"))

apa.cor.table(comp_df)

# Exploring unique relationships with Zero-Sum Mindset when partialling out shared variance among dimensions

test <- lm(h5b$zsm_mean ~ h5b$comp_anx_mean + h5b$comp_lack_mean + h5b$comp_dev_mean + h5b$comp_hyper_mean)

summary(test)

# Weighted Regression
test <- lm(h5b$zsm_mean ~ h5b$comp_anx_mean + h5b$comp_lack_mean + h5b$comp_dev_mean + h5b$comp_hyper_mean, weights =h5b$weight )

summary(test)

nrow(h5b)

vif_values <- car::vif(test)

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

# ZSM Alone  Weighted Regression
test <- lm(scale(h5b$comp_hyper_mean) ~ scale(h5b$zsm_mean), weights = h5b$weight)

summary(test)

# ZSM + Demographics  Weighted Regression
test <- lm(scale(h5b$comp_hyper_mean) ~ scale(h5b$zsm_mean) + as.factor(h5b$sex) + scale(h5b$age) + scale(h5b$income) + scale(h5b$education) + as.factor(h5b$race), weights = h5b$weight)

# (Demographics + BFI Weighted Regression
test <- lm(scale(h5b$comp_hyper_mean) ~ scale(h5b$zsm_mean) + as.factor(h5b$sex) + scale(h5b$age) + scale(h5b$income) + scale(h5b$education) + as.factor(h5b$race) + scale(h5b$A) + scale(h5b$O) + scale(h5b$E) + scale(h5b$N) + scale(h5b$C), weights = h5b$weight)


# Full Model (Demographics + BFI + shared variance of other competitive dimensions) Weighted Regression
test <- lm(scale(h5b$comp_hyper_mean) ~ scale(h5b$zsm_mean) + as.factor(h5b$sex) + scale(h5b$age) + scale(h5b$income) + scale(h5b$education) + as.factor(h5b$race) + scale(h5b$political_lean) + scale(h5b$A) + scale(h5b$O) + scale(h5b$E) + scale(h5b$N) + scale(h5b$C) + scale(h5b$comp_anx_mean) + scale(h5b$comp_lack_mean) + scale(h5b$comp_dev_mean), weights = h5b$weight)

summary(test)

# Full Model (Demographics + BFI + shared variance of other competitive dimensions)- Unweighted Regression

test <- lm(scale(h5b$comp_hyper_mean) ~ scale(h5b$zsm_mean) + as.factor(h5b$sex) + scale(h5b$age) + scale(h5b$income) + scale(h5b$education) + as.factor(h5b$race) + scale(h5b$A) + scale(h5b$O) + scale(h5b$E) + scale(h5b$N) + scale(h5b$C) + scale(h5b$comp_anx_mean) + scale(h5b$comp_lack_mean) + scale(h5b$comp_dev_mean))

summary(test)

# Comparing Simple Models
test <- lm(scale(h5b$comp_hyper_mean) ~ scale(h5b$zsm_mean), weights = h5b$weight)
summary(test)

test <- lm(scale(h5b$comp_hyper_mean) ~  scale(h5b$econ_zsb_mean), weights = h5b$weight)
summary(test)

# Unweighted
test <- lm(scale(h5b$comp_hyper_mean) ~  scale(h5b$econ_zsb_mean))
summary(test)

#Weighted Regression accounting for shared variance
test <- lm(scale(h5b$comp_hyper_mean) ~   scale(h5b$zsm_mean) + scale(h5b$econ_zsb_mean), weights = h5b$weight)
summary(test)

#Unweighted Regression accounting for shared variance
test <- lm(scale(h5b$comp_hyper_mean) ~   scale(h5b$zsm_mean) + scale(h5b$econ_zsb_mean), weights = h5b$weight)
summary(test)

# ZSM + Economic ZSB, Demographics + BFI  - Weighted Regression
test <- lm(scale(h5b$comp_hyper_mean) ~ scale(h5b$zsm_mean) + scale(h5b$econ_zsb_mean) + as.factor(h5b$sex) + scale(h5b$age) + scale(h5b$income) + scale(h5b$education) + as.factor(h5b$race) + scale(h5b$A) + scale(h5b$O) + scale(h5b$E) + scale(h5b$N) + scale(h5b$C), weights = h5b$weight)

summary(test)

# Full Model (Demographics + BFI + shared variance of other competitive dimensions) Weighted Regression
test <- lm(scale(h5b$comp_hyper_mean) ~ scale(h5b$zsm_mean) + scale(h5b$econ_zsb_mean) + as.factor(h5b$sex) + scale(h5b$age) + scale(h5b$income) + scale(h5b$education) + as.factor(h5b$race) + scale(h5b$A) + scale(h5b$O) + scale(h5b$E) + scale(h5b$N) + scale(h5b$C) + scale(h5b$comp_anx_mean) + scale(h5b$comp_lack_mean) + scale(h5b$comp_dev_mean), weights = h5b$weight)

summary(test)

# Full Model (Demographics + BFI + shared variance of other competitive dimensions)- Unweighted Regression
test <- lm(scale(h5b$comp_hyper_mean) ~ scale(h5b$zsm_mean) + scale(h5b$econ_zsb_mean) + as.factor(h5b$sex) + scale(h5b$age) + scale(h5b$income) + scale(h5b$education) + as.factor(h5b$race) + scale(h5b$A) + scale(h5b$O) + scale(h5b$E) + scale(h5b$N) + scale(h5b$C) + scale(h5b$comp_anx_mean) + scale(h5b$comp_lack_mean) + scale(h5b$comp_dev_mean))

summary(test)

apa.reg.table(test)

cor.test(h5c$zsm_mean, h5c$sdo_mean)

test <- lm(scale(h5c$sdo_mean) ~ scale(h5c$zsm_mean))

summary(test)

test <- lm(scale(h5c$sdo_mean) ~ scale(h5c$zsm_mean) + as.factor(h5c$sex) + scale(h5c$age) + scale(h5c$income) + scale(h5c$education) + as.factor(h5c$race) + h5c$political_orientation)

summary(test)

apa.reg.table(test)

# ZS Econ Simple
test <- lm(scale(h5c$sdo_mean) ~ scale(h5c$zs_econ_mean))
summary(test)

# ZS Econ In Full Model
test <- lm(scale(h5c$sdo_mean) ~ scale(h5c$zs_econ_mean) + as.factor(h5c$sex) + scale(h5c$age) + scale(h5c$income) + scale(h5c$education) + as.factor(h5c$race) + h5c$political_orientation)

summary(test)

# ZS Econ controlling for shared variance with ZSM
test <- lm(scale(h5c$sdo_mean) ~ scale(h5c$zs_econ_mean) + scale(h5c$zsm_mean))
summary(test)

# ZS Econ Full Model controlling for shared variance with ZSM
test <- lm(scale(h5c$sdo_mean) ~ scale(h5c$zs_econ_mean) + scale(h5c$zsm_mean) + as.factor(h5c$sex) + scale(h5c$age) + scale(h5c$income) + scale(h5c$education) + as.factor(h5c$race) + h5c$political_orientation)

summary(test)

vif_values <- car::vif(test)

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