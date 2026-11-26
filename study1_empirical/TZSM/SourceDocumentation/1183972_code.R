library(here)
library(tidyverse)
library(readr)
library(lavaan)
library(psych)
library(ggplot2)


here()

s1 <- read_csv(here("data", "s1a.csv"))

zs_df <- select(s1, zsm_1, zsm_2, zsm_3, zsm_4, zsm_5, zs_econ_1 , zs_econ_2 , zs_econ_3) 

psych::KMO(zs_df) 

ncol(zs_df)

fafitfree <- fa(zs_df,nfactors = ncol(zs_df), rotate = "none")
n_factors <- length(fafitfree$e.values)
scree     <- data.frame(
  Factor_n =  as.factor(1:n_factors), 
  Eigenvalue = fafitfree$e.values)
ggplot(scree, aes(x = Factor_n, y = Eigenvalue, group = 1)) + 
  geom_point() + geom_line() +
  xlab("Number of factors") +
  ylab("Initial eigenvalue") +
  labs( title = "Scree Plot", 
        subtitle = "(Based on the unreduced correlation matrix)")

parallel <- fa.parallel(zs_df)

zs_df_clean <- filter(zs_df, complete.cases(zs_df))


# Calculate means and standard deviations
means <- colMeans(zs_df_clean)
std_deviations <- apply(zs_df_clean, 2, sd)

# Create a data frame with the results
summary_table <- data.frame(Column = colnames(zs_df_clean),
                            Mean = means,
                            StandardDeviation = std_deviations)

# Print the summary table
print(summary_table)

# Fitting data to 2 factors


factanal.2 <- factanal(zs_df_clean, factors=2, scores = c("regression"), rotation = "promax")
print(factanal.2, cutoff=0.2)

factanal.2b <- factanal(zs_df_clean, factors=2, scores = c("regression"), rotation = "promax")
print(factanal.2b, cutoff=0)

factanal.1 <- factanal(zs_df_clean, factors=1, scores = c("regression"), rotation = "promax")
print(factanal.1, cutoff=0.2)

zero.sum.cfa.model.1<-' zero.sum.mindset.latent.variable =~ zsm_1 + zsm_2 + zsm_3 + zsm_4 + zsm_5 + zs_econ_1 + zs_econ_2 + zs_econ_3 '

fit.1<-cfa(zero.sum.cfa.model.1, data = zs_df_clean)

summary(fit.1, fit.measures=TRUE)

zero.sum.cfa.model.2 <-' zero.sum.mindset.latent.variable =~ zsm_1 + zsm_2 + zsm_3 + zsm_4 + zsm_5
econ.latent.variable =~ zs_econ_1 + zs_econ_2 + zs_econ_3 '


fit.2 <-cfa(zero.sum.cfa.model.2, data = zs_df_clean)



zero.sum.cfa.model.2 <-' zero.sum.mindset.latent.variable =~ zsm_1 + zsm_2 + zsm_3 + zsm_4 + zsm_5
econ.latent.variable =~ zs_econ_1 + zs_econ_2 + zs_econ_3 '

summary(fit.2, fit.measures=TRUE)

anova_model <- anova(fit.1, fit.2) ## significantly better fit with two factors


print(anova_model)

zsm_df <- select(zs_df_clean, zsm_1,zsm_2, zsm_3, zsm_4, zsm_5)
psych::alpha(zsm_df)

zs_df_clean$zsm_mean <- rowMeans(zsm_df)

zs_econ_df <- select(zs_df_clean, contains("ec"))
psych::alpha(zs_econ_df)

zs_df_clean$zs_econ_mean <- rowMeans(zs_econ_df)

t.test(zs_df_clean$zsm_mean, zs_df_clean$zs_econ_mean, paired = T)

s7 <- read_csv(here( "data","s7.csv"))

zs_it_df <- select(s7, zsm_1, zsm_2, zsm_3, zsm_4, zsm_5, zs_econ_1 , zs_econ_2 , zs_econ_3) 

psych::KMO(zs_it_df) 

ncol(zs_it_df)

fafitfree <- fa(zs_it_df,nfactors = ncol(zs_it_df), rotate = "none")
n_factors <- length(fafitfree$e.values)
scree     <- data.frame(
  Factor_n =  as.factor(1:n_factors), 
  Eigenvalue = fafitfree$e.values)
ggplot(scree, aes(x = Factor_n, y = Eigenvalue, group = 1)) + 
  geom_point() + geom_line() +
  xlab("Number of factors") +
  ylab("Initial eigenvalue") +
  labs( title = "Scree Plot", 
        subtitle = "(Based on the unreduced correlation matrix)")

parallel <- fa.parallel(zs_it_df)

zs_it_df_clean <- filter(zs_it_df, complete.cases(zs_it_df))

# Fitting data to 2 factors


factanal.2 <- factanal(zs_it_df_clean, factors=2, scores = c("regression"), rotation = "promax")
print(factanal.2, cutoff=0.2)

factanal.2b <- factanal(zs_it_df_clean, factors=2, scores = c("regression"), rotation = "promax")
print(factanal.2b, cutoff=0)

factanal.1 <- factanal(zs_it_df_clean, factors=1, scores = c("regression"), rotation = "promax")
print(factanal.1, cutoff=0.2)

library(knitr)

# Perform factor analysis
factanal.2b <- factanal(zs_it_df_clean, factors = 2, scores = "regression", rotation = "promax")

# Calculate means and standard deviations rounded to two decimal places
var_means <- round(colMeans(zs_it_df_clean), 2)
var_sds <- round(apply(zs_it_df_clean, 2, sd), 2)

# Create a combined table
combined_table <- data.frame(

  Variable_Means = var_means,
  Variable_Standard_Deviations = var_sds
)

# Assign factor analysis results to the table

loadings <- factanal.2b$loadings[1:8,]

combined_table <- bind_cols(combined_table,loadings)

combined_table <- round(combined_table, 2)

# Print the combined table using kable
kableExtra::kable(combined_table, format = "markdown")

# Calculate means and standard deviations
means <- colMeans(zs_it_df_clean)
std_deviations <- apply(zs_it_df_clean, 2, sd)

# Create a data frame with the results
summary_table <- data.frame(Column = colnames(zs_it_df_clean),
                            Mean = means,
                            StandardDeviation = std_deviations)

# Print the summary table
print(summary_table)

nrow(zs_it_df_clean)

zero.sum.cfa.model.1<-' zero.sum.mindset.latent.variable =~ zsm_1 + zsm_2 + zsm_3 + zsm_4 + zsm_5 + zs_econ_1 + zs_econ_2 + zs_econ_3 '

zero.sum.cfa.model.2 <-' zero.sum.mindset.latent.variable =~ zsm_1 + zsm_2 + zsm_3 + zsm_4 + zsm_5
econ.latent.variable =~ zs_econ_1 + zs_econ_2 + zs_econ_3 '

fit.1<-cfa(zero.sum.cfa.model.1, data = zs_it_df_clean)
summary(fit.1, fit.measures=TRUE)

fit.2 <-cfa(zero.sum.cfa.model.2, data = zs_it_df_clean)
summary(fit.2, fit.measures=TRUE)

anova_model <- anova(fit.1, fit.2) ## significantly better fit with two factors


print(anova_model)

zsm_df <- select(zs_it_df_clean, zsm_1,zsm_2, zsm_3, zsm_4, zsm_5)
psych::alpha(zsm_df)

zs_it_df_clean$zsm_mean <- rowMeans(zsm_df)

zs_econ_df <- select(zs_it_df_clean, contains("ec"))
psych::alpha(zs_econ_df)

zs_it_df_clean$zs_econ_mean <- rowMeans(zs_econ_df)

t.test(zs_it_df_clean$zsm_mean, zs_it_df_clean$zs_econ_mean, paired = T)

bzsg <- read_csv(here("data", "bzsg.csv"))

bz_df <- select(bzsg, zsm_1, zsm_2, zsm_3, zsm_4, zsm_5, zs_econ_1 , zs_econ_2 , zs_econ_3) 

psych::KMO(bz_df) 

bz_df_clean <- filter(bz_df, complete.cases(bz_df))

bz_df_clean$Country <- bzsg$Country


bzsg_zsm_cfa_model_1 <- 
  ' bzsg_latent = ~ zsm_1 + zsm_2 + zsm_3 + zsm_4 + zsm_5 + zs_econ_1 + zs_econ_2 + zs_econ_3'

fit_1 <-cfa(bzsg_zsm_cfa_model_1, data = bz_df_clean, group = "Country")
fit_1_summary <- summary(fit_1, fit.measures=TRUE)



bzsg_zsm_cfa_model_2 <-
  ' zsm_variable = ~ zsm_1 + zsm_2 + zsm_3 + zsm_4 + zsm_5 
zs_econ_variable =~  zs_econ_1 + zs_econ_2 + zs_econ_3'

fit_2 <-cfa(bzsg_zsm_cfa_model_2, data = bz_df_clean, group = "Country")
fit_2_summary <- summary(fit_2, fit.measures=TRUE)


fit_1_summary$fit

fit_2_summary$fit

anova(fit_1, fit_2) ## significantly better fit with two factors

bzsg_country_means <- read_csv(here("data", "bzsg_country_level.csv" ))

zero.sum.cfa.model.1<-' zero.sum.mindset.latent.variable =~ zsm_1 + zsm_2 + zsm_3 + zsm_4 + zsm_5 + zs_econ_1 + zs_econ_2 + zs_econ_3 '

zero.sum.cfa.model.2 <-' zero.sum.mindset.latent.variable =~ zsm_1 + zsm_2 + zsm_3 + zsm_4 + zsm_5
econ.latent.variable =~ zs_econ_1 + zs_econ_2 + zs_econ_3 '

fit.1<-cfa(zero.sum.cfa.model.1, data = bz_df_clean)
summary(fit.1, fit.measures=TRUE)

fit.2 <-cfa(zero.sum.cfa.model.2, data = bz_df_clean)
summary(fit.2, fit.measures=TRUE)

anova_model <- anova(fit.1, fit.2) ## significantly better fit with two factors


print(anova_model)

zsm_df <- select(bz_df_clean, zsm_1,zsm_2, zsm_3, zsm_4, zsm_5)
psych::alpha(zsm_df)

bz_df_clean$zsm_mean <- rowMeans(zsm_df)

zs_econ_df <- select(bz_df_clean, contains("ec"))
psych::alpha(zs_econ_df)

bz_df_clean$zs_econ_mean <- rowMeans(zs_econ_df)

t.test(bz_df_clean$zsm_mean, bz_df_clean$zs_econ_mean, paired = T)

library(dplyr)

# Create a list of dataset names and corresponding datasets
datasets <- list("US - Sample 1a" = zs_df_clean, "Italy - Sample 7" = zs_it_df_clean, "43 Nations - Country Level" = bzsg_country_means, "43 Nations - Individual Level" = bz_df_clean)

# Create an empty data frame to store the results
results_table <- data.frame(
  Dataset = character(),
  Rows = numeric(),
  Mean_zsm_mean = numeric(),
  SD_zsm_mean = numeric(),
  Mean_zs_econ_mean = numeric(),
  SD_zs_econ_mean = numeric(),
  t_value = numeric(),
  p_value = numeric(),
  Cohens_d = numeric(),
  stringsAsFactors = FALSE
)

# Iterate over each dataset
for (dataset_name in names(datasets)) {
  # Extract the dataset
  dataset <- datasets[[dataset_name]]
  
  # Run the paired t-test
  t_result <- t.test(dataset$zsm_mean, dataset$zs_econ_mean, paired = TRUE)
  
  # Calculate mean difference
  mean_difference <- mean(dataset$zsm_mean - dataset$zs_econ_mean)
  
  # Calculate pooled standard deviation
  pooled_sd <- sqrt(sum((dataset$zsm_mean - dataset$zs_econ_mean - mean_difference)^2) / (length(dataset$zsm_mean) - 1))
  
  # Calculate Cohen's d
  cohens_d <- mean_difference / pooled_sd
  
  # Add the results to the data frame
  results_table <- results_table %>%
    add_row(
      Dataset = dataset_name,
      Rows = nrow(dataset),
      Mean_zsm_mean = mean(dataset$zsm_mean),
      SD_zsm_mean = sd(dataset$zsm_mean),
      Mean_zs_econ_mean = mean(dataset$zs_econ_mean),
      SD_zs_econ_mean = sd(dataset$zs_econ_mean),
      t_value = t_result$statistic,
      p_value = t_result$p.value,
      Cohens_d = cohens_d
    )
}

# Print the results table
print(results_table)

# BZSG 
bzsg <- read_csv(here("data", "bzsg.csv"))

nrow(bzsg)

zs_econ_df <- select(bzsg, contains("ec"))
bzsg$zs_econ_mean <- rowMeans(zs_econ_df)

zsm_df <- select(bzsg, starts_with("zsm_"))
bzsg$zsm_mean <- rowMeans(zsm_df)


bzsg_country_means <- read_csv(here("data", "bzsg_country_level.csv" ))

# US 1
s1 <- read_csv(here( "data","s1a.csv"))


# Italy
s7 <- read_csv(here("data", "s7.csv"))


cor.test(bzsg$zs_econ_mean, bzsg$zsm_mean)

cor.test(s1$zs_econ_mean, s1$zsm_mean)

cor.test(s7$zs_econ_mean, s7$zsm_mean)