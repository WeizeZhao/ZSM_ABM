library(readr)
library(here)
library(tidyverse)
library(psych)
library(BlandAltmanLeh)
library(irr)
library(pander)

s1 <- read_csv(here("data", "s1b.csv"))
s2 <- read_csv(here("data", "s2.csv"))
s3b <- read_csv(here("data", "s3b.csv"))
s4 <- read_csv(here("data", "s4.csv"))
s5 <- read_csv(here("data", "s5.csv"))

# Create a list to store the ICC results
icc_results <- list()

# Loop through the datasets
datasets <- c("s1", "s2", "s3b", "s4", "s5")
for (dataset in datasets) {
  # Combine the ratings into a data frame
  ratings <- data.frame(T1 = eval(parse(text = paste0(dataset, "$zsm_mean_T1"))),
                        T2 = eval(parse(text = paste0(dataset, "$zsm_mean_T2"))))
  
 
   # Compute the ICC using icc() function from irr package
  icc_result <- icc(ratings, model = "twoway", type = "agreement", unit = "average", r0 = 7, conf.level = 0.95)
  
  # Store the ICC result in the list
  icc_results[[dataset]] <- icc_result
}

# Create a data frame to store the summary results
summary_df <- data.frame(
  Sample = datasets,
  ICC = sapply(icc_results, function(x) x$value),
  Lower_CI = sapply(icc_results, function(x) x$lbound),
  Upper_CI = sapply(icc_results, function(x) x$ubound)
)

# Print the summary table
print(summary_df)

pander(summary_df)

library(irr)

# Create a list to store the ICC results and descriptive statistics
icc_results <- list()
means <- list()
sds <- list()

# Loop through the datasets
datasets <- c("s1", "s2", "s3b", "s4", "s5")
for (dataset in datasets) {
  # Combine the ratings into a data frame
  ratings <- data.frame(T1 = eval(parse(text = paste0(dataset, "$zsm_mean_T1"))),
                        T2 = eval(parse(text = paste0(dataset, "$zsm_mean_T2"))))

  # Handle missing values by excluding them from the analysis
  valid_indices <- complete.cases(ratings$T1, ratings$T2)
  ratings <- ratings[valid_indices, ]

  # Compute the ICC using icc() function from irr package
  icc_result <- icc(ratings, model = "twoway", type = "agreement", unit = "average", r0 = 7, conf.level = 0.95)
  
  # Store the ICC result in the list
  icc_results[[dataset]] <- icc_result
  
  # Calculate mean and SD across both time points for each dataset, excluding missing values
  means[[dataset]] <- mean(rowMeans(ratings, na.rm = TRUE))
  sds[[dataset]] <- sqrt((var(ratings$T1, na.rm = TRUE) + var(ratings$T2, na.rm = TRUE))/2) # Pooled SD for two time points
}

# Create a data frame to store the summary results
summary_df <- data.frame(
  Sample = datasets,
  ICC = sapply(icc_results, function(x) x$value),
  Mean = unlist(means),
  SD = unlist(sds),
  Lower_CI = sapply(icc_results, function(x) x$lbound),
  Upper_CI = sapply(icc_results, function(x) x$ubound)
)

# Print the summary table
print(summary_df)

pander(summary_df)