# Load required libraries
library(glmnet)
library(here)
library(readr)
library(tidyverse)
library(apaTables)

s6 <- read_csv(here("data", "s6.csv"))

s6_subset <- select(s6, zsm_mean, p_changing, p_interconnected, p_abundant, p_hierarchical, p_just, p_cooperative, p_improvable , p_harmless, O, C, E, A, N)

apaTables::apa.cor.table(s6_subset)

test <- lm(scale(s6$zsm_mean) ~  scale(s6$p_abundant) + scale(s6$p_cooperative) + scale(s6$p_hierarchical) + scale(s6$p_improvable) + scale(s6$p_just) + scale(s6$p_changing) + scale(s6$p_harmless) + scale(s6$p_interconnected) + scale(s6$E) + scale(s6$N) + scale(s6$A) + scale(s6$C) + scale(s6$O))

summary(test)

apa.reg.table(test)

#adds demographics
test <- lm(scale(s6$zsm_mean) ~  scale(s6$p_abundant) + scale(s6$p_cooperative) + scale(s6$p_hierarchical) + scale(s6$p_improvable) + scale(s6$p_just) + scale(s6$p_changing) + scale(s6$p_harmless) + scale(s6$p_interconnected) + scale(s6$E) + scale(s6$N) + scale(s6$A) + scale(s6$C) + scale(s6$O) + scale(s6$age) + scale(s6$income) + scale(s6$education) + s6$sex + s6$race)

summary(test)

s6_subset <- na.omit(s6_subset)

set.seed(1)
train_index <- sample(1:nrow(s6_subset), 0.7 * nrow(s6_subset))
train_data <- s6_subset[train_index, ]
test_data <- s6_subset[-train_index, ]

class(train_data$zsm_mean)

#x <- as.matrix(train_data[, -1])
x <- select(train_data, -zsm_mean)
y <- train_data$zsm_mean  # Assuming "zsm_mean" is the first column in the subset

# Impute missing values in x

x <- makeX(x)

lasso_model <- cv.glmnet(x, y, alpha = 1)

# Find the optimal lambda value
opt_lambda <- lasso_model$lambda.min

# Fit the final Lasso model with optimal lambda
lasso_final <- glmnet(x, y, alpha = 1, lambda = opt_lambda)
summary(lasso_final)

lasso_final$beta

# Extract selected features
selected_features <- coef(lasso_final)[-1, ]
selected_features <- selected_features[selected_features != 0]

test <- lm(s6$zsm_mean ~ s6$A + s6$p_abundant + s6$p_cooperative + s6$p_hierarchical + s6$p_improvable + s6$p_just +s6$p_changing + s6$E + s6$N)

summary(test)

apaTables::apa.reg.table(test, filename = "Primals, Personality, Regression.doc")