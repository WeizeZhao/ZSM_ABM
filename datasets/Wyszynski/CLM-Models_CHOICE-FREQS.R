install.packages("ordinal")
library(ordinal)
library(readxl)


###############################################################################
##read data (in xlsx-format)
mydata<- read_excel(".../Data.xlsx", 
                                sheet = "Tabelle1", na = "9999")
View(mydata)


###############################################################################

## Treat factors as factors:
mydata$Need<- factor(mydata$Need, ordered = FALSE)
mydata$Identity<- factor(mydata$Identity, ordered = FALSE)
mydata$Frame<- factor(mydata$Frame, ordered = FALSE)
mydata$Probabilities<- factor(mydata$Probabilities, ordered = FALSE)
mydata$Time_limit<- factor(mydata$Time_limit, ordered = FALSE)
mydata$Subject<- factor(mydata$Subject, ordered = FALSE)
mydata$Block <- factor(mydata$Block, ordered = FALSE)
mydata$Response <- factor(mydata$Response, ordered = FALSE)

## Subset Data
# Subset data collected with experiment 1
data_exp1 <- NA
data_exp1 <- subset(mydata, (Need == 0 & Identity == 0) | 
                                         (Need == 0 & Identity == 1) | 
                                         (Need == 1 & Identity == 1) | 
                                         (Need == 1 & Identity == 0))

# Subset data collected with experiment 2
data_exp2 <- NA
data_exp2 <- subset(mydata, (Need == 1 & Identity == 2))

# Subset data for combined analysis
data_combined <- NA
data_combined<- subset(mydata, (Need == 1))
###############################################################################

## Commulative Linked Mixed Models
# CLM Model, main effects, experiment 1
mm_exp1 <- clmm(Response ~ Need +Identity+Frame  + Probabilities + Time_limit +
              (1|Subject)+(1|Block),
            data = data_exp1, na.action=na.omit,
            link = "probit", threshold = "flexible",control= clmm.control(method = "nlminb", trace = 0,
                                                                         maxIter = 50000, maxLineIter = 500))

# CLM Model, interactions, experiment 1
mm_exp1_int <- clmm(Response ~ Need +Identity+Frame  + Probabilities + Time_limit + 
              Need:Identity + Frame:Need + Frame:Identity + Frame:Time_limit +
              (1|Subject)+(1|Block),
            data = data_exp1, na.action=na.omit,
            link = "probit", threshold = "flexible",control= clmm.control(method = "nlminb", trace = 0,
                                                                          maxIter = 50000, maxLineIter = 500))
summary(mm_exp1)
summary(mm_exp1_int)



# CLM Model, main effects, experiment 2
mm_exp2 <- clmm(Response ~ Frame + Time_limit + Probabilities +
              (1|Subject)+(1|Block), 
            data = data_exp2, na.action=na.exclude,
            link = "probit", threshold = "flexible", control= clmm.control(method = "nlminb", trace = 0,
                                                                           maxIter = 50000, maxLineIter = 500))


# CLM Model, interactions, experiment 2
mm_exp2_int <- clmm(Response ~ Frame + Time_limit + Probabilities + Frame:Time_limit +
              (1|Subject)+(1|Block),
            data = data_exp2, na.action=na.omit,
            link = "probit", threshold = "flexible", control= clmm.control(method = "nlminb", trace = 0,
                                                                           maxIter = 50000, maxLineIter = 500))
summary(mm_exp2)
summary(mm_exp2_int)


# CLMM for combined analysis, main effects
mm_comb <- clmm(Response ~ Identity+ Frame  + Probabilities + Time_limit +
              (1|Subject)+(1|Block), 
            data = data_combined, na.action=na.exclude,
            link = "probit", threshold = "flexible", control= clmm.control(method = "nlminb", trace = 0,
                                                                           maxIter = 50000, maxLineIter = 500))
# CLMM for combined analysis, interactions
mm_comb_int <- clmm(Response ~ Identity+ Frame  + Probabilities + Time_limit + 
              Frame:Identity + Frame:Time_limit +
              (1|Subject)+(1|Block), 
            data = data_combined, na.action=na.exclude,
            link = "probit", threshold = "flexible", control= clmm.control(method = "nlminb", trace = 0,
                                                                           maxIter = 50000, maxLineIter = 500))
summary(mm_comb)
summary(mm_comb_int)


