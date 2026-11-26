install.packages("lme4")
install.packages("lmerTest")
library("lme4")
library("lmerTest")
library(readxl)
library(predictmeans)


##read data (in xlsx-format)
mydata<- read_excel("/.../Data.xlsx", 
                    sheet = "Tabelle1", na = "9999")
#view data
View(mydata)

##subsample final score data
fsdata <- subset(mydata, sequence == 200 | sequence == 400)

#Treat factors as factors
fsdata$Identity<- factor(fsdata$Identity, ordered = FALSE)
fsdata$Need<- factor(fsdata$Need, ordered = FALSE)
fsdata$Time_limit<- factor(fsdata$Time_limit, ordered = FALSE)
fsdata$Subject<- factor(fsdata$Subject, ordered = FALSE)


## Subset Data collected with experiment 1
exp1_data <- subset(fsdata, Identity == 0 | Identity == 1)


## Linear Mixed Effects Models for experiment 1
# Model 1: Dependent Variable = Finals Score of the recipient
exp1_R <- lmer(RecipsP ~ Identity + Need + Time_limit +(1|Subject), 
               data=exp1_data, na.action=na.exclude,control=lmerControl(optCtrl=list(maxfun=1000000)))
# Model 2: Dependent Variable = Finals Score of the donor
exp1_D <- lmer(DonorsP~ Identity + Need + Time_limit +(1|Subject), 
               data=exp1_data, na.action=na.exclude,control=lmerControl(optCtrl=list(maxfun=1000000)))

#print results in console
summary(exp1_R)
summary(exp1_D)


## Subset Data used for combined analysis
comb_analys_data <- subset(fsdata, Need == 1)


## Linear Mixed Effects Models for combined analysis
# Model 1: Dependent Variable = Finals Score of the recipient
comb_analys_R <- lmer(RecipsP~ Identity + Time_limit +(1|Subject), 
                      data=comb_analys_data, na.action=na.exclude,control=lmerControl(optCtrl=list(maxfun=1000000)))
# Model 2: Dependent Variable = Finals Score of the donor
comb_analys_D <- lmer(DonorsP~ Identity + Time_limit +(1|Subject), 
                      data=comb_analys_data, na.action=na.exclude,control=lmerControl(optCtrl=list(maxfun=1000000)))

#print results in console
summary(comb_analys_R)
summary(comb_analys_D)


