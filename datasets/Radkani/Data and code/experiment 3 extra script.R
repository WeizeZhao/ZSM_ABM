# Radkani et al. 'A threshold of desperation increases the temptation of crime: Experimental evidence'
# Extra script for experiment 3 and table S1


####Head######
library(tidyverse)
library(psych)
library(cowplot)
library(ggpattern)
library(bayestestR)
library(brms)
library(psych)
options(theme_set(theme_classic()))
set.seed(123456)
# Change these for faster or slower run, recommendation is 20000 and 4
iterations=20000
chains=4

# Load data
d3=read.csv("Study3data.csv", stringsAsFactors = TRUE)
# Get rid of mock rounds and people who did not decide
d3=subset(d3, round.type=="real")
d3=subset(d3, present==1)
# Variables
d3$threshold.condition <- as.factor(d3$threshold.condition)
d3$below.threshold <- as.factor(recode(d3$round.start.below, "1"=TRUE, "0"=FALSE))
d3$punishment <- as.factor(d3$punishment)

d3$other.stealers = d3$num.stealers - d3$stole
d3$was.other.stealer = (d3$other.stealers>0)
d3$stole.successfully = (d3$outcome=="You stole successfully.")
d3$stole.unsuccessfully = (d3$outcome=="You tried to steal but got caught.")
d3 = d3 %>% group_by(participant.code) %>%
  mutate(lag.was.other.stealer = lag(was.other.stealer, 1), 
         lag.stole=lag(stole, 1), 
         lag.stole.successfully=lag(stole.successfully, 1), 
         lag.stole.unsuccessfully=lag(stole.unsuccessfully, 1),
         lag.other.stealers=lag(other.stealers, 1))

# Actions
d3$stole <- recode(d3$decision, "Cooperate"=0, "Work alone"=0, "Steal"=1)
d3$cooperated <- recode(d3$decision, "Cooperate"=1, "Work alone"=0, "Steal"=0)
d3$workedalone <- recode(d3$decision, "Cooperate"=0, "Work alone"=1, "Steal"=0)

### P2: The experience of being stolen from will increase stealing irrespective of threshold. ####
contrasts(d3$threshold.condition) = c(-0.5, 0.5)
d3$punishment = relevel(d3$punishment, ref="Lenient")
contrasts(d3$punishment) = c(-0.5, 0.5)

e3p2 = brm(stole ~ lag.stole + lag.was.other.stealer + round.num + (1|participant.code) + (1|group.session),
             data=d3,
             family=bernoulli,
             save_all_pars = TRUE,
             set_prior('normal(0, 1)', class="b"),
             control = list(adapt_delta = 0.98),
             warmup = 1000, 
             iter = iterations, 
             chains = chains)

e3p2.BF = bayesfactor_parameters(e3p2, null=0)

sink("Study3_extra_analyses.txt", append=FALSE)
print("Supplementary analysis, experiment 3")
cat("\n")
print("P2: The experience of being stolen from will increase stealing irrespective of threshold.") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e3p2))
cat("\n")
print(exp(fixef(e3p2)))
cat("\n")
print("Bayes factor = ")
print(e3p2.BF)
cat("\n")
sink()

### P3: Harsh punishment affects being the first in the group to steal####
d3 = d3 %>% group_by(participant.code) %>%
  mutate(cum.stealers = cumsum(num.stealers), 
         has.been.no.stealer=(cum.stealers==0), 
         lag.has.been.no.stealer=lag(has.been.no.stealer, 1))
d3$lag.has.been.no.stealer[d3$round.num==1] = TRUE

e3p3 = brm(stole ~ punishment*threshold.condition + round.num + (1|participant.code) + (1|group.session), 
             data=subset(d3, lag.has.been.no.stealer==TRUE),
             family=bernoulli,
             save_all_pars = TRUE,
             set_prior('normal(0, 1)', class="b"),
             control = list(adapt_delta = 0.98),
             warmup = 1000, 
             iter = iterations, 
             chains = chains)

e3p3.BF = bayesfactor_parameters(e3p3, null=0)

sink("Study3_extra_analyses.txt", append=TRUE)
cat("\n")
print("P3: Harsh punishment affects being the first in the group to steal") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e3p3))
cat("\n")
print(exp(fixef(e3p3)))
cat("\n")
print("Bayes factor = ")
print(e3p3.BF)
cat("\n")
sink()

##### P4: Trust determines whether to cooperate or work alone#####
d3$scaledcooperationtrust <- scale(d3$cooperation.trust)
d3$scaledstealtrust <- scale(d3$steal.trust)
e3p4 = brm(cooperated ~ scaledcooperationtrust + round.num + (1|participant.code) + (1|group.session), 
             data=subset(d3, stole!=1), 
             family=bernoulli,
             save_all_pars = TRUE,
             set_prior('normal(0, 1)', class="b"),
             control = list(adapt_delta = 0.98),
             warmup = 1000, 
             iter = iterations, 
             chains = chains)

e3p4.BF = bayesfactor_parameters(e3p4, null=0)
sink("Study3_extra_analyses.txt", append=TRUE)
cat("\n")
print("P4: Trust determines whether to cooperate or work alone") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e3p4))
cat("\n")
print(exp(fixef(e3p4)))
cat("\n")
print("Bayes factor = ")
print(e3p4.BF)
cat("\n")
sink()

###P5: Harsh punishment signals low/high trust#####

e3p5 = brm(scaledcooperationtrust ~ punishment + (1|group.session), 
             data=subset(d3, round.num==1),
             family=gaussian,
             save_all_pars = TRUE,
             set_prior('normal(0, 1)', class="b"),
             control = list(adapt_delta = 0.98),
             warmup = 1000, 
             iter = iterations, 
             chains = chains)

e3p5.BF = bayesfactor_parameters(e3p5, null=0)

e3p5a = brm(scaledcooperationtrust ~ punishment + round.num + (1|participant.code) + (1|group.session), 
              data=subset(d3, lag.has.been.no.stealer==TRUE),
              family=gaussian,
              save_all_pars = TRUE,
              set_prior('normal(0, 1)', class="b"),
              control = list(adapt_delta = 0.98),
              warmup = 1000, 
              iter = iterations, 
              chains = chains)

e3p5a.BF = bayesfactor_parameters(e3p5a, null=0)

e3p5b = brm(scaledstealtrust ~ punishment + (1|group.session), 
              data=subset(d3, round.num==1),
              family=gaussian,
              save_all_pars = TRUE,
              set_prior('normal(0, 1)', class="b"),
              control = list(adapt_delta = 0.98),
              warmup = 1000, 
              iter = iterations, 
              chains = chains)

e3p5b.BF = bayesfactor_parameters(e3p5b, null=0)

e3p5c = brm(scaledstealtrust ~ punishment + round.num + (1|participant.code) + (1|group.session), 
              data=subset(d3, lag.has.been.no.stealer==TRUE),
              family=gaussian,
              save_all_pars = TRUE,
              set_prior('normal(0, 1)', class="b"),
              control = list(adapt_delta = 0.98),
              warmup = 1000, 
              iter = iterations, 
              chains = chains)

e3p5c.BF = bayesfactor_parameters(e3p5c, null=0)

sink("Study3_extra_analyses.txt", append=TRUE)
cat("\n")
print("P5.1 & 5.2: Harsh punishment signals low/high trust") 
cat("\n")
print("Punishment severity and cooperation trust in round 1")
print("Parameter estimates")
cat("\n")
print(summary(e3p5))
cat("\n")
print("Bayes factor = ")
print(e3p5.BF)
cat("\n")
print("COOPERATION.TRUST ~ PUNISHMENT before any experience of theft in the group") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e3p5a))
cat("\n")
print("Bayes factor = ")
print(e3p5a.BF)
cat("\n")

print("STEAL.TRUST ~ PUNISHMENT in round 1") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e3p5b))
cat("\n")
print("Bayes factor = ")
print(e3p5b.BF)
cat("\n")

print("STEAL.TRUST ~ PUNISHMENT before any experience of theft in the group") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e3p5c))
cat("\n")
print("Bayes factor = ")
print(e3p5c.BF)
cat("\n")
sink()

#### P6. Harsh punishment signals normativity of stealing, therefore lower trust and higher stealing in the first round
e3p6 = brm(stole ~ punishment*threshold.condition + (1|participant.code) + (1|group.session), 
             data=subset(d3, round.num==1),
             family=bernoulli,
             save_all_pars = TRUE,
             set_prior('normal(0, 1)', class="b"),
             control = list(adapt_delta = 0.98),
             warmup = 1000, 
             iter = iterations, 
             chains = chains)

e3p6.BF = bayesfactor_parameters(e3p6, null=0)

e3p6a = brm(stole ~ punishment*threshold.condition + round.num + (1|participant.code) + (1|group.session), 
              data=subset(d3, lag.has.been.no.stealer==TRUE),
              family=bernoulli,
              save_all_pars = TRUE,
              set_prior('normal(0, 1)', class="b"),
              control = list(adapt_delta = 0.98),
              warmup = 1000, 
              iter = iterations, 
              chains = chains)

e3p6a.BF = bayesfactor_parameters(e3p6a, null=0)

sink("Study3_extra_analyses.txt", append=TRUE)
print("P6. Harsh punishment signals normativity of stealing") 
cat("\n")
print("STOLE ~ PUNISHMENT in round 1") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e3p6))
cat("\n")
print(exp(fixef(e3p6)))
cat("\n")
print("Bayes factor = ")
print(e3p6.BF)
cat("\n")
print("STOLE ~ PUNISHMENT before any experience of theft in the group") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e3p6a))
cat("\n")
print(exp(fixef(e3p6a)))
cat("\n")
print("Bayes factor = ")
print(e3p6a.BF)
cat("\n")
sink()
# End

