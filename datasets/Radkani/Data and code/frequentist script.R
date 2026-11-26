#Master script 'A threshold of desperation increases the temptation of crime: Experimental evidence'
# Frequentist version
# Setayesh Radkani and Daniel Nettle, September 2022

####Head######
library(tidyverse)
library(psych)
library(cowplot)
library(ggpattern)
library(psych)
library(lmerTest)
options(theme_set(theme_classic()))

####EXPERIMENT 1########
# Read in data 
f1 = read.csv("study1data.csv", stringsAsFactors = TRUE)
# Take out NA rounds
d1 = subset(f1, !is.na(decision))
# Take out rounds where the person was not really present
d1 = subset(d1, present==1)

#Calculate derived variables
# Are you below the threshold
d1$below.threshold = as.factor(d1$Energy.level<100)
# Actions
d1$stole = recode(d1$decision, "Cooperate"=0, "Work alone"=0, "Steal"=1)
d1$cooperated = recode(d1$decision, "Cooperate"=1, "Work alone"=0, "Steal"=0)
d1$workedalone = recode(d1$decision, "Cooperate"=0, "Work alone"=1, "Steal"=0)

###Figure 1####
# Figure 1 panel A
fig1Adat = d1 %>% group_by(below.threshold) %>%
  summarise(probstealing=mean(stole), n=n(), 
            stealingse=sqrt(probstealing*(1-probstealing)/n))
fig1Adat$below.threshold = recode(fig1Adat$below.threshold, 
                                  `FALSE`="Above", 
                                  `TRUE`="Below")
fig1A=ggplot(fig1Adat, aes(x=below.threshold, y=probstealing, alpha=factor(below.threshold))) + 
  geom_bar(stat="identity", position=position_dodge(), fill="darkred", colour="black") +
  scale_alpha_discrete(range = c(0.35, 0.9)) + 
  geom_errorbar(aes(ymin = probstealing - stealingse, ymax = probstealing + stealingse), width = .15, position=position_dodge(0.9), alpha=1) + 
  ylim(0.0, 0.5) + 
  theme_classic() + 
  ylab("Frequency of stealing") +
  guides(alpha="none") +
  xlab("Points relative to threshold")
fig1A

# Figure 1 panel B
d1sessionround =  d1 %>% group_by(session.code, Round) %>% 
  summarise(trust=mean(Social.trust), nbelow=sum(as.numeric(as.logical(below.threshold))),
            stealers=sum(stole), loners=sum(workedalone), cooperators=sum(cooperated))
d1sessionround = d1sessionround %>% 
  mutate(lagnbelow=lag(nbelow, 1), 
         lagstealers=lag(stealers, 1), 
         lagtrust=lag(trust, 1), 
         lagloners=lag(loners, 1), 
         lagcooperators=lag(cooperators, 1)) 
d1sessionround$lagbelowcat=recode(d1sessionround$lagnbelow, 
                                  `0`="None", 
                                  `1`="One", 
                                  `2`="Two", 
                                  .default="Three+")
d1sessionround$lagbelowcat=factor(d1sessionround$lagbelowcat, levels=c("None", "One", "Two", "Three+"))
fig1B=ggplot(subset(d1sessionround, !is.na(lagnbelow)), aes(x=lagbelowcat, y=trust, alpha=lagbelowcat)) + 
  geom_violin(fill="darkred", width=0.8) +
  geom_boxplot(width=0.1, fill="lightgrey", alpha=1) + 
  ylab("Trust") + 
  xlab("Number of players below") + 
  guides(alpha="none") + 
  scale_y_continuous(breaks=c(0, 2, 4, 6, 8, 10)) + 
  coord_cartesian(ylim=c(0, 10))
fig1B

# Figure 1 panel C
fig1C<- ggplot(subset(d1, decision!="Steal"), aes(x=decision, y=Social.trust, fill=decision)) + 
  geom_violin(width=0.8) + 
  geom_boxplot(width=0.1, fill="lightgrey") + 
  theme_classic() +  
  scale_fill_manual(values=c("darkblue", "darkgrey")) + 
  xlab("Decision") + 
  ylab("Trust") +
  scale_y_continuous(breaks=c(0, 2, 4, 6, 8, 10)) + 
  guides(fill="none")
fig1C

# Assemble figure 1
fig1=plot_grid(fig1A, fig1B, fig1C, nrow=1, labels=c("A", "B", "C"), align="hv")
png("figure1.png", res=300, width=8*300, height=4*300, pointsize = 12)
fig1
dev.off()

####Main predictions####
# P1: more stealing below the desperation threshold than above
contrasts(d1$below.threshold) = c(-0.5, 0.5)
e1p1 = glmer(stole ~ below.threshold + Round + (1|participant.code) + (1|session.code), 
             data=d1, 
             family=binomial)


# Write the results to output.txt file
sink("Study1_output_frequentist.txt", append=FALSE)
print("P1: more stealing below the desperation threshold than above") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e1p1))
cat("\n")
print(exp(fixef(e1p1)))
cat("\n")
c = confint(e1p1, method="Wald")
print(exp(c))
cat("\n")
sink()

#P2: trust lower in groups containing individuals below threshold. 
# Make session level data set
d1sessionround =  d1 %>% group_by(session.code, Round) %>% 
  dplyr::summarise(trust=mean(Social.trust), nbelow=sum(as.numeric(as.logical(below.threshold))),
                   stealers=sum(stole), loners=sum(workedalone), cooperators=sum(cooperated))
d1sessionround = d1sessionround %>% 
  mutate(lagnbelow=lag(nbelow, 1), 
         lagstealers=lag(stealers, 1), 
         lagtrust=lag(trust, 1), 
         lagloners=lag(loners, 1), 
         lagcooperators=lag(cooperators, 1)) 
# delete the data for the first round of each session because the lagged values 
# are from the last round of the previous session
d1sessionround = subset(d1sessionround, Round!=1)

# scale the trust, lagnbelow and lagstealers variables
d1sessionround$scaledlagstealers = scale(d1sessionround$lagstealers)
d1sessionround$scaledlagnbelow = scale(d1sessionround$lagnbelow)
d1sessionround$scaledtrust = scale(d1sessionround$trust)

# Models
e1p2 = lmer(scaledtrust ~ scaledlagnbelow + Round + (1|session.code) , data=d1sessionround) 
e1p2b = lmer(scaledtrust ~ scaledlagstealers + Round + (1|session.code) , data=d1sessionround) 
# Models for mediation analysis
e1m2c = lme4::lmer(scaledlagstealers ~ scaledlagnbelow + Round + (1|session.code), data=d1sessionround)
e1m2d = lme4::lmer(scaledtrust ~ scaledlagstealers + scaledlagnbelow + Round + (1|session.code), data=d1sessionround)
e1p2med = summary(mediation::mediate(e1m2c, e1m2d, mediator="scaledlagstealers", treat="scaledlagnbelow"))

# Write the results to output.txt file
sink("Study1_output_frequentist.txt", append=TRUE)
print("P2: trust lower in groups containing individuals below threshold. ") 
cat("\n")
print("Parameter estimates")
cat("\n")
print(summary(e1p2))
cat("\n")
print(exp(fixef(e1p2)))
cat("\n")
c = confint(e1p2)
print(exp(c))
cat("\n")
print("Is there lower trust where there are more stealers?")
print(summary(e1p2b))
cat("\n")
print(exp(fixef(e1p2b)))
cat("\n")
cat("\n")
c = confint(e1p2)
print(exp(c))
cat("\n")
print("Mediation results")
cat("\n")
print(e1p2med, digits=4)
cat("\n")
sink()



#P3: trust determines whether to cooperate or work alone.

e1p3 = glmer(cooperated ~ scale(Social.trust) + Round + (1|participant.code), 
             data=subset(d1, stole!=1), 
             family=binomial)

sink("Study1_output_frequentist.txt", append=TRUE)
cat("\n")
print("P3: trust determines whether to cooperate or work alone.") 
cat("\n")
print(summary(e1p3))
cat("\n")
print(exp(fixef(e1p3)))
cat("\n")
c = confint(e1p3)
print(c)
cat("\n")
print(exp(c))
cat("\n")

sink()

#####EXPERIMENT 2#####
# Load data
d2=read.csv("study2data.csv", stringsAsFactors = TRUE)
# Take out NA rounds
d2=subset(d2, !is.na(decision))
# Take out rounds where the person was not really present
d2=subset(d2, present==1)

# Derived variables
# Are you below the threshold
d2$below.threshold=as.factor(d2$Energy.level<100)
# Actions
d2$stole=recode(d2$decision, "Cooperate"=0, "Work alone"=0, "Steal"=1)
d2$cooperated=recode(d2$decision, "Cooperate"=1, "Work alone"=0, "Steal"=0)
d2$workedalone=recode(d2$decision, "Cooperate"=0, "Work alone"=1, "Steal"=0)

###Figure 2####
# Figure 2 panel A
fig2Adat = d2 %>% group_by(condition, below.threshold) %>%
  summarise(probstealing=mean(stole), n=n(), 
            stealingse=sqrt(probstealing*(1-probstealing)/n))
fig2Adat$below.threshold = recode(fig2Adat$below.threshold, 
                                  `FALSE`="Above", 
                                  `TRUE`="Below")
fig2A=ggplot(fig2Adat, aes(x=condition, y=probstealing, alpha=factor(below.threshold), fill=condition, group=as.factor(below.threshold))) + 
  geom_bar(stat="identity", position=position_dodge(), colour="black") +
  scale_alpha_discrete(range = c(0.35, 0.9)) + 
  geom_errorbar(aes(ymin = probstealing - stealingse, ymax = probstealing + stealingse), width = .15, position=position_dodge(0.9), alpha=1) + 
  ylim(0.0, 0.5) + 
  theme_classic() + 
  ylab("Frequency of stealing") +
  guides(alpha="none") +
  xlab("Condition") + 
  scale_fill_manual(values=c("grey", "darkred")) +
  scale_x_discrete(labels=c("No threshold", "Threshold")) + 
  guides(fill="none")
fig2A

# Figure 2 panel B
d2sessionround =  d2 %>% group_by(session.code, Round) %>% 
  summarise(condition=first(condition), trust=mean(Social.trust), nbelow=sum(as.numeric(as.logical(below.threshold))),
            stealers=sum(stole), loners=sum(workedalone), cooperators=sum(cooperated))
d2sessionround = d2sessionround %>% 
  mutate(lagnbelow=lag(nbelow, 1), 
         lagstealers=lag(stealers, 1), 
         lagtrust=lag(trust, 1), 
         lagloners=lag(loners, 1), 
         lagcooperators=lag(cooperators, 1)) 
d2sessionround$lagstealerscat=recode(d2sessionround$lagstealers, 
                                     `0`="None", 
                                     `1`="One", 
                                     `2`="Two", 
                                     .default="Three+")
d2sessionround$lagstealerscat=factor(d2sessionround$lagstealerscat, levels=c("None", "One", "Two", "Three+"))
# delete the data for the first round of each session because the lagged values 
# are from the last round of the previous session
d2sessionround = subset(d2sessionround, Round!=1)
fig2B=ggplot(subset(d2sessionround, !is.na(lagstealerscat)), aes(x=lagstealerscat, y=trust, alpha=lagstealerscat)) + 
  geom_violin(fill="darkred", width=0.8) +
  geom_boxplot(width=0.1, fill="lightgrey", alpha=1) + 
  ylab("Trust") + 
  xlab("Number of stealers") + 
  guides(alpha="none") + 
  scale_y_continuous(breaks=c(0, 2, 4, 6, 8, 10)) + 
  coord_cartesian(ylim=c(0, 10))
fig2B

# Figure 2 panel C
fig2C<- ggplot(subset(d2, decision!="Steal"), aes(x=decision, y=Social.trust, fill=decision)) + 
  geom_violin(width=0.8) + 
  geom_boxplot(width=0.1, fill="lightgrey") + 
  theme_classic() +  
  scale_fill_manual(values=c("darkblue", "darkgrey")) + 
  xlab("Decision") + 
  ylab("Trust") +
  scale_y_continuous(breaks=c(0, 2, 4, 6, 8, 10)) + 
  guides(fill="none")
fig2C

# Assemble figure 2
fig2=plot_grid(fig2A, fig2B, fig2C, nrow=1, labels=c("A", "B", "C"), align="hv")
png("figure2.png", res=300, width=8*300, height=4*300, pointsize = 12)
fig2
dev.off()

###Main predictions#####
contrasts(d2$below.threshold) = c(-0.5, 0.5)
contrasts(d2$condition) = c(-0.5, 0.5)

# P1: Interaction between condition and whether below threshold
e2p1 = glmer(stole ~ below.threshold*condition + Round + (1|participant.code) + (1|session.code), 
             data=d2, 
             family=binomial)
e2p1a = glmer(stole ~ below.threshold + Round + (1|participant.code) + (1|session.code), 
              data=subset(d2, condition=="threshold"), 
              family=binomial)
e2p1b = glmer(stole ~ below.threshold + Round + (1|participant.code) + (1|session.code), 
              data=subset(d2, condition=="no threshold"), 
              family=binomial)
e2p1c = glmer(stole ~ condition + Round + (1|participant.code) + (1|session.code), 
              data=subset(d2, below.threshold==TRUE), 
              family=binomial)
# Drop random effect due to boundary issue
e2p1c = glmer(stole ~ condition + Round + (1|participant.code), 
              data=subset(d2, below.threshold==TRUE), 
              family=binomial)
e2p1d = glmer(stole ~ condition + Round + (1|participant.code) + (1|session.code), 
              data=subset(d2, below.threshold==FALSE), 
              family=binomial)

# Write the results to output.txt file
sink("Study2_output_frequentist.txt", append=FALSE)

print("P1: Interaction between condition and whether below threshold") 
cat("\n")
print(summary(e2p1))
cat("\n")
print(exp(fixef(e2p1)))
cat("\n")
print("Thereshold condition only")
cat("\n")
print(summary(e2p1a))
cat("\n")
print(exp(fixef(e2p1a)))
cat("\n")
print("No threshold condition")
cat("\n")
print(summary(e2p1b))
cat("\n")
print(exp(fixef(e2p1b)))
cat("\n")
print("Below threshold only")
cat("\n")
print(summary(e2p1c))
cat("\n")
print(exp(fixef(e2p1c)))
cat("\n")
print("Above threshold only")
cat("\n")
print(summary(e2p1d))
cat("\n")
print(exp(fixef(e2p1d)))
cat("\n")

# P2. Lower trust when more stealers
# scale the trust, lagnbelow and lagstealers variables
d2sessionround$scaledlagstealers = scale(d2sessionround$lagstealers)
d2sessionround$scaledlagnbelow = scale(d2sessionround$lagnbelow)
d2sessionround$scaledtrust = scale(d2sessionround$trust)

print("### P2 lower trust where there are more stealers ###")
cat("\n")

e2p2 = lmer(scaledtrust ~ scaledlagstealers + Round + (1|session.code) , data=d2sessionround) 
print(summary(e2p2))
cat("\n")
print(confint(e2p2, method="boot"))
cat("\n")

e2m2a = lme4::lmer(scaledlagstealers ~ scaledlagnbelow + Round + (1|session.code), data=d2sessionround)
print(summary(e2m2a))
cat("\n")

e2m2b = lme4::lmer(scaledtrust ~ scaledlagstealers + scaledlagnbelow + Round + (1|session.code), data=d2sessionround)
print(summary(e2m2b))
cat("\n")

print(summary(mediation::mediate(e2m2a, e2m2b, mediator="scaledlagstealers", treat="scaledlagnbelow")))
cat("\n")
cat("\n")



#P3: trust determines whether to cooperate or work alone. 
print("P3: trust determines whether to cooperate or work alone. ")
e2p3 = glmer(cooperated ~ scale(Social.trust) + Round + (1|participant.code) + (1|session.code), 
             data=subset(d2, stole!=1), 
             family=binomial)
# Refit without session due to boundary issue (zero variance at session level)
e2p3 = glmer(cooperated ~ scale(Social.trust) + Round + (1|participant.code), 
             data=subset(d2, stole!=1), 
             family=binomial)
print(summary(e2p3))
cat("\n")
print(exp(fixef(e2p3)))
cat("\n")
c = confint(e2p3, method="boot")
print(c)
cat("\n")
print(exp(c))
cat("\n")
sink()
# End experiment 2

####EXPERIMENT 3#####
# Load data
d3=read.csv("Study3data.csv", stringsAsFactors = TRUE)
# Get rid of mock rounds and people who did not decide
d3=subset(d3, round.type=="real")
d3=subset(d3, present==1)
# Variables
d3$threshold.condition <- as.factor(d3$threshold.condition)
d3$below.threshold <- as.factor(recode(d3$round.start.below, "1"=TRUE, "0"=FALSE))
d3$punishment <- as.factor(d3$punishment)
# Actions
d3$stole <- recode(d3$decision, "Cooperate"=0, "Work alone"=0, "Steal"=1)
d3$cooperated <- recode(d3$decision, "Cooperate"=1, "Work alone"=0, "Steal"=0)
d3$workedalone <- recode(d3$decision, "Cooperate"=0, "Work alone"=1, "Steal"=0)


###Figure 3#####
# Figure 3 panel A
fig3Adat = d3 %>% group_by(threshold.condition, below.threshold) %>%
  summarise(probstealing=mean(stole), n=n(), 
            stealingse=sqrt(probstealing*(1-probstealing)/n))
fig3Adat$below.threshold = recode(fig3Adat$below.threshold, 
                                  `FALSE`="Above", 
                                  `TRUE`="Below")
fig3Adat$threshold.condition = recode(fig3Adat$threshold.condition, 
                                      "threshold"="Threshold", 
                                      "no-threshold"="No threshold")

fig3A=ggplot(fig3Adat, aes(x=threshold.condition, y=probstealing, alpha=factor(below.threshold), fill=threshold.condition, group=as.factor(below.threshold))) + 
  geom_bar(stat="identity", position=position_dodge(), colour="black") +
  scale_alpha_discrete(range = c(0.35, 0.9)) + 
  geom_errorbar(aes(ymin = probstealing - stealingse, ymax = probstealing + stealingse), width = .15, position=position_dodge(0.9), alpha=1) + 
  ylim(0.0, 0.5) + 
  theme_classic() + 
  ylab("Frequency of stealing") +
  guides(alpha="none") +
  xlab("Condition") + 
  scale_fill_manual(values=c("grey", "darkred")) +
  scale_x_discrete(labels=c("No threshold", "Threshold")) + 
  guides(fill="none")
fig3A

# Figure 3 panel B
fig3B<- ggplot(subset(d3, decision!="Steal"), aes(x=decision, y=cooperation.trust, fill=decision)) + 
  geom_violin(width=0.8) + 
  geom_boxplot(width=0.1, fill="lightgrey") + 
  theme_classic() +  
  scale_fill_manual(values=c("darkblue", "darkgrey")) + 
  xlab("Decision") + 
  ylab("Trust") +
  scale_y_continuous(breaks=c(0, 2, 4, 6, 8, 10)) + 
  guides(fill="none")
fig3B

# Figure 3 panel C
unique(d3$below.threshold)
fig3Cdat = subset(d3, below.threshold==TRUE)  %>% group_by(threshold.condition, punishment) %>%
  summarise(probstealing=mean(stole), n=n(), 
            stealingse=sqrt(probstealing*(1-probstealing)/n))
fig3Cdat$threshold.condition = recode(fig3Cdat$threshold.condition, 
                                      "threshold"="Threshold", 
                                      "no-threshold"="No threshold")
colnames(fig3Cdat)[2]="Punishment"
fig3C=ggplot(fig3Cdat, aes(x=threshold.condition, y=probstealing, group=Punishment, fill=threshold.condition)) + 
  geom_col_pattern(alpha=0.63, position=position_dodge(), colour="black", aes(pattern=Punishment)) +
  geom_errorbar(aes(ymin = probstealing - stealingse, ymax = probstealing + stealingse), width = .15, position=position_dodge(0.9), alpha=1) + 
  ylim(0.0, 0.5) + 
  theme_classic() + 
  ylab("Frequency of stealing") +
  scale_fill_manual(values=c("grey", "darkred")) + 
  scale_pattern_manual(values=c('wave', 'none')) + 
  scale_alpha_discrete(range=c(0.35, 0.9)) + 
  xlab("Condition") + 
  guides(fill="none", alpha="none", pattern='none')
fig3C

# Assemble figure 3
fig3=plot_grid(fig3A, fig3B, fig3C, nrow=1, labels=c("A", "B", "C"), align="hv")
png("figure3.png", res=300, width=8*300, height=4*300, pointsize = 12)
fig3
dev.off()

###Main predictions#####
contrasts(d3$below.threshold) = c(-0.5, 0.5)
contrasts(d3$threshold.condition) = c(-0.5, 0.5)
d3$punishment = relevel(d3$punishment, ref="Lenient")
contrasts(d3$punishment) = c(-0.5, 0.5)

# Replication of study 2 interaction between belowness and threshold
e3r1 = glmer(stole ~ below.threshold*threshold.condition + round.num + (1|participant.code) + (1|group.session), 
           data=d3,
           family=binomial)

# Follow up: ORs in the two conditions separately
# Threshold
e3r1a = glmer(stole ~ below.threshold + round.num + (1|participant.code) + (1|session.code), 
            data=subset(d3, threshold.condition=="threshold"), family=binomial)
# No threshold
e3r1b = glmer(stole ~ below.threshold + round.num + (1|participant.code) + (1|session.code), 
            data=subset(d3, threshold.condition=="no-threshold"),
            family=binomial)

# ORs above and below threshold
# Below
e3r1c = glmer(stole ~ threshold.condition + round.num + (1|participant.code) + (1|session.code), 
            data=subset(d3, below.threshold==TRUE),
            family=binomial)
# Above
e3r1d = glmer(stole ~ threshold.condition + round.num + (1|participant.code) + (1|session.code), 
            data=subset(d3, below.threshold==FALSE),
            family=binomial) 

# Write the results to output.txt file
sink("Study3_output_frequentist.txt", append=FALSE)
print("Replication of study 2: interaction between belowness and threshold") 
cat("\n")
print(summary(e3r1))
cat("\n")
print(exp(fixef(e3r1)))
cat("\n")
print("Follow ups:")
print("Threshold condition only")
cat("\n")
print(exp(fixef(e3r1a)))
cat("\n")
print("No threshold condition")
cat("\n")
print(exp(fixef(e3r1b)))
cat("\n")
print("Below threshold only")
cat("\n")
print(exp(fixef(e3r1c)))
cat("\n")
print("Above threshold only")
cat("\n")
print(exp(fixef(e3r1d)))
cat("\n")
sink()

# Replication that trust predicts working alone over cooperating
e3r2 = glmer(cooperated ~ scale(cooperation.trust) + round.num + (1|participant.code) + (1|session.code), 
           data=subset(d3, stole!=1), 
           family=binomial) 
## Write results
sink("Study3_output_frequentist.txt", append=TRUE)
cat("\n")
print("Replication: trust determines whether to cooperate or work alone.")
cat("\n")
print(summary(e3r2))
cat("\n")
print(exp(fixef(e3r2)))
cat("\n")
sink()

# P1: Punishment severity
e3p1 = glmer(stole ~ punishment*threshold.condition + round.num + (1|participant.code) + (1|group.session), 
           data=subset(d3, below.threshold==TRUE),
           family=binomial) 
# Without NS interaction between punishment and threshold condition
e3p1b = glmer(stole ~ punishment + threshold.condition + round.num + (1|participant.code) + (1|group.session), 
            data=subset(d3, below.threshold==TRUE),
            family=binomial) 
# Write the results to output.txt file
sink("Study3_output_frequentist.txt", append=TRUE)

print("P1: Sensitivity to punishment - model with interaction") 
cat("\n")
print("Overall model")
cat("\n")
print(summary(e3p1))
cat("\n")
print(exp(fixef(e3p1)))
cat("\n")
print("P1: Sensitivity to punishment - model without interaction") 
cat("\n")
print(summary(e3p1b))
cat("\n")
print(exp(fixef(e3p1b)))
cat("\n")
sink()

# End experiment 3

###EXPERIMENT 4#####
# Load data
d4=read_csv("study4data.csv")
d4=subset(d4, round.type=="real")
d4=subset(d4, present==1)
d4$threshold.condition <- as.factor(d4$threshold.condition)
d4$equality.condition <- as.factor(d4$equality.condition)
d4$below.threshold <- as.factor(d4$round.start.below)
d4$scaledcooperationtrust <- scale(d4$cooperation.trust)
d4$scaledstealtrust <- scale(d4$steal.trust)

###Figure 4#####
# Figure 4 panel A
fig4Adat = d4 %>% group_by(threshold.condition, equality.condition) %>%
  summarise(steal=mean(stole), se=sd(stole)/sqrt(length(stole)))
fig4Adat$threshold.condition = recode(fig4Adat$threshold.condition, 
                                      "no-threshold" = "No threshold", 
                                      "threshold" = "Threshold")
fig4Adat$equality.condition=recode(fig4Adat$equality.condition, 
                                   "equal"="Equal", 
                                   "unequal"="Unequal")

fig4A = ggplot(fig4Adat, aes(x=threshold.condition, y=steal, fill=equality.condition)) + 
  geom_bar(stat="identity", position=position_dodge(), colour="black") + 
  geom_errorbar(aes(ymax=steal+se, ymin=steal-se), width=0.3, position=position_dodge(0.9)) +   scale_colour_manual(values=c("darkgreen", "darkred")) +
  scale_fill_manual(values=c("darkgoldenrod2", "darkolivegreen")) + 
  theme(legend.title=element_blank()) + 
  ylab("Frequency of stealing") + 
  xlab("Threshold condition") + 
  #  guides(fill="none") + 
  theme(legend.position=c(0.57, 0.85), legend.key.size = unit(0.9, 'cm'), legend.direction="horizontal") +
  coord_cartesian(ylim=c(0, 0.2)) 
fig4A

# Figure 4 panel B
fig4Bpredat =  d4 %>% group_by(group.session, round.num, equality.condition) %>% 
  summarise(nbelow=length(below.threshold[below.threshold=="Below"]))
fig4Bdat = fig4Bpredat %>% group_by(equality.condition, round.num) %>% 
  summarise(mean=mean(nbelow, na.rm=T), se=psych::describe(nbelow)$se)
fig4Bdat$equality.condition=recode(fig4Bdat$equality.condition, 
                                   "equal"="Equal", 
                                   "unequal"="Unequal")
fig4B = ggplot(fig4Bdat, aes(x=round.num, y=mean, colour=equality.condition)) + 
  geom_point() +
  geom_line() + 
  geom_errorbar(aes(ymax=mean+se, ymin=mean-se), width=0.23) + 
  ylab("Players below threshold level") + 
  xlab("Round number") + 
  scale_colour_manual(values=c("darkgoldenrod2", "darkolivegreen")) +
  scale_linetype_manual(values=c("solid", "dashed"))  +
  guides(linetype="none", colour="none") + 
  scale_x_continuous(breaks=1:12)  
fig4B

# Figure 4 panel C
fig4Cdat = subset(d4, round.num<5) %>% group_by(threshold.condition, equality.condition) %>%
  summarise(steal=mean(stole), se=sd(stole)/sqrt(length(stole)))
fig4Cdat$threshold.condition = recode(fig4Cdat$threshold.condition, 
                                      "no-threshold" = "No threshold", 
                                      "threshold" = "Threshold")
fig4Cdat$equality.condition=recode(fig4Cdat$equality.condition, 
                                   "equal"="Equal", 
                                   "unequal"="Unequal")

fig4C = ggplot(fig4Cdat, aes(x=threshold.condition, y=steal, fill=equality.condition)) + 
  geom_bar(stat="identity", position=position_dodge(), colour="black") + 
  geom_errorbar(aes(ymax=steal+se, ymin=steal-se), width=0.3, position=position_dodge(0.9)) +   scale_colour_manual(values=c("darkgreen", "darkred")) +
  scale_fill_manual(values=c("darkgoldenrod2", "darkolivegreen")) + 
  theme(legend.title=element_blank()) + 
  ylab("Frequency of stealing") + 
  xlab("Threshold condition") + 
  guides(fill="none") + 
  coord_cartesian(ylim=c(0, 0.2))
fig4C

# Figure 4 panel D
fig4Ddat = subset(d4, equality.condition=="unequal") %>% group_by(threshold.condition, below.threshold) %>%
  summarise(probstealing=mean(stole), n=n(), 
            stealingse=sqrt(probstealing*(1-probstealing)/n))
fig4Ddat$below.threshold = recode(fig4Ddat$below.threshold, 
                                  `FALSE`="Above", 
                                  `TRUE`="Below")
fig4Ddat$threshold.condition = recode(fig4Ddat$threshold.condition, 
                                      "threshold"="Threshold", 
                                      "no-threshold"="No threshold")

fig4D=ggplot(fig4Ddat, aes(x=threshold.condition, y=probstealing, alpha=factor(below.threshold), fill=threshold.condition, group=as.factor(below.threshold))) + 
  geom_bar(stat="identity", position=position_dodge(), colour="black") +
  scale_alpha_discrete(range = c(0.35, 0.9)) + 
  geom_errorbar(aes(ymin = probstealing - stealingse, ymax = probstealing + stealingse), width = .15, position=position_dodge(0.9), alpha=1) + 
  theme_classic() + 
  ylab("Frequency of stealing") +
  guides(alpha="none") +
  xlab("Threshold condition") + 
  scale_fill_manual(values=c("grey", "darkred")) +
  scale_x_discrete(labels=c("No threshold", "Threshold")) + 
  guides(fill="none")
fig4D

# Assemble figure 4
fig4=plot_grid(fig4A, fig4B, fig4C, fig4D, labels=c("A", "B", "C", "D"), align="hv")
png("figure4.png", res=300, width=8*300, height=8*300, pointsize = 12)
fig4
dev.off()

###Main predictions#####
# Variables
d4$threshold.condition <- as.factor(d4$threshold.condition)
d4$equality.condition <- as.factor(d4$equality.condition)
d4$below.threshold <- as.factor(d4$round.start.below)
# Actions
d4$stole <- recode(d4$decision, "Cooperate"=0, "Work alone"=0, "Steal"=1)
d4$cooperated <- recode(d4$decision, "Cooperate"=1, "Work alone"=0, "Steal"=0)
d4$workedalone <- recode(d4$decision, "Cooperate"=0, "Work alone"=1, "Steal"=0)
d4$last.round = d4$round.num-1
contrasts(d4$equality.condition) = c(-0.5, 0.5)
# Only take the data from first four rounds
d4.subset = subset(d4, round.num<=4)

###Main predictions####
# P1. Inequality predicts more stealing, threshold condition
# All rounds
e4p1 = glmer(stole ~ equality.condition + round.num + (1|participant.code) + (1|group.session), 
           data=subset(d4, threshold.condition=="threshold"), 
           family=binomial)

# First four rounds
e4p1.s = glmer(stole ~ equality.condition + (1|participant.code) + (1|group.session), 
             data=subset(d4.subset, threshold.condition=="threshold"), 
             family=binomial)


# Write the results to output.txt file
sink("Study4_output_frequentist.txt", append=FALSE)
print("P1. Inequality predicts more stealing, threshold condition, all rounds") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4p1))
cat("\n")
print(exp(fixef(e4p1)))
cat("\n")
print("First four rounds only")
cat("\n")
print(summary(e4p1.s))
cat("\n")
print(exp(fixef(e4p1.s)))
cat("\n")
sink()

# P2. Inequality predicts lower trust, threshold condition
contrasts(d4$equality.condition) = c(-0.5, 0.5)

# All rounds
e4p2 = lmer(scaledcooperationtrust ~ equality.condition + round.num + (1|participant.code) + (1|group.session), 
           data=subset(d4, threshold.condition=="threshold"))

# First four rounds only
e4p2.s = lmer(scaledcooperationtrust ~ equality.condition + round.num + (1|participant.code) + (1|group.session), 
              data=subset(d4.subset, threshold.condition=="threshold"))

sink("Study4_output_frequentist.txt", append=TRUE)
print("P2. Inequality predicts lower trust, threshold condition") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4p2))
cat("\n")
print("First four rounds only")
cat("\n")
print(summary(e4p2.s))
cat("\n")
sink()

# P3. Inequality predicts less cooperation, threshold condition
# All rounds
e4p3 = glmer(cooperated ~ equality.condition + round.num + (1|participant.code) + (1|group.session), 
           data=subset(d4, threshold.condition=="threshold"), 
           family=binomial)

# First four rounds only
e4p3.s = glmer(cooperated ~ equality.condition + round.num + (1|participant.code) + (1|group.session), 
                     data=subset(d4.subset, threshold.condition=="threshold"), 
                     family=binomial)


sink("Study4_output_frequentist.txt", append=TRUE)
print("P3. Inequality predicts less cooperation, threshold condition") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4p3))
cat("\n")
print(exp(fixef(e4p3)))
cat("\n")
print("First four rounds only")
cat("\n")
print(summary(e4p3.s))
cat("\n")
print(exp(fixef(e4p3.s)))
cat("\n")
sink()

# P4: Interaction between inequality and threshold presence on stealing 
# All rounds
e4p4 = glmer(stole ~ equality.condition*threshold.condition + round.num + (1|participant.code) + (1|group.session), 
           data=d4, 
           family=binomial)

# First four only
e4p4.s = glmer(stole ~ equality.condition*threshold.condition + (1|participant.code) + (1|group.session), 
             data=d4.subset, 
             family=binomial)

# Follow up: No threshold condition
e4p4.s.b = glmer(stole ~ equality.condition + (1|participant.code) + (1|group.session), 
               data=subset(d4.subset, threshold.condition=="no-threshold"), 
               family=binomial)

sink("Study4_output_frequentist.txt", append=TRUE)
print("P4: Interaction between inequality and threshold presence on stealing") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4p4))
cat("\n")
print(exp(fixef(e4p4)))
cat("\n")
print("First four rounds only")
cat("\n")
print(summary(e4p4.s))
cat("\n")
print(exp(fixef(e4p4.s)))
cat("\n")
print("Follow up: main effect of inequality in no threshold condition")
cat("\n")
print(summary(e4p4.s.b))
cat("\n")
print(exp(fixef(e4p4.s.b)))
cat("\n")
sink()

# P5. Interaction between inequality and threshold presence on trust
# All rounds
e4p5 = lmer(scaledcooperationtrust ~ equality.condition*threshold.condition + round.num + (1|participant.code) + (1|group.session), 
           data=d4)
# First four rounds only
e4p5.s = lmer(scaledcooperationtrust ~ equality.condition*threshold.condition + round.num + (1|participant.code) + (1|group.session), 
             data=d4.subset) 

sink("Study4_output_frequentist.txt", append=TRUE)
print("P5: Interaction between inequality and threshold presence on trust") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4p5))
cat("\n")
print(exp(fixef(e4p5)))
cat("\n")
print("First four rounds only")
cat("\n")
print(summary(e4p5.s))
cat("\n")
print(exp(fixef(e4p5.s)))
cat("\n")
sink()

#P6: Interaction between inequality and threshold presence on cooperation
# All rounds
e4p6 = glmer(cooperated ~ equality.condition*threshold.condition + round.num + (1|participant.code) + (1|group.session), 
           data=d4, 
           family=binomial)
# First four rounds only
e4p6.s = glmer(cooperated ~ equality.condition*threshold.condition + (1|participant.code) + (1|group.session), 
             data=d4.subset, 
             family=binomial)

sink("Study4_output_frequentist.txt", append=TRUE)
print("P6: Interaction between inequality and threshold presence on cooperation") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4p6))
cat("\n")
print(exp(fixef(e4p6)))
cat("\n")
print("First four rounds only")
cat("\n")
print(summary(e4p6.s))
cat("\n")
print(exp(fixef(e4p6.s)))
cat("\n")
sink()

# Replication of study 3, non-pre-registered
# Interaction between belowness and threshold condition
# All rounds
e4r1 = glmer(stole ~ below.threshold*threshold.condition + round.num + (1|participant.code) + (1|group.session), 
           data=d4, 
           family=binomial)

# Follow up: just threshold condition
e4r1a = glmer(stole ~ below.threshold + round.num + (1|participant.code) + (1|group.session), 
            data=subset(d4, threshold.condition=="threshold"), 
            family=binomial)
# Follow up: just no-threshold condition
e4r1b = glmer(stole ~ below.threshold + round.num + (1|participant.code) + (1|group.session), 
            data=subset(d4, threshold.condition=="no-threshold"), 
            family=binomial)

# Follow up: rate of stealing above threshold by threshold condition
e4r1c = glmer(stole ~ threshold.condition + round.num + (1|participant.code) + (1|group.session), 
            data=subset(d4, below.threshold=="Above"), 
            family=binomial)

sink("Study4_output_frequentist.txt", append=TRUE)
print("Extra: Replication of interaction between belowness and threshold presence on stealing") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4r1))
cat("\n")
print(exp(fixef(e4r1)))
cat("\n")
cat("\n")
print("Follow up: Below-threshold stealing, threshold condition") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4r1a))
cat("\n")
print(exp(fixef(e4r1a)))
cat("\n")
cat("\n")
print("Follow up: Below-threshold stealing, no-threshold condition") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4r1b))
cat("\n")
print(exp(fixef(e4r1b)))
cat("\n")
print("Follow up: Above threshold stealing by condition") 
cat("\n")
print("All rounds")
cat("\n")
print(summary(e4r1c))
cat("\n")
print(exp(fixef(e4r1c)))
cat("\n")
sink()

# End of experiment 4

