# Run with Rscript analyze.R [directory containing the MEVS SAV file].
library(haven)
library(sandwich)
library(ggplot2)

args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
out <- file.path(dirname(normalizePath(script)), "Results")
dir.create(out, showWarnings = FALSE, recursive = TRUE)
source_dir <- if (length(args)) args[1] else "D:/zerosumABM_paper/codes/datasets/MEVS"
files <- list.files(source_dir, "Comparative Cross-National.*[.]sav$", full.names = TRUE, ignore.case = TRUE)
stopifnot(length(files) == 1)
raw <- read_sav(files[1])
valid <- function(x, values) ifelse(as.numeric(x) %in% values, as.numeric(x), NA_real_)
code <- as.numeric(raw$COUNTRY)
tun <- code == 788
edu <- ifelse(code == 949, valid(raw$V222A, 1:9), valid(raw$V222, 1:9))
work <- valid(raw$V223, 1:2)
reason <- valid(raw$V225, c(1:18, 96))
job <- ifelse(work == 1, "Employed", ifelse(reason %in% c(1,7), "Unemployed",
    ifelse(reason == 2, "Retired", ifelse(reason == 3, "Homemaker",
    ifelse(reason %in% c(4,13), "Student", ifelse(!is.na(reason), "Other", NA)))) ))
d <- data.frame(country = as.character(as_factor(raw$COUNTRY)), full_row = seq_len(nrow(raw)),
    inc = ifelse(tun, 8 - valid(raw$V242A, 1:7), valid(raw$V242, 1:10)),
    ZSM = 11 - valid(raw$V142, 1:10), FD = 11 - valid(raw$V239, 1:10),
    life = valid(raw$V3, 1:10), savings = factor(valid(raw$V240, 1:4), levels = 1:4),
    age = valid(raw$V9, 15:110), sex = factor(valid(raw$V233, 1:2)),
    education = factor(cut(edu, c(0,3,7,9), labels = c("Primary","Secondary","Tertiary"))),
    married = factor(valid(raw$V6, 1:5)), job = factor(job),
    children = valid(raw$V7, 0:8), egypt_extra = code == 818 & raw$SAMPLE_EGY %in% 2,
    weight = as.numeric(raw$WEIGHT2_KSA))
d$weight[tun] <- as.numeric(raw$W_P[tun]) / mean(as.numeric(raw$W_P[tun]))
d$age_c <- (d$age - 45) / 10
d$fin_sat <- 11 - d$FD
save_table <- function(object, name) write.csv(object, file.path(out, paste0(name, ".csv")), row.names = FALSE, na = "")
raw_counts <- as.data.frame(table(d$country, d$inc, useNA = "ifany"))
names(raw_counts) <- c("country","income","n")
save_table(raw_counts, "raw_income_support")
eligible <- function(frame) subset(frame, age >= 18 & !egypt_extra)
required <- c("country","inc","ZSM","age_c","sex","education","married","job","weight")
complete <- function(frame, extra = character()) {
    fields <- c(required, extra)
    droplevels(frame[complete.cases(frame[, fields]), ])
}
wz <- function(x,w) {
    center <- weighted.mean(x,w)
    (x - center) / sqrt(weighted.mean((x-center)^2,w))
}
fd_scale <- function(x) {
    x$fd <- rep(NA_real_,nrow(x))
    for (rows in split(seq_len(nrow(x)), x$country))
        x$fd[rows] <- wz(x$FD[rows], x$weight[rows])
    x
}
rcs <- function(x, knots) {
    a <- knots[3]; b <- knots[4]
    part <- function(k) (pmax(x-k,0)^3 - (b-k)/(b-a)*pmax(x-a,0)^3 +
                         (a-k)/(b-a)*pmax(x-b,0)^3) / (b-knots[1])^2
    data.frame(x=x, h1=part(knots[1]), h2=part(knots[2]))
}
controls <- c("age_c","I(age_c^2)","sex","education","married","job")
results <- list()
curves <- list()
tests <- list()
bands <- function(top) if (top == 10) list(lower=c(1,5),upper=c(6,10),full=c(1,10),
                                             supported_upper=c(6,8)) else
    list(lower=c(1,4),upper=c(4,7),full=c(1,7))

estimate_models <- function(pool, label, top=10, restrict_set=NULL, show_curves=FALSE) {
    knots <- if (top==10) c(1,4,6,8) else c(1,3,4,6)
    run <- function(frame, outcome, terms, model_name, evaluate) {
        if (!is.null(restrict_set) && !model_name %in% restrict_set) return(invisible(NULL))
        frame <- droplevels(cbind(frame, rcs(frame$inc,knots)))
        covars <- controls[!vapply(controls,function(var) {
            var %in% names(frame) && is.factor(frame[[var]]) && nlevels(frame[[var]])<2
        }, logical(1))]
        g <- length(unique(frame$country))
        if (g>1) covars <- c(covars,"factor(country)")
        mod <- lm(reformulate(c(terms,covars),outcome),data=frame,weights=weight, na.action=na.fail)
        V <- if (g>1) vcovCL(mod, cluster=frame$country, type="HC1") else vcovHC(mod,type="HC1")
        beta <- coef(mod)
        stopifnot(!anyNA(beta))
        df <- if (g>1) g-1 else df.residual(mod)
        design <- function(x, fdval=NULL, sv=NULL, catval=NULL, depleted=NULL) {
            r <- frame[rep(1,length(x)), ,drop=FALSE]
            r[,c("x","h1","h2")] <- rcs(x,knots)
            if (!is.null(fdval)) r$fd <- fdval
            if (!is.null(sv)) r$savings <- factor(sv,levels=levels(frame$savings))
            if (!is.null(depleted)) r$no_saving <- depleted
            if (!is.null(catval)) r$income_cat <- factor(catval,levels=levels(frame$income_cat))
            model.matrix(delete.response(terms(mod)), r,contrasts.arg=mod$contrasts,xlev=mod$xlevels)
        }
        constant <- function() {
            m <- model.matrix(mod)
            colSums(m*frame$weight)/sum(frame$weight)
        }
        # Enumerate Rademacher signs by country, imposing the contrast null.
        # Matrix operations below implement a restricted wild cluster bootstrap-t.
        wild_reference <- function(L,observed) {
            X <- model.matrix(mod) * sqrt(frame$weight)
            u <- residuals(mod)*sqrt(frame$weight)
            A <- chol2inv(chol(crossprod(X)))
            al <- drop(A %*% L)
            restricted <- u + drop(X%*%al)*sum(L*beta)/sum(L*al)
            groups <- split(seq_len(nrow(X)),frame$country)
            signs <- as.matrix(expand.grid(rep(list(c(-1,1)),g)))
            scores <- sapply(groups,function(ix) crossprod(X[ix,,drop=FALSE],restricted[ix]))
            shifts <- A %*% scores %*% t(signs)
            pieces <- sapply(seq_along(groups),function(i) {
                xx <- X[groups[[i]],,drop=FALSE]
                signs[,i]*sum(al*scores[,i])-drop(crossprod(al,crossprod(xx))%*%shifts)
            })
            correction <- g/(g-1)*(nrow(X)-1)/(nrow(X)-ncol(X))
            tstar <- drop(L%*%shifts)/sqrt(correction*rowSums(pieces^2))
            mean(abs(tstar) >= abs(observed)-1e-8)
        }
        record <- function(name,L) {
            L <- as.numeric(L)
            est <- sum(L*beta)
            se <- sqrt(max(0,drop(L %*% V %*% L)))
            ci <- qt(0.975,df)*se
            wild_p <- NA_real_
            if(label=="Six countries" && ((model_name %in% c("savings","savings_matched","savings_adjusted_FD","savings_predict_FD") &&
                name %in% c("2-1","3-1","4-1","4-2")) || (model_name=="FD" &&
                name %in% c("lower high-low","upper high-low","high-low FD level at 4"))))
                wild_p <- wild_reference(L,est/se)
            results[[length(results)+1]] <<- data.frame(sample=label,model=model_name,contrast=name,
                n=nrow(frame),countries=g,estimate=est,se=se,lo=est-ci,hi=est+ci,p=2*pt(-abs(est/se),df),wild_p=wild_p)
        }
        joint <- function(term_names,name) {
            S <- V[term_names,term_names,drop=FALSE]
            if (qr(S)$rank!=length(term_names)) return()
            stat <- sum(beta[term_names]*solve(S,beta[term_names]))/length(term_names)
            tests[[length(tests)+1]] <<- data.frame(sample=label,model=model_name,test=name,
                n=nrow(frame),countries=g,f=stat,df1=length(term_names),df2=df,
                p=pf(stat,length(term_names),df,lower.tail=FALSE))
        }
        profile <- function(tag,fdval=NULL) {
            curve <- design(1:top,fdval)
            originals <- constant()
            columns <- !grepl("^(x$|h[12]$|fd$|I\\(fd\\^2\\)|.*:fd$)",colnames(curve))
            curve[,columns] <- rep(originals[columns],each=top)
            pred <- drop(curve%*%beta)
            se <- sqrt(pmax(0,rowSums((curve%*%V)*curve)))
            curves[[length(curves)+1]] <<- data.frame(sample=label,model=model_name,condition=tag,
                income=1:top,estimate=pred,lo=pred-qt(.975,df)*se, hi=pred+qt(.975,df)*se)
        }
        evaluate(design,record,joint,profile)
    }
    pts <- bands(top)
    slope <- function(D,b,...) { xx <- b; v <- D(xx,...); (v[2,]-v[1,])/diff(xx) }
    overall <- function(D,rec,joint,prof) {
        values <- lapply(pts,function(b) slope(D,b))
        for (id in names(values)) rec(id,values[[id]])
        rec("lower-minus-upper",values$lower-values$upper)
        joint(c("h1","h2"),"curvature")
        if (show_curves) prof("Mean")
    }
    q <- complete(pool)
    run(q,"ZSM",c("x","h1","h2"),"income",overall)
    s <- complete(pool,"savings")
    sav <- function(D,rec,joint,prof) {
        for (j in 2:4) rec(paste0(j,"-1"),D(1,sv=j)-D(1,sv=1))
        rec("4-2",D(1,sv=4)-D(1,sv=2))
        rec("3-2",D(1,sv=3)-D(1,sv=2))
        rec("4-3",D(1,sv=4)-D(1,sv=3))
        joint(paste0("savings",2:4),"savings")
    }
    run(s,"ZSM",c("x","h1","h2","savings"),"savings",sav)
    both <- fd_scale(complete(pool,c("FD","savings")))
    run(both,"ZSM",c("x","h1","h2","savings"),"savings_matched",sav)
    run(both,"ZSM",c("x","h1","h2","fd","I(fd^2)","savings"),"savings_adjusted_FD",sav)
    run(both,"FD",c("x","h1","h2","savings"),"savings_predict_FD",sav)
    qf <- fd_scale(complete(pool,"FD"))
    band_levels <- function(D,rec,frame) {
        for(id in c("lower","upper")) {
            ix <- pts[[id]]
            stratum <- frame[frame$inc>=ix[1] & frame$inc<=ix[2],]
            w <- tapply(stratum$weight,stratum$inc,sum)
            pos <- as.numeric(names(w))
            L <- colSums((D(pos,fdval=1)-D(pos,fdval=-1))*as.numeric(w))/sum(w)
            rec(paste(id,"mean high-low FD level"),L)
        }
    }
    fd <- function(D,rec,joint,prof) {
        deltas <- list()
        for (id in names(pts)) {
            b <- pts[[id]]
            low <- slope(D,b,fdval=-1); high <- slope(D,b,fdval=1)
            rec(paste(id,"lowFD"),low); rec(paste(id,"highFD"),high)
            deltas[[id]] <- high-low; rec(paste(id,"high-low"),high-low)
        }
        rec("lower-minus-upper moderation",deltas$lower-deltas$upper)
        for (x in c(2,4,6)) rec(paste0("high-low FD level at ",x),D(x,fdval=1)-D(x,fdval=-1))
        joint(c("x:fd","h1:fd","h2:fd"),"income x FD")
        if (show_curves) for (v in c(-1,0,1)) prof(c("Low FD","Mean FD","High FD")[v+2],v)
    }
    run(qf,"ZSM",c("(x+h1+h2)*fd","I(fd^2)"),"FD",function(D,rec,joint,prof) {
        fd(D,rec,joint,prof)
        band_levels(D,rec,qf)
    })
    if (label %in% c("Six countries","Tunisia")) {
        specificity <- fd_scale(complete(pool,c("FD","savings","life")))
        specificity$life_z <- NA_real_
        for (rows in split(seq_len(nrow(specificity)), specificity$country)) {
            specificity$life_z[rows] <- wz(specificity$life[rows],specificity$weight[rows])
        }
        for (extra in list(character(),c("savings","life_z","I(life_z^2)"))) {
            name <- if (length(extra)) "FD_plus_savings_and_life" else "FD_specificity_matched"
            run(specificity,"ZSM", c("(x+h1+h2)*fd","I(fd^2)",extra),name,function(D,rec,joint,prof) {
                fd(D,rec,joint,prof)
                band_levels(D,rec,specificity)
            })
        }
    }
    s$no_saving <- as.numeric(s$savings != "1")
    savings_moderation <- function(D,rec,joint,prof) {
        for (id in names(pts)) {
            b <- pts[[id]]
            has <- slope(D,b,depleted=0)
            none <- slope(D,b,depleted=1)
            rec(paste(id,"non-savers minus savers"),none-has)
        }
        joint(c("x:no_saving","h1:no_saving","h2:no_saving"),"income x saving ability")
    }
    run(s,"ZSM","(x+h1+h2)*no_saving","saving_as_moderator",savings_moderation)
    if (label == "Six countries") {
        # Lifetime children were skipped for never-married respondents.
        # Restrict to married adults under 45 to reduce ambiguity about adult children.
        fam <- subset(complete(pool,"children"),married=="2" & age<45)
        fam$many <- as.numeric(fam$children>=2)
        for (omit_one in c(FALSE,TRUE)) {
            family_frame <- if(omit_one) subset(fam,children!=1) else fam
            model_name <- if(omit_one) "children_2plus_vs_0" else "children_2plus_vs_0or1"
            run(family_frame,"ZSM","(x+h1+h2)*many",model_name,function(D,rec,joint,prof) {
                for(id in names(pts)) {
                    # The derivative of the contrast contains only income x many terms.
                    b <- pts[[id]]
                    diff_basis <- (unlist(rcs(b[2],knots))-unlist(rcs(b[1],knots)))/diff(b)
                    L <- D(1)[1,]*0
                    L[paste0(names(diff_basis),":many")] <- diff_basis
                    rec(paste(id,"additional children"),L)
                }
                joint(c("x:many","h1:many","h2:many"),"income x children")
            })
        }
    }
    if (show_curves) {
        shared <- complete(pool,c("FD","life"))
        for (outcome in c("ZSM","fin_sat","life"))
            run(shared,outcome,c("x","h1","h2"),paste0("shared_",outcome),overall)
    }
}

primary <- eligible(d)
six <- subset(primary,country!="Tunisia")
estimate_models(six,"Six countries",show_curves=TRUE)
estimate_models(subset(primary,country=="Tunisia"),"Tunisia",7,show_curves=TRUE)
for (ct in unique(six$country)) {
    estimate_models(subset(six,country==ct),ct)
    estimate_models(subset(six,country!=ct),paste("Omit",ct))
}
equal <- six
equal$weight <- equal$weight/ave(equal$weight,equal$country,FUN=sum)
estimate_models(equal,"Equal countries")
unweighted <- six
unweighted$weight <- 1
estimate_models(unweighted,"Unit weights")
city <- six
ksa <- city$country=="Saudi Arabia"
city$weight[ksa] <- as.numeric(raw$WEIGHT_KSA[city$full_row[ksa]])
estimate_models(city,"Saudi city weights")
estimate_models(subset(d,country!="Tunisia" & age>=18),"Include Egypt booster")
all_estimates <- do.call(rbind,results)
save_table(all_estimates,"contrasts")
within_country <- subset(all_estimates,sample %in% unique(primary$country) &
    model %in% c("savings","savings_matched","savings_adjusted_FD","savings_predict_FD"))
country_summary <- do.call(rbind,lapply(split(within_country,list(within_country$model,within_country$contrast),drop=TRUE),
    function(rows) {
        estimate <- mean(rows$estimate)
        se <- sd(rows$estimate)/sqrt(nrow(rows))
        width <- qt(.975,nrow(rows)-1)*se
        data.frame(model=rows$model[1],contrast=rows$contrast[1],countries=nrow(rows),
            positive=sum(rows$estimate>0),equal_country_mean=estimate,lo=estimate-width,hi=estimate+width,
            p=2*pt(-abs(estimate/se),df=nrow(rows)-1))
    }))
save_table(country_summary,"independent_country_estimates")
save_table(do.call(rbind,tests),"joint_tests")
pred <- do.call(rbind,curves)
save_table(pred,"predictions")
save_table(as.data.frame(table(complete(six,"FD")$country,complete(six,"FD")$inc)),
           "fd_income_support")
cohorts <- lapply(split(d,d$country),function(z) {
    s <- eligible(z)
    data.frame(country=z$country[1],raw=nrow(z),valid_zsm=sum(!is.na(z$ZSM)),
       eligible=nrow(s),income_model=nrow(complete(s)),FD_model=nrow(complete(s,"FD")),
       savings_model=nrow(complete(s,"savings")),both=nrow(complete(s,c("FD","savings"))))
})
save_table(do.call(rbind,cohorts),"sample")
plot_data <- subset(pred,model=="FD" & condition!="Mean FD")
plot_data$condition <- factor(plot_data$condition,levels=c("Low FD","High FD"),
                              labels=c("Higher financial satisfaction","Lower financial satisfaction"))
fig <- ggplot(plot_data,aes(income,estimate,colour=condition,fill=condition))+
    geom_ribbon(aes(ymin=lo,ymax=hi),alpha=.12,colour=NA)+geom_line(linewidth=.8)+geom_point(size=1.7)+
    facet_wrap(~sample,scales="free_x")+scale_colour_manual(values=c("#24659a","#bd4541"))+
    scale_fill_manual(values=c("#24659a","#bd4541"))+scale_x_continuous(breaks=1:10)+
    labs(x="Household income category (lowest to highest)",y="Predicted economic zero-sum belief (1-10)",
         colour=NULL,fill=NULL)+theme_classic(base_size=11)+theme(legend.position="bottom")
ggsave(file.path(out,"financial_satisfaction.png"),fig,width=8,height=4,dpi=210)
sv <- subset(all_estimates,sample=="Six countries" &
    model %in% c("savings_matched","savings_adjusted_FD") & contrast %in% c("2-1","3-1","4-1"))
sv$status <- factor(sv$contrast,levels=c("4-1","3-1","2-1"),
                    labels=c("Drew on savings and borrowed","Drew on savings","Just got by"))
sv$adjustment <- factor(sv$model,levels=c("savings_matched","savings_adjusted_FD"),
                        labels=c("Income and demographic controls","+ Financial dissatisfaction"))
pos <- position_dodge(width=.46)
fig2 <- ggplot(sv,aes(y=status,x=estimate,colour=adjustment,group=adjustment))+
    geom_vline(xintercept=0,colour="grey65",linetype=2)+
    geom_errorbar(aes(xmin=lo,xmax=hi),width=.13,position=pos,orientation="y")+
    geom_point(position=pos,size=2.4)+ scale_colour_manual(values=c("#bd4541","#24659a"))+
    labs(x="Adjusted difference in ZSM relative to households that saved (95% CI)",y=NULL,colour=NULL)+
    theme_classic(base_size=11)+theme(legend.position="bottom")
ggsave(file.path(out,"savings_and_FD.png"),fig2,width=8.0,height=3.2,dpi=210)
