# Loan Default Analyses

## Contents
_Introductory Information_    
[Introduction](#introduction)   
[Data Source](#data-source)   

_Data Cleaning and Analysis_   
[Exploratory Analyses](#exploratory-analyses)   
[Data Cleaning](#data-cleaning)   
[Logistic Regression](#logistic-regression-classification-models)
## Introduction
In this report, I build logistic regression and random forest classification models to predict loan default. I also examine returns on investment as a function of a few key predictors. I find that the logistic regression model slightly outperforms the random forest model with respect to predictive ability. I conclude by discussing the strengths and weaknesses of the discussed models and highlight other pertinent variables that might be used to build a better predictive model. 

NOTE: The following report provides a detailed description of my analyses of Boston crime rates. To obtain the files used for analysis, see the [repository home page](https://github.com/nrgreenup/loan-default).

## Data Source
Data for this project is taken from [LendingClub's 2015 publicly available loan statistics](https://www.lendingclub.com/info/download-data.action). The data contain 127,412 observations on 149 variables, though there are significant patterns of missingness for many of those variables. However, a substantial portion of the missing values are associated with variables that are of little interest for analysis. Importantly, LendingClub's data includes many variables that are a priori related to loan default. These attributes of the data make it suitable for the analyses I seek to conduct for this project.

## Data Cleaning and Analysis
### Exploratory Analyses
I begin by examining the distribution of the dependent variable of interest: loan status. For the forthcoming analyses, I treat any loan that's status is "default", "charged off", or "31-120 days" as defaulted (or undesirable) loans and loans that have been fully paid as desirable loans. I thus only examine loans that are, for the most part, "completed"; they have either been closed because of payment (or lack thereof) or are likely to become charged off (loans over 31 days late).

```{r}
status_keep <- c("Charged Off", "Default","Late (31-120 days)", "Fully Paid")
loan_data_paidORdefault <- loan_data[loan_data$loan_status %in% status_keep,]

loan_data_paidORdefault <- loan_data_paidORdefault %>% mutate(status_bin = 
                           factor(ifelse(loan_data_paidORdefault$loan_status == "Charged Off" | 
                           loan_data_paidORdefault$loan_status == "Default" | 
                           loan_data_paidORdefault$loan_status == "Late (31-120 days)", 1 , 0)))

table(loan_data_paidORdefault$loan_status, loan_data_paidORdefault$status_bin)
                         0     1
                         0     0
  Charged Off            0 17189
  Current                0     0
  Default                0     4
  Fully Paid         47967     0
  In Grace Period        0     0
  Late (16-30 days)      0     0
  Late (31-120 days)     0  1842
```

We see that roughly 72 percent of loans in this subset are fully paid and 28 percent have defaulted.

<img src="https://github.com/nrgreenup/loan-default/blob/master/graphs/graph-loan_status_distribution.png" width="500">

```{r}
status_dist <- as.data.frame(loan_data_paidORdefault %>% 
                               group_by(status_bin) %>%
                               summarise(count = n()))

status_dist$count <- status_dist$count / sum(status_dist$count)

status_dist_graph <- ggplot(status_dist, aes(x = status_bin, y = count)) +
                             geom_bar(stat = "identity", fill = c("blue", "red")) +
                             ggtitle("Distribution of Loan Outcomes") +
                             theme(plot.title = element_text(hjust = 0.5)) +
                             xlab("Loan Status") +
                             ylab("Proportion of All Loans") +
                             scale_x_discrete(labels = c("Paid", "Default")) +
                             scale_fill_discrete(name = "Loan Status", labels = c("Paid", "Default"))
```

When first examining the data, there are a handful of variables for which a strong theoretical justification for their inclusion in models predicting loan default exists. For instance, one would expect loans with longer terms to be more likely to default because the amount of interest paid -- and thus total payments required to pay off the loan --increases as loan terms increase. Similarly, we would expect that as installment amount (the month-to-month payments required for the loan) increases, the likelihood of default would increase as well. Lastly, we would expect a borrower's grade or subgrade -- which are measures of creditworthiness -- to be a strong predictor of loan status.  Similar to the previous graph, using the `group_by` and `summarise` commands from the `dplyr` package and `ggplot2`, I examine each of these potential predictors in turn.

As predicted, we see that loan term has a strong impact on the likelihood of default; roughly 41% of 60-month loans default, whereas only about 23% of 36-month loans do. Looking at the graph depicting loan default as a function of installment amount, we some variation. For the lowest 6 installment ranges, default rates range from roughly 23% to 32%. That said, the default rate for the highest installment range is about 57%. It should be noted that alternative specifications for the number of income ranges lead to a similar conclusion.

<img src="https://github.com/nrgreenup/loan-default/blob/master/graphs/graph-status_by_term.png" width="300"> <img src="https://github.com/nrgreenup/loan-default/blob/master/graphs/graph-status_by_installment.png" width="300">

As expected, borrower grade seems to have a large influence on the likelihood of default. Borrower's graded "A" (those with the most superior creditworthiness) default at the lowest rate and those graded "G" (those with the worst creditworthiness) are the most likely to default. Default rate rises in a roughly linear fashion as you move from "A" to "G". A similar trend is apparent when looking at borrower sub-grade, which is a more fine-tuned measure of creditworthiness. The least likely sub_grade to default is "A1", with default rate increasing as borrower creditworthiness gets worse. However, there is a bit of fluctuation evident; for instance, "G4" has a higher default rate than "G5". That said, both of these exploratory graphs indicate the importance of borrower creditworthiness as a predictor of loan default. 

<img src="https://github.com/nrgreenup/loan-default/blob/master/graphs/graph-status_by_grade.png" width="300"> <img src="https://github.com/nrgreenup/loan-default/blob/master/graphs/graph-status_by_subgrade.png" width="300">

### Data Cleaning
Based on these exploratory analyses, I elect to keep these variables, in addition to others that also have strong a priori reasons for being included in my models. Of note, these other variables include debt to income ratio, revolving balance utilization rate, annual income, bankruptcies, and tax liens.

```{r}
vars_interested <- c("term", "sub_grade", "emp_length", "home_ownership",
                     "addr_state", "application_type", "purpose", "loan_amnt", "installment",
                     "annual_inc", "revol_bal", "revol_util", "total_acc", "dti", "delinq_2yrs",
                     "bankruptcy_bin", "taxliens_bin", "status_bin", "emp_length_num", "sub_grade_num",
                     "total_bc_limit", "total_bal_ex_mort", "num_accts_ever_120_pd",
                     "bc_util", "chargeoff_within_12_mths", "inq_last_12m", "inq_last_6mths","tot_cur_bal",
                     "pub_rec", "ROI", "total_pymnt", "loan_status", "grade")
loan_data_vars_interested <- loan_data_paidORdefault %>% select(one_of(vars_interested))
```

### Logistic Regression Classification Models
I begin by subsetting the data into training and testing sets. I use 75% of the observations for training models and reserve 25% of the observations for testing these same models, setting a seed to ensure reproducibility. In doing so, I can evaluate the "out-of-sample" predictive performance of each model.
```{r}
loan_clean <- read.csv("loan_data_cleaned.csv")
set.seed(123)
n <- nrow(loan_clean)
train_size <- round(0.75 * n)
train_indices <- sample(1:n, train_size)
train <- loan_clean[train_indices,]
test <- loan_clean[- train_indices,]
```