# Automated Credit Default & Micro-Loan Underwriting
**Machine Learning Foundations · Capstone 6 | Independent held-out evaluation**

## Executive decision
At the 5:1 assumed cost ratio, the validation-selected 0.1669 cutoff approved 89.6% of held-out applicants. The approved group's observed default rate was 3.25%. Mean loss was 0.2121 units per applicant, 36.5% below approve-all (0.3342); reject-all cost 0.9332. These are simulated decisions, not realized loan profits.

On 30,000 held-out applicants, boosting minus the LR scorecard improved ranking AP by 0.0132 (paired 95% interval 0.0053 to 0.0217); minus LDA-shrink the gain was 0.0166 (0.0082 to 0.0248). Ranking is measured on pre-calibration scores. Boosting's simulated policy cost differed from the scorecard's by -0.0085 units per applicant (95% interval -0.0129 to -0.0038). The ranking gain is supported on this split. The economic gain is favorable and its interval excludes zero under the assumed costs; without actual exposure, implementation cost and recoveries, production materiality is unproven. Use the model as a research challenger, not an automatic lending authority. See the [model card](MODEL_CARD.md) for release conditions.

## 1. Formulation, split and data audit · 15%
The modeled event is serious delinquency (90+ days past due) within two years.
A lender that approves someone who defaults bears assumed credit loss.
Declining a good applicant costs the lender opportunity and the applicant access; the latter is not monetized by this matrix.
Ranking identifies whom to examine first; a probability estimates the frequency of the event.
A cutoff turns a probability into an action, conditional on error costs.
No amount of good ranking validates a probability or makes a decision legally permissible.

### Source verification
| check              |    observed |    expected | within_tolerance   |
|:-------------------|------------:|------------:|:-------------------|
| rows               | 150000.0000 | 150000.0000 | True               |
| predictors         |     10.0000 |     10.0000 | True               |
| default_rate       |      0.0668 |      0.0668 | True               |
| missing_income     |      0.1982 |      0.1980 | True               |
| missing_dependents |      0.0262 |      0.0260 | True               |

### Split ledger
| split      |   rows |   defaults |   prevalence |
|:-----------|-------:|-----------:|-------------:|
| train      |  90000 |       6016 |       0.0668 |
| validation |  30000 |       2005 |       0.0668 |
| test       |  30000 |       2005 |       0.0668 |

The source row ID is excluded from all models. Seeded stratification precedes target-aware EDA. The only full-file target statistic is the requested verification prevalence. No timestamp or reliable customer-group identifier is available: this is an internal random holdout, not temporal validation.

### Findings → decisions
* Each of the three late-count fields contains 160 training entries coded 96/98 (per-field counts in `eda.json`). Treat them as unknown, expose an unknown-history flag, and impute inside folds rather than calling these people severely delinquent.
* Utilization peaks at 50,708; 106 training values exceed 1,000. Cap at the training 99.5th percentile instead of discarding entire rows or forcing all values above 1 to equal 1.
* Median DebtRatio is 1183.50 without income versus 0.2969 when reported. Use separate ratio and proxy-burden fields. Scale separation suggests a coding regime, not proof of a particular currency amount.
* Default rates are 5.45% with income missing and 6.99% otherwise. Keep a missingness indicator; never assume nonreporting itself is adverse.
* Zero-age training rows: 0. A non-positive age is invalid by schema: the pipeline treats it as missing, `predict.py` flags it in `data_flags`, and the subgroup audit keeps invalid ages separate.
* Largest uncleaned VIF: late60, 91.15. Shared sentinel values and overlapping credit behaviors can inflate dependence: clean first, regularize slopes, and avoid interpreting an isolated coefficient as causal.

![Training feature bins](figures/eda_rates.png)

[Per-bin counts and observed default rates](../artifacts/tables/default_by_feature.csv) · [Spearman correlations](../artifacts/tables/correlation.csv) · [VIF](../artifacts/tables/vif.csv). Bins are descriptive on train; sparse extreme groups should not become deterministic decline rules.

### Leakage audit
|Risk|Control|
|---|---|
|Index memorization or unlabeled contest data|Index used for joins only; labeled file only.|
|Validation distribution influences feature thresholds|Feature transformer and ColumnTransformer refit inside each training fold.|
|SMOTE neighbors cross fold boundaries|imblearn Pipeline resamples only the current training partition.|
|Model selection consumes holdout labels|Identical five-fold train CV and AP objective.|
|Calibrator, method and policy overfit the same rows|Validation partitioned into disjoint 15,000 fit / 7,500 selection / 7,500 policy rows.|
|Repeated test experimentation|Lock candidates, probability mappings, and cutoffs first; use the same final cohort for all prespecified analyses, no test-driven refit.|
|Comparator or metric chosen after seeing test results|Interpretable champion fixed in `config.yaml`; ranking is measured on pre-calibration scores for every model.|

## 2. Preprocessing and ablation · 20%
`CreditFeatures` is an importable estimator, not a notebook closure. It renames the ten fields, sanitizes invalid age and delinquency codes, and learns caps only during `fit`. Engineering adds reporting flags, total delinquency, a severity score (1, 2 and 3 for progressively more severe bands), any delinquency, and a burden proxy. An unknown component leaves the total unknown. With positive income, burden is DebtRatio times (income + 1); otherwise it is the recorded debt field. Ratio itself becomes unknown for unavailable/zero income. This heuristic is explicitly subject to external validation.

Right-skewed continuous and delinquency measures are log1p transformed after applicable caps. Median imputation is used for all models. LR and LDA then standardize; trees split on order, so they do not need standardization. The raw comparator retains the same basic validity cleaning, caps and imputation, but omits engineering/log transforms. The ablation estimates the **joint** benefit of engineering, not each transformation's causal contribution.

The repeat fit used 90,000 train rows, produced 16 columns and 0 NaNs, with maximum repeat probability difference 0.0. `test_fold_scope` verifies a fitted transformer's caps do not change when transforming validation. The thin-file mask (≤2 open lines and no real-estate line) is never explicitly fed into a pipeline.

**Scorecard variant.** The interpretable champion keeps 12 of the 16 columns: it drops `total_late`, `severity`, `any_late` and `debt_proxy`. In the full logistic regression those aggregates duplicate the individual late counts and income × debt ratio, which makes late-count and total-late coefficients unstable and in places negative (see `full_LR_OR` in section 5). The three late counts, the ratio, income and both flags carry the same information with stable signs. The decision rests on training-fold evidence (section 3) and was made before any test evaluation.

## 3. Baseline → advanced benchmark · 25%
Dummy sets the no-information precision reference. L2 LR learns an additive log-odds surface; L1 tests sparse coefficients. LDA tests a shared-covariance class-conditional model; shrinkage stabilizes covariance estimation. A shallow tree tests simple cut points but has high bias. RF averages decorrelated trees; LightGBM sequentially fits gradients and can capture conditional effects. Elastic Net (LR-EN, l1_ratio 0.5) blends both penalties. **LR-scorecard** is the 12-column interpretable champion fixed in `config.yaml` before the test fold was opened. **LightGBM-mono** forces risk to be non-decreasing in utilisation and in every delinquency field and non-increasing in age. None earns selection on complexity alone.

| model         | imbalance   | features   |     AP |   AP_sd |    ROC |   ROC_sd |   Brier |   LogLoss |
|:--------------|:------------|:-----------|-------:|--------:|-------:|---------:|--------:|----------:|
| Dummy         | plain       | engineered | 0.0668 |  0.0000 | 0.5000 |   0.0000 |  0.0624 |    0.2454 |
| LR            | plain       | engineered | 0.3813 |  0.0091 | 0.8583 |   0.0049 |  0.0500 |    0.1819 |
| LR-scorecard  | plain       | engineered | 0.3804 |  0.0090 | 0.8539 |   0.0048 |  0.0505 |    0.1845 |
| LR-L1         | plain       | engineered | 0.3812 |  0.0091 | 0.8583 |   0.0049 |  0.0500 |    0.1819 |
| LR-EN         | plain       | engineered | 0.3813 |  0.0091 | 0.8583 |   0.0049 |  0.0500 |    0.1819 |
| LDA           | plain       | engineered | 0.3831 |  0.0078 | 0.8578 |   0.0050 |  0.0609 |    0.2525 |
| LDA-shrink    | plain       | engineered | 0.3832 |  0.0079 | 0.8578 |   0.0051 |  0.0607 |    0.2521 |
| Tree          | plain       | engineered | 0.3445 |  0.0108 | 0.8397 |   0.0054 |  0.0502 |    0.1842 |
| RF            | plain       | engineered | 0.3933 |  0.0094 | 0.8637 |   0.0048 |  0.0494 |    0.1789 |
| LightGBM      | plain       | engineered | 0.3965 |  0.0064 | 0.8651 |   0.0038 |  0.0492 |    0.1781 |
| LightGBM-mono | plain       | engineered | 0.3922 |  0.0058 | 0.8645 |   0.0042 |  0.0494 |    0.1786 |
| LR            | weighted    | engineered | 0.3772 |  0.0095 | 0.8585 |   0.0052 |  0.1450 |    0.4689 |
| LR            | SMOTE       | engineered | 0.3758 |  0.0107 | 0.8577 |   0.0053 |  0.1452 |    0.4670 |
| LightGBM      | weighted    | engineered | 0.3947 |  0.0093 | 0.8648 |   0.0037 |  0.1419 |    0.4439 |
| LightGBM      | SMOTE       | engineered | 0.3614 |  0.0159 | 0.8500 |   0.0064 |  0.0699 |    0.2499 |
| LR            | plain       | raw        | 0.3690 |  0.0103 | 0.8490 |   0.0041 |  0.0513 |    0.1881 |
| LightGBM      | plain       | raw        | 0.3887 |  0.0052 | 0.8639 |   0.0041 |  0.0495 |    0.1791 |

![Benchmark](figures/benchmark.png)

All means are across five stratified train folds; `_sd` columns are sample SDs, not confidence intervals. All metric SDs are in [the full run ledger](../artifacts/tables/cv.csv). Engineered LR achieved 0.3813 AP, the scorecard 0.3804, Elastic Net 0.3813, LDA-shrink 0.3832 and boosting 0.3965. Forcing monotone risk direction (LightGBM-mono) gives CV AP 0.3922 against 0.3965 unconstrained, a difference of -0.0042 (within one fold SD). The row-wise ablation shows how much signal each family recovers from raw fields alone. Class weighting changes effective misclassification costs and SMOTE changes training prevalence; neither corrects the PD scale automatically. SMOTE can interpolate fractional indicators and inconsistent engineered behaviors, especially in unscaled tree-feature space. Retain the unweighted treatment here.

**LDA diagnostic.** On class-conditional transformed columns, 32 of 32 normality checks reject at 5% (exploratory, unadjusted). Large samples are sensitive to small deviations, but binary indicators are structurally non-Gaussian. The Frobenius norm of the class covariance difference divided by the nondefault covariance norm was 2.842. This descriptive discrepancy and the skewness ledger caution against literal generative assumptions; LDA can still rank well.

## 4. Validation, calibration and economics · 20%
The low base rate makes ROC and PR tell different stories: a small false-positive fraction of the many nondefaulters can overwhelm detected defaults. ROC measures ordering; AP weights precision by increments in recall. The random-ranking AP reference is prevalence. Log loss penalizes confident wrong answers; Brier measures squared probability error. Gini rescales ROC; KS reports maximum class separation.

### Tuning and capacity
Random search with the per-model candidate budgets below (set in `config.yaml`), five training folds each. Tree models are refitted on the best mean AP. The two logistic regressions are refitted on the best mean log loss: they are probability models whose slopes are read as odds ratios, and their AP is almost flat in C (differences far below the fold SD) while an AP-optimal C over-shrinks the slopes. ROC, AP and log loss are recorded for every candidate. [Candidate scores](../artifacts/tables/search.csv) and [spaces, winners and measured seconds](../artifacts/search.json) are preserved. This budget is a bounded comparison, not proof of global optimality.

| model        |   candidates | selected_by   |   CV_AP |   CV_LogLoss |   seconds | best                                                                                                         |
|:-------------|-------------:|:--------------|--------:|-------------:|----------:|:-------------------------------------------------------------------------------------------------------------|
| LR           |           20 | LogLoss       |  0.3813 |       0.1819 |      36.1 | C=0.4043                                                                                                     |
| LR-scorecard |           20 | LogLoss       |  0.3805 |       0.1845 |      26.2 | C=0.03905                                                                                                    |
| RF           |            8 | AP            |  0.3943 |       0.1787 |     253   | n_estimators=80, min_samples_leaf=20, max_depth=10                                                           |
| LightGBM     |           24 | AP            |  0.3976 |       0.1782 |     170.9 | reg_lambda=5, num_leaves=31, n_estimators=80, min_child_samples=80, learning_rate=0.05, colsample_bytree=0.6 |

![Train and validation curves](figures/learning_curves.png)

At the largest learning-curve size, scorecard train/CV AP were 0.410/0.403; the booster values were 0.554/0.410. A widening gap indicates variance; a plateau in both suggests limited signal or bias. Curves use a fixed stratified training subsample, not the test set.

### Calibration choice
| model     | method   |    ECE |   LogLoss |   Brier |     AP |   distinct_scores |
|:----------|:---------|-------:|----------:|--------:|-------:|------------------:|
| boost     | raw      | 0.0051 |    0.1727 |  0.0474 | 0.4382 |              7096 |
| boost     | sigmoid  | 0.0114 |    0.1814 |  0.0484 | 0.4382 |              7096 |
| boost     | isotonic | 0.0046 |    0.1736 |  0.0475 | 0.4191 |                69 |
| scorecard | raw      | 0.0099 |    0.1770 |  0.0482 | 0.4290 |              7490 |
| scorecard | sigmoid  | 0.0099 |    0.1770 |  0.0482 | 0.4290 |              7490 |
| scorecard | isotonic | 0.0055 |    0.1755 |  0.0478 | 0.4041 |                48 |
| lda       | raw      | 0.0456 |    0.2450 |  0.0584 | 0.4116 |              7496 |
| lda       | sigmoid  | 0.0093 |    0.1859 |  0.0497 | 0.4116 |              7496 |
| lda       | isotonic | 0.0012 |    0.1824 |  0.0488 | 0.3826 |                48 |
| no_age    | raw      | 0.0056 |    0.1738 |  0.0476 | 0.4333 |              6600 |
| no_age    | sigmoid  | 0.0102 |    0.1822 |  0.0485 | 0.4333 |              6600 |
| no_age    | isotonic | 0.0035 |    0.1741 |  0.0475 | 0.4196 |                64 |

Compare raw scores, sigmoid and isotonic mappings by held-out validation selection log loss. Only calibration-fit rows train the monotone maps; the base models are frozen. Equal-width 10-bin ECE weights absolute gaps by group size. Diagrams omit empty bins; small high-PD bins may be noisy. Isotonic maps merge scores into plateaus (`distinct_scores`), which lowers the AP and ROC of the *calibrated* scores. Ranking is therefore measured on pre-calibration scores everywhere below; calibrated probabilities are used only for log loss, Brier, ECE and decisions.

![Reliability on calibration-selection rows](figures/reliability.png)

### Locked test evaluation
**Ranking (pre-calibration scores)**

| model                 | AP                      | ROC                     | Gini                    | KS                      |
|:----------------------|:------------------------|:------------------------|:------------------------|:------------------------|
| boost                 | 0.4046 [0.3807, 0.4272] | 0.8660 [0.8575, 0.8750] | 0.7321 [0.7151, 0.7499] | 0.5789 [0.5611, 0.5990] |
| scorecard             | 0.3914 [0.3680, 0.4158] | 0.8563 [0.8477, 0.8654] | 0.7127 [0.6954, 0.7307] | 0.5474 [0.5311, 0.5686] |
| lda                   | 0.3880 [0.3649, 0.4123] | 0.8590 [0.8502, 0.8679] | 0.7179 [0.7004, 0.7358] | 0.5594 [0.5422, 0.5813] |
| boost minus scorecard | 0.0132 [0.0053, 0.0217] | 0.0097 [0.0064, 0.0134] | 0.0194 [0.0128, 0.0267] | 0.0315 [0.0178, 0.0438] |
| boost minus lda       | 0.0166 [0.0082, 0.0248] | 0.0071 [0.0044, 0.0098] | 0.0141 [0.0088, 0.0196] | 0.0195 [0.0079, 0.0296] |

**Probability quality and policy cost (deployed probabilities, locked cutoff)**

| model                 | LogLoss                    | Brier                      | Cost                       |
|:----------------------|:---------------------------|:---------------------------|:---------------------------|
| boost                 | 0.1775 [0.1714, 0.1832]    | 0.0490 [0.0471, 0.0508]    | 0.2121 [0.2024, 0.2218]    |
| scorecard             | 0.1860 [0.1780, 0.1937]    | 0.0499 [0.0480, 0.0517]    | 0.2205 [0.2105, 0.2307]    |
| lda                   | 0.1877 [0.1794, 0.1958]    | 0.0499 [0.0480, 0.0517]    | 0.2208 [0.2108, 0.2303]    |
| boost minus scorecard | -0.0084 [-0.0129, -0.0045] | -0.0009 [-0.0012, -0.0006] | -0.0085 [-0.0129, -0.0038] |
| boost minus lda       | -0.0101 [-0.0156, -0.0055] | -0.0009 [-0.0012, -0.0007] | -0.0087 [-0.0131, -0.0042] |

Intervals are 2.5th–97.5th percentiles over 1,000 paired row bootstraps, conditional on this fitted policy. Differences are boosting minus the named comparator; negative log-loss, Brier and cost differences favor boosting. On 30,000 held-out applicants, boosting minus the LR scorecard improved ranking AP by 0.0132 (paired 95% interval 0.0053 to 0.0217); minus LDA-shrink the gain was 0.0166 (0.0082 to 0.0248). Ranking is measured on pre-calibration scores. Boosting's simulated policy cost differed from the scorecard's by -0.0085 units per applicant (95% interval -0.0129 to -0.0038). The ranking gain is supported on this split. The economic gain is favorable and its interval excludes zero under the assumed costs; without actual exposure, implementation cost and recoveries, production materiality is unproven.

The interpretable champion is fixed a priori in `config.yaml`, not chosen on test: its tuned CV AP is 0.3805, against 0.3813 for the full 16-column LR and 0.3832 for LDA-shrink, all within about one fold SD (0.0091).

**Why ranking uses raw scores.** The deployed LDA-shrink probabilities (isotonic map) take only 92 distinct values on 30,000 test rows and score AP 0.3623; its raw scores take 29,950 values and score AP 0.3880. Measuring the calibrated version would show a 0.0422 boosting advantage where the like-for-like gap is 0.0166.

**Duplicate check.** 138 of 30,000 test rows have an exact feature duplicate in the training fold (the Kaggle file contains repeated rows). Excluding them moves the boosted test AP from 0.4046 to 0.4044 and ROC-AUC from 0.8660 to 0.8657; the comparators are in `duplicate_check.csv`.

![Final ROC and PR](figures/test_ranking.png)

### Decision frontier
A false approval costs five loss units; a false decline costs one. Correct actions cost zero. Perfect PD and fixed costs imply a one-sixth break-even cutoff. Empirical cutoffs can differ: costs are measured on a finite policy partition and calibration is imperfect. We enumerate distinct validation scores (including approve-all and decline-all), keep ties together, then use `TunedThresholdClassifierCV` on the frozen estimator. Here `cv='prefit'` is for the **threshold tuner only**, not the calibrator.

| model     | calibration   |   threshold |   approval |   cost |     AP |    ROC |   Brier |   LogLoss |
|:----------|:--------------|------------:|-----------:|-------:|-------:|-------:|--------:|----------:|
| boost     | raw           |      0.1669 |     0.8959 | 0.2121 | 0.4046 | 0.8660 |  0.0490 |    0.1775 |
| scorecard | isotonic      |      0.1455 |     0.8920 | 0.2205 | 0.3914 | 0.8563 |  0.0499 |    0.1860 |
| lda       | isotonic      |      0.2000 |     0.8868 | 0.2208 | 0.3880 | 0.8590 |  0.0499 |    0.1877 |
| no_age    | raw           |      0.1772 |     0.9031 | 0.2145 | 0.3993 | 0.8619 |  0.0492 |    0.1788 |

AP and ROC in this table are ranking metrics on pre-calibration scores; Brier, log loss, approval and cost use the deployed probabilities and the locked cutoff.

At the 5:1 assumed cost ratio, the validation-selected 0.1669 cutoff approved 89.6% of held-out applicants. The approved group's observed default rate was 3.25%. Mean loss was 0.2121 units per applicant, 36.5% below approve-all (0.3342); reject-all cost 0.9332. These are simulated decisions, not realized loan profits. Across the validation sensitivity sweep, a 2:1 ratio selected 0.3401 while 20:1 selected 0.0463. The [full sweep](../artifacts/tables/cost_sweep.csv) is not a set of alternatives chosen on test.

![Cost vs cutoff](figures/threshold.png)
![Approval and bad rate](figures/frontier.png)

**Decile gains:** sorted descending by PD; tied scores broken by stable row order for equal-sized descriptive groups only. Policy decisions never break score ties.

|   decile |    n |   defaults |   rate |   min_PD |   max_PD |   lift |   cumulative_capture |
|---------:|-----:|-----------:|-------:|---------:|---------:|-------:|---------------------:|
|        1 | 3000 |       1098 | 0.3660 |   0.1734 |   0.8048 | 5.4763 |               0.5476 |
|        2 | 3000 |        362 | 0.1207 |   0.0802 |   0.1734 | 1.8055 |               0.7282 |
|        3 | 3000 |        194 | 0.0647 |   0.0496 |   0.0802 | 0.9676 |               0.8249 |
|        4 | 3000 |        130 | 0.0433 |   0.0338 |   0.0496 | 0.6484 |               0.8898 |
|        5 | 3000 |         85 | 0.0283 |   0.0227 |   0.0338 | 0.4239 |               0.9322 |
|        6 | 3000 |         51 | 0.0170 |   0.0167 |   0.0227 | 0.2544 |               0.9576 |
|        7 | 3000 |         34 | 0.0113 |   0.0128 |   0.0167 | 0.1696 |               0.9746 |
|        8 | 3000 |         21 | 0.0070 |   0.0100 |   0.0128 | 0.1047 |               0.9850 |
|        9 | 3000 |         19 | 0.0063 |   0.0080 |   0.0100 | 0.0948 |               0.9945 |
|       10 | 3000 |         11 | 0.0037 |   0.0060 |   0.0080 | 0.0549 |               1.0000 |

## 5. Interpretability, fairness and business recommendations · 20%
**What the explanation means.** TreeSHAP explains the underlying booster in raw log-odds units, not probability points after calibration. Highest mean absolute contributions: util, severity, age, total_late. Permutation measures AP loss when a transformed feature is broken; correlated inputs can dilute individual importance, and permuting one derived input can create an impossible record. PDP/ICE show marginal responses on transformed axes, not causal recommendations.

![Global SHAP](figures/shap_bar.png)
![Signed contributions](figures/shap_beeswarm.png)
![PDP and ICE](figures/pdp_ice.png)

### Regulatory evidence
| feature        | expected_sign   |     OR |   OR_low |   OR_high |   full_LR_OR |   perm_rank |   SHAP_rank | pdp_shape    | sign_review                   |
|:---------------|:----------------|-------:|---------:|----------:|-------------:|------------:|------------:|:-------------|:------------------------------|
| util           | +               | 1.9856 |   1.9207 |    2.0526 |       1.9134 |      2.0000 |      1.0000 | non-monotone | expected                      |
| age            | -               | 0.7894 |   0.7614 |    0.8185 |       0.8008 |      6.0000 |      3.0000 | decreasing   | expected                      |
| late30         | +               | 1.3798 |   1.3478 |    1.4125 |       1.1108 |     11.0000 |     10.0000 | increasing   | expected                      |
| debt_ratio     | +               | 1.0736 |   1.0420 |    1.1061 |       1.1069 |      5.0000 |      5.0000 | increasing   | expected                      |
| income         | -               | 1.0017 |   0.9703 |    1.0341 |       1.0199 |      9.0000 |      8.0000 | decreasing   | not distinguishable from zero |
| lines          | ?               | 1.1223 |   1.0827 |    1.1633 |       1.1509 |     12.0000 |      6.0000 | increasing   | context dependent             |
| late90         | +               | 1.4066 |   1.3779 |    1.4359 |       0.9909 |     14.0000 |     12.0000 | increasing   | expected                      |
| estate         | ?               | 1.0703 |   1.0346 |    1.1072 |       1.0918 |     13.0000 |      7.0000 | non-monotone | context dependent             |
| late60         | +               | 1.2325 |   1.2063 |    1.2593 |       1.0410 |      8.0000 |     13.0000 | increasing   | expected                      |
| dependents     | +               | 1.0188 |   0.9896 |    1.0489 |       1.0227 |     16.0000 |     14.0000 | increasing   | not distinguishable from zero |
| income_missing | ?               | 0.9775 |   0.9456 |    1.0104 |       0.9709 |     15.0000 |     15.0000 | flat         | context dependent             |
| delinq_unknown | +               | 1.1084 |   1.0930 |    1.1241 |       1.1124 |     10.0000 |     16.0000 | increasing   | expected                      |
| total_late     | +               |        |          |           |       0.6487 |      3.0000 |      4.0000 | increasing   | not in scorecard              |
| severity       | +               |        |          |           |       2.6222 |      1.0000 |      2.0000 | increasing   | not in scorecard              |
| any_late       | +               |        |          |           |       1.1106 |      4.0000 |      9.0000 | increasing   | not in scorecard              |
| debt_proxy     | +               |        |          |           |       0.9221 |      7.0000 |     11.0000 | non-monotone | not in scorecard              |

| feature        | rationale                                                                                                                                                                                                       |
|:---------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| util           | Share of available revolving credit in use. High utilisation signals liquidity stress; the strongest and most intuitive risk driver.                                                                            |
| age            | Proxy for repayment-history length and life stage; default falls from 11.2% (<30) to 3.3% (60+) in training. Age is a restricted attribute in many lending settings, so an age-excluded variant is evaluated.   |
| late30         | Count of 30-59 day late payments in the past two years (placeholder codes 96/98 treated as unknown). Direct repayment-behaviour evidence; more lates should never lower risk.                                   |
| debt_ratio     | Monthly debt payments relative to income, defined only when income is reported (otherwise the field behaves like a raw amount). A higher burden leaves less capacity to repay.                                  |
| income         | Reported monthly income, capped at the training 99.5th percentile. Higher income adds repayment capacity, but its effect is small once debt burden and the reporting flag are in the model.                     |
| lines          | Open credit lines and loans. Ambiguous: very few lines mean a thin history (12.9% default with 0-2 lines in training) while many lines mean more leverage; direction is data-driven.                            |
| late90         | Count of 90+ day late payments (96/98 treated as unknown). The most serious delinquency band and the same event as the target definition.                                                                       |
| estate         | Real-estate loans or lines. Signals asset ownership and also mortgage obligations; not monotone in training (8.3% default with none, 5.2% with one, 6.4% with two or more), so no direction is asserted.        |
| late60         | Count of 60-89 day late payments (96/98 treated as unknown). Same logic as late30 with a more serious delay band.                                                                                               |
| dependents     | Number of dependents (missing values imputed). More dependents reduce disposable income; a weak positive association with default in training.                                                                  |
| income_missing | Flag for income not reported. Non-reporters default slightly less often in training (5.45% vs 6.99%); a data-collection regime marker, not a causal factor.                                                     |
| delinq_unknown | Flag for a delinquency count carrying placeholder code 96/98. Rare (0.18% of training rows) but 52.5% defaulted; a data-quality marker that needs a business owner before use.                                  |
| total_late     | Sum of the three late counts (log scale). Redundant with the individual counts and severity; kept in the boosted model, dropped from the scorecard.                                                             |
| severity       | Weighted late count 1x(30-59) + 2x(60-89) + 3x(90+), log scale. Summarises how serious the repayment history is; redundant with the late counts, so dropped from the scorecard.                                 |
| any_late       | Flag for at least one late payment. Redundant with the late counts; dropped from the scorecard.                                                                                                                 |
| debt_proxy     | Estimated debt amount: ratio x (income + 1) when income is reported, otherwise the raw field. A heuristic that needs external validation; dropped from the scorecard because it duplicates income x debt ratio. |

Odds ratios (scorecard) reference one training SD of the transformed input, not one currency unit or an unscaled flag flip. Intervals are approximate penalized sandwich-Wald intervals conditional on preprocessing and the selected C, not post-selection or causal intervals. `full_LR_OR` is the odds ratio of the 16-column logistic regression: with the redundant aggregates its late-count and total-late odds ratios are unstable, which is why the scorecard omits them. A sign is flagged for review only when its interval excludes 1 in the unexpected direction; `not distinguishable from zero` means the data support no effect either way, and `context dependent` features carry no a-priori direction. `pdp_shape` is the empirical shape of the unconstrained booster's partial dependence (steps below 0.002 PD ignored); `non-monotone` marks where the booster departs from a scorecard-like shape. The [full regulatory table](../artifacts/tables/regulatory.csv) adds definitions, standardized LR/LDA slopes, the challenger's monotone constraints and an unpenalized statsmodels Logit cross-check on independent columns. No monotonic constraint was imposed on the main booster.

| ranking   |   LR_rank |   perm_rank |   SHAP_rank |
|:----------|----------:|------------:|------------:|
| LR_rank   |    1.0000 |      0.3916 |      0.3706 |
| perm_rank |    0.3916 |      1.0000 |      0.6364 |
| SHAP_rank |    0.3706 |      0.6364 |      1.0000 |

These Spearman correlations compare the scorecard's columns, the only features all three methods score. LR ranks absolute conditional coefficients; SHAP averages absolute attribution; permutation evaluates change in AP. Agreement suggests broadly shared signal; differing ranks are not necessarily model errors. In particular, overlapping totals, weights and individual late counts can substitute for one another.

### Individual explanations
| example         |    id |     PD | decline   | thin   |
|:----------------|------:|-------:|:----------|:-------|
| decline         | 94083 | 0.8048 | True      | False  |
| approve         | 11450 | 0.0060 | False     | False  |
| thin_borderline | 96883 | 0.1672 | True      | True   |

[Clear decline](figures/waterfall_decline.png) · [Clear approval](figures/waterfall_approve.png) · [Borderline thin-file](figures/waterfall_thin_borderline.png). See [five real held-out decline examples](../artifacts/tables/reason_examples.csv). Group related positive contributions to avoid reporting three variants of the same delinquency event. Never invent a third adverse reason when fewer than three groups increase the margin. Age is excluded from the printed reasons by policy (it still contributes to the score); pass `exclude=()` to `reasons()` to include it. These are model explanations, not legally validated adverse-action notices.

### Subgroups and drift
| group       |     n |   defaults |   approval |   observed |   mean_PD |    FPR |    FNR |     AP |    ROC |    ECE |   Brier |
|:------------|------:|-----------:|-----------:|-----------:|----------:|-------:|-------:|-------:|-------:|-------:|--------:|
| overall     | 30000 |       2005 |     0.8959 |     0.0668 |    0.0668 | 0.0712 | 0.4359 | 0.4046 | 0.8660 | 0.0029 |  0.0490 |
| thin-file   |  2371 |        312 |     0.7305 |     0.1316 |    0.1293 | 0.2035 | 0.2949 | 0.4325 | 0.8453 | 0.0064 |  0.0905 |
| rest        | 27629 |       1693 |     0.9101 |     0.0613 |    0.0614 | 0.0606 | 0.4619 | 0.3968 | 0.8629 | 0.0033 |  0.0454 |
| <30         |  1717 |        208 |     0.7979 |     0.1211 |    0.1136 | 0.1425 | 0.3654 | 0.4374 | 0.8429 | 0.0151 |  0.0843 |
| 30–44       |  7860 |        746 |     0.8445 |     0.0949 |    0.0935 | 0.1088 | 0.3995 | 0.4346 | 0.8450 | 0.0054 |  0.0675 |
| 45–59       | 10753 |        760 |     0.8912 |     0.0707 |    0.0699 | 0.0742 | 0.4355 | 0.4030 | 0.8498 | 0.0029 |  0.0520 |
| 60+         |  9669 |        291 |     0.9603 |     0.0301 |    0.0333 | 0.0279 | 0.5808 | 0.3092 | 0.8705 | 0.0047 |  0.0243 |
| invalid age |     1 |          0 |     1.0000 |     0.0000 |    0.1238 | 0.0000 |        |        |        | 0.1238 |         |

FPR is decline among nondefaulters; FNR is approval among defaulters. Undefined rates are blank/NaN. The thin-file group comprised 2,371 applicants with AP 0.433 versus 0.397 elsewhere; approval was 73.0% versus 91.0%. Compare prevalence alongside AP before attributing gaps to the model. Small groups need uncertainty estimates before policy changes. Under identical tuning parameters and separately validated calibration/policy, excluding age changed test AP by -0.0053, ROC-AUC by -0.0042, and decision accuracy by +0.40 percentage points. Age exclusion does not remove proxies.

Largest train/test PSI: util, 0.0006. [Every raw field and score](../artifacts/tables/psi.csv) uses train-defined quantile bins, a missing bin and half-count smoothing. This random split tests internal stability only, not drift over time.

### Design decisions and release conditions
|Alternative|Choice|Why|
|---|---|---|
|Accuracy vs AP vs log loss|Tune trees on training-fold AP and the logistic scorecards on log loss|AP rewards useful minority ranking (accuracy would not). The scorecards are probability models read as odds ratios, and their AP is nearly flat in C while log loss is not. Costs are evaluated separately.|
|Choose the interpretable model by CV AP vs fix it a priori|Fix the L2 LR scorecard in `config.yaml`|Its probabilities are natively calibrated, its coefficients are what the regulatory table documents, and its CV AP is within one fold SD of LDA and the full LR.|
|Rank calibrated vs raw scores|Measure ranking on pre-calibration scores|Isotonic ties depress AP and ROC; a monotone calibration map should not change who ranks above whom.|
|Single validation reuse vs disjoint roles|Separate fit, method selection and policy selection|Avoid evaluating a calibration mapping on its fit outcomes.|
|Drop unknowns vs preserve uncertainty|Impute and expose reporting status|Retain thin histories without turning missing into zero.|
|Hard-code decision vs loss sweep|Lock a validation-selected cutoff|Provides an auditable link between assumptions and action.|
|Deploy age-inclusive model vs require review|Research benchmark only|Age is restricted in many lending settings; jurisdiction and proxies need review.|

**Recommendation.** First estimate actual exposure, recoveries and declined-good opportunity cost. Backtest the selected ratio and challenger out of time and on the intended NBFC population. Run a shadow pilot with documented overrides and an appeal path, especially for thin-file or uncertain records. Release only after model-risk, fairness, privacy and legal review; do not present this as regulatory approval.

**Monitoring.** Review inputs, missingness, PSI, approval mix and override reasons monthly. PSI above 0.10 prompts investigation; above 0.25 prompts escalation, not automatic retraining. Once two-year labels mature, review AP, Brier, reliability, costs and segment FPR/FNR by vintage. Investigate a sustained >10% relative AP drop or ECE >0.05 for two adequately sized cohorts, validate a challenger out of time, and require sign-off before replacing the champion. Thresholds are proposed controls, not measured guarantees.

**Limitations.** No true alternative data, verified thin-file status, timestamps, exposure, recoveries, rejected-applicant outcomes or full protected-attribute coverage. One public dataset is not evidence of NBFC transportability. Test intervals omit uncertainty from training, calibration and cutoff selection. Input dependencies limit causal interpretation; group summaries do not certify fairness.
