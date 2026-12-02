# Change log: revision after independent review

This revision responds to a code-and-results review of the previous archive. Every number below is produced by the code in this archive (see `artifacts/`); the full report is `reports/REPORT.md`.

## 1. The headline comparison was inflated and is now corrected
**Problem.** The previous version compared boosting with LDA-shrink *after* an isotonic calibration map. Isotonic regression turns scores into plateaus (92 distinct values on 30,000 test rows), which lowers the AP and ROC of the calibrated scores. The reported boosting gain (+0.0444 AP, interval 0.0365 to 0.0526) was therefore inflated by roughly 2.7 to 3.4 times (the like-for-like gaps are 0.013 to 0.017).
**Fix.**
* The interpretable champion is fixed a priori in `config.yaml`: an L2 logistic-regression scorecard. LDA-shrink stays as a second comparator because the syllabus asks for LR and LDA against boosted trees.
* AP, ROC, Gini and KS are measured on *pre-calibration* scores for every model. Log loss, Brier, ECE, decisions and cost use the deployed, calibrated probabilities.
* Paired bootstrap intervals now cover ranking, probability quality **and policy cost** (previously there was no interval for the cost gap).

**Now.** Boosting minus the LR scorecard: AP +0.0132 (95% interval +0.0053 to +0.0217); policy cost -0.0085 (-0.0129 to -0.0038) units per applicant. Boosting minus LDA-shrink: AP +0.0166 (+0.0082 to +0.0248). The direction of the conclusion is unchanged (boosting ranks better and is cheaper under the assumed 5:1 costs) but its size is much smaller. `reports/REPORT.md` section 4 shows the isotonic effect explicitly (deployed LDA-shrink: 92 distinct scores, AP 0.3623; raw scores: 29,950 values, AP 0.3880).

## 2. Notebooks now contain live code
The five notebooks previously only displayed saved tables. They now run 40-55 lines of live code each on the training/validation rows (pipeline fitting and inspection, the model ladder, imbalance effects, calibration, the cost cutoff, SHAP, reason codes, subgroup rates) and read the saved ledger only for the full-run evidence. Nothing in them tunes on test outcomes. Reusable calibration helpers moved to `src/credit/policy.py`.

## 3. Tuning is no longer a token search
Random-search budgets went from 4 candidates per model to LR 20, LR-scorecard 20, RF 8, LightGBM 24, over wider spaces (see `artifacts/search.json`). The logistic regressions are now tuned on log loss rather than AP: AP is almost flat in C (a spread far below the fold SD) and an AP-optimal C over-shrinks the odds ratios (util OR about 1.5 instead of about 2.0 per SD) for a gain inside the noise.

## 4. Regulatory documentation is substantive
* One business rationale per feature (the previous table repeated one sentence for all 16).
* A 12-column **LR scorecard** drops `total_late`, `severity`, `any_late` and `debt_proxy`. In the 16-column LR those aggregates made late-count odds ratios unstable (some below 1); the scorecard's signs are stable. Both sets of odds ratios are shown side by side (`full_LR_OR`).
* The sign review is interval-aware (flag only when the interval excludes 1 in the unexpected direction), and `pdp_shape` records the booster's empirical partial-dependence shape.
* New benchmark rows: Elastic Net LR, the scorecard, and a **monotone-constrained LightGBM** (CV AP 0.3922 against 0.3965 unconstrained).

## 5. Housekeeping
* README no longer contradicts the archive: the Kaggle CSV is included for convenience (git-ignored; remove before public sharing), and the supported Python is 3.10+ (final run: Python 3.12).
* Reason codes never print age (a restricted attribute in many lending settings); `predict.py` adds a `data_flags` column (ages <= 0, 96/98 delinquency codes and missing income are made visible).
* Duplicate check: test rows with an exact feature duplicate in the training fold are counted and the effect on AP/ROC is reported (`duplicate_check.csv`).
* `__pycache__` and `.pyc` files removed from the archive.
* Tests grew from 9 to 14 (flags, age-free reasons, monotone-constraint alignment and behaviour, scorecard signs, ranking-on-raw-scores).

## Not changed
Data, split (seed 42, 60/20/20), cost matrix (5:1) and the overall pipeline design are as before. The cost ratio is an assumption, not a measured lender cost.
