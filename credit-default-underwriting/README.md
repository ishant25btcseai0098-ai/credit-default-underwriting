# Credit default & micro-loan underwriting

A reproducible educational experiment using **Give Me Some Credit**, not a live loan approval service. Start with [the report](reports/REPORT.md), then the [model card](reports/MODEL_CARD.md) and [viva guide](reports/VIVA_PREP.md). [CHANGELOG.md](CHANGELOG.md) lists what changed in this revision. The archive includes the trained bundle, executed notebooks and, for convenience, the original Kaggle `cs-training.csv` under `data/raw/` (git-ignored; remove it before sharing the repository publicly, because the competition data carry their own terms).

## Reproduce
Use a clean Python 3.10+ environment (the final run recorded in `artifacts/metadata.json` used Python 3.12 on 64-bit Linux with a single CPU core; LightGBM needs the OpenMP runtime). From this directory:

```sh
pip install -r requirements.txt
# data/raw/cs-training.csv is already included; if you replace it, keep the original headers.
python scripts/train.py
python -m pytest -q
```

The script refuses to substitute data. It reruns the split, train-only audit, preprocessing proof, full CV benchmark, tuning, calibration, locked evaluation, explanation and documentation. The five notebooks run live code on the training/validation rows (pipelines, the model ladder, calibration, the cost cutoff, SHAP, subgroup rates) and read the saved ledger for the full-run evidence, so opening them in order does not retune on test. Timing depends on CPU; the recorded search times are in `artifacts/search.json`. Small floating-point differences across platforms are possible. No cloud services or secrets are required.

## Dashboard

The Streamlit app reads the saved artifacts and reports only; it never retrains or changes the
threshold.

![Dashboard overview](reports/figures/dashboard_overview.png)

From this directory:

```sh
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py          # opens on http://localhost:8501
python -m pytest dashboard/test_dashboard.py -q   # 97 automated checks
python dashboard/smoke_test.py                    # 80 end-to-end checks
```

Deployment (Streamlit Community Cloud, Render or Hugging Face Spaces), post-deploy checks and
the free-tier caveats are in [dashboard/DEPLOY.md](dashboard/DEPLOY.md); the full audit and
release gate are in [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md). `data/raw/` is
git-ignored, so a fresh clone has no CSV: all ten pages still load, and Data & EDA offers an
in-page upload for its row-level chart.

## Batch inference
```sh
python scripts/predict.py applicants.csv --output decisions.csv
python scripts/predict.py applicants.json --output decisions.csv
```
Use the **ten original Kaggle predictor names**. JSON input is an array of objects. Preserve missing values as CSV blanks or JSON null. Output preserves input order. PD is two-year serious delinquency probability; `PD >= threshold` means decline in this *simulated* policy. Up to three positive, grouped TreeSHAP factors are returned only for declined rows, not invented to fill a quota. Age is never printed as a reason (it still contributes to the score; `reasons(..., exclude=())` includes it). A `data_flags` column (JSON list) makes data-quality handling visible: ages ≤ 0 and 96/98 delinquency codes are treated as missing, and missing income is flagged. Applicants cannot act on every feature; these are explanatory research labels, not compliant adverse-action notices. Only load trusted joblib files. External Python consumers must put `src/` on their import path before loading `artifacts/model.joblib`.

## Repository map and rubric checklist
| Criterion | Evidence |
|---|---|
|1 · formulation and split|`src/credit/data.py`; notebook 01; report §1; `tables/split.csv`, `eda.csv`, `default_by_feature.csv`, `vif.csv`|
|2 · preprocessing|`src/credit/features.py`, `pipelines.py`; notebook 02; report §2; `pipeline_checks.json`; fold-scope test|
|3 · algorithmic progression|`src/credit/evaluate.py`, `pipelines.py` (LR, LR-scorecard, L1, Elastic Net, LDA, tree, forest, LightGBM, monotone LightGBM); notebook 03; report §3; `tables/cv.csv`, `lda_normality.csv`|
|4 · validation and economics|`scripts/validation.py`, `src/credit/policy.py`, `src/credit/costs.py`; notebook 04; report §4; search ledger, paired intervals, cost sweep and deciles|
|5 · explanation and recommendations|`src/credit/explain.py`, `fairness.py`, `psi.py`; notebook 05; report §5; regulatory table, SHAP, reasons, segment and PSI tables|

All table paths above are under `artifacts/`. `artifacts/metrics.json` archives numeric tables and summaries; `metadata.json` records provenance. `reports/figures/` contains the underlying PNGs. `scripts/reporting.py` renders measured values into the documents. `scripts/train.py` is the reproduction entry point; `tests/` includes both CSV and JSON CLI round trips. A WoE scorecard is not part of this project. The Streamlit dashboard in `dashboard/` is: it reads only the saved artifacts and reports (see `dashboard/README.md`).

## Method notes
* **Interpretable champion.** `config.yaml` fixes `interpretable: LR-scorecard` before any test evaluation: an L2 logistic regression on 12 columns (the redundant aggregates `total_late`, `severity`, `any_late` and the `debt_proxy` are dropped because they destabilise coefficient signs). LDA-shrink is reported as a second comparator.
* **Ranking vs. probabilities.** AP, ROC, Gini and KS are computed on *pre-calibration* scores. Isotonic calibration merges scores into plateaus (ties), which lowers the AP and ROC of the calibrated scores without changing who ranks above whom. Log loss, Brier, ECE, decisions and cost use the deployed, calibrated probabilities.
* **Tuning.** Random search with the candidate budgets in `config.yaml` (scored by 5-fold CV on the training rows only). Tree models are selected on AP; the two logistic regressions on log loss, because their slopes are read as odds ratios and AP is nearly flat in the regularisation strength. The full ledger is `artifacts/tables/search.csv`.

## Measured result
At the 5:1 assumed cost ratio, the validation-selected 0.1669 cutoff approved 89.6% of held-out applicants. The approved group's observed default rate was 3.25%. Mean loss was 0.2121 units per applicant, 36.5% below approve-all (0.3342); reject-all cost 0.9332. These are simulated decisions, not realized loan profits. On 30,000 held-out applicants, boosting minus the LR scorecard improved ranking AP by 0.0132 (paired 95% interval 0.0053 to 0.0217); minus LDA-shrink the gain was 0.0166 (0.0082 to 0.0248). Ranking is measured on pre-calibration scores. Boosting's simulated policy cost differed from the scorecard's by -0.0085 units per applicant (95% interval -0.0129 to -0.0038). The ranking gain is supported on this split. The economic gain is favorable and its interval excludes zero under the assumed costs; without actual exposure, implementation cost and recoveries, production materiality is unproven.
