# Credit default underwriting dashboard

A Streamlit app that puts the saved `credit-default-underwriting` artifacts in front of a
reviewer: score one applicant, score a file, compare the models, audit calibration and cost,
inspect SHAP explanations, review segment diagnostics, browse the data and read the
documentation.

> ⚠️ **Educational simulation – not for real lending decisions.**
> The data are Kaggle *Give Me Some Credit*, not a lender portfolio. Nothing here is legal,
> fair-lending or profitability advice.

The ML code is untouched. The dashboard loads `artifacts/model.joblib`,
`artifacts/linear.joblib` and the pre-computed JSON/CSV/PNG evidence, and calls the
project's own `scripts/predict.py` for scoring.

---

## Quick start

From the **project root** (`credit-default-underwriting/`):

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

Streamlit prints a local URL (usually <http://localhost:8501>). The app runs from any
working directory because every path is resolved relative to the project root.

Run the automated checks (no browser needed):

```bash
python -m pytest dashboard/test_dashboard.py -q   # 97 focused tests
python dashboard/smoke_test.py                    # 80 end-to-end checks
```

It loads both model bundles, scores three preset applicants, reads every JSON/CSV artifact,
validates good and bad uploads, re-prices the cost curve, builds the gauge and waterfall, runs
all ten pages through `streamlit.testing`, and drives the single-applicant form (preset →
submit → live what-if).

---

## Layout

```
dashboard/
├── app.py                  # navigation + page chrome
├── utils.py                # cached loaders, scoring, charts, formatting
├── smoke_test.py           # automated end-to-end checks
├── requirements.txt        # project pins + streamlit + plotly
├── .streamlit/config.toml  # theme / headless defaults
├── README.md
└── pages/
    ├── overview.py
    ├── scoring.py
    ├── batch.py
    ├── comparison.py
    ├── calibration.py
    ├── explainability.py
    ├── fairness.py
    ├── data_eda.py
    ├── monitoring.py
    └── documentation.py
```

---

## Demo script for the viva

### 1. "Good applicant" preset (approved)

| Field | Value |
|---|---|
| Revolving utilisation | 0.15 |
| Age | 45 |
| 30–59 / 60–89 / 90+ delinquencies | 0 / 0 / 0 |
| Debt ratio | 0.25 |
| Monthly income | 8,000 |
| Open credit lines | 12 |
| Real-estate loans | 1 |
| Dependents | 1 |

Result: **PD ≈ 1.31%**, **APPROVE**, no adverse reasons, no data flags.

### 2. "Risky applicant" preset (declined) — best screenshot

| Field | Value |
|---|---|
| Revolving utilisation | 0.95 |
| Age | 29 |
| 30–59 / 60–89 / 90+ delinquencies | 4 / 1 / 2 |
| Debt ratio | 1.8 |
| Monthly income | 2,200 |
| Open credit lines | 5 |
| Real-estate loans | 0 |
| Dependents | 3 |

Result: **PD ≈ 64.91%**, **DECLINE**, three adverse factors (delinquency history, revolving
use, debt relative to income), and a waterfall that shows how the margin builds from the
baseline. Point out that **age is not printed** even though it is a model input.

### 3. "Thin-file borderline" preset (just over the line)

Two open lines, no real-estate loan, income and dependents not reported, one 30–59 day late
payment: **PD ≈ 18.18%** against a **16.69%** threshold → **DECLINE**, with the
`income_missing` data-quality flag. This is the case to discuss when asked about thin files
and missing-data handling.

### 4. What-if

Drag the risky applicant's utilisation from 0.95 to 0.10 and watch the gauge, badge and
what-if metric update live. Use it to make the point that reason codes are not causal and do
not promise approval.

### 5. Batch

Download the template, upload it unchanged, and show the decisions table, PD histogram and
`decisions.csv` download. Four rows: good, risky, thin-file and a row with delinquency code
96 plus missing income to demonstrate the data-quality flags.

---

## What each page demonstrates

| Page | What to say in the viva |
|---|---|
| **Overview** | Headline test metrics (ROC 0.866, Gini 0.732, KS 0.579, AP 0.405, Brier 0.049, ECE 0.003), 89.6% approval, simulated cost 0.2121 vs 0.3342 approve-all and 0.9332 reject-all. Dataset facts and the sealed test split. |
| **Single applicant** | The full decision path: 10 inputs → calibrated PD → threshold rule → reasons + flags. Gauge, badge, policy economics (`5×PD` vs `1−PD`), grouped SHAP waterfall, live what-if, three presets. |
| **Batch scoring** | Same validation as `predict.py` (missing columns, non-numeric, infinite, negative), chunked scoring with progress, summary stats, PD histogram with the threshold, downloadable `decisions.csv` and sample template. |
| **Model comparison** | Test table and grouped/radar charts for boost, scorecard, LDA and no-age; CV means ± SD from five folds; paired bootstrap intervals and boost-minus-challenger differences; learning curves. |
| **Calibration & threshold** | Reliability diagram (raw vs sigmoid vs isotonic) from the report, ECE table, locked policy per model, and a cost-ratio slider (2–20) that re-prices the saved validation curve, marks the cost-optimal threshold, the locked 0.1669 policy, approval rate and approved-bad rate. Gains/lift and cumulative capture. |
| **Explainability** | Global SHAP bar and beeswarm, PDP/ICE, the three saved waterfalls (approve / decline / thin-borderline), reason-code examples, and the regulatory sign review with odds ratios, SHAP ranks and monotone constraints. |
| **Fairness & segments** | Thin-file and age-band approval, FPR, FNR, ECE and AP; the explicit warning that excluding age is **not** proof of fairness; the age-excluded challenger's AP/ROC cost. |
| **Data & EDA** | Class balance, distributions by outcome, missingness, Spearman correlation heatmap, VIF, default rate by feature bin, outlier/placeholder notes (96/98 codes, utilisation >1000, invalid ages), split provenance. Summary numbers come from `artifacts/`; on a fresh clone without `data/raw/cs-training.csv` the page stays usable and offers an upload for the row-level distribution and duplicate count. |
| **Monitoring** | PSI per feature and for the PD score against the 0.10 / 0.25 thresholds, colour-coded status, and the model card's monthly checks, escalation and retraining rules. |
| **Documentation** | MODEL_CARD.md, REPORT.md and VIVA_PREP.md in tabs, with the intended-use banner and a map from every figure to its artifact. |

---

## Where the numbers come from

| Source | Used for |
|---|---|
| `artifacts/model.joblib` | calibrated champion, raw booster, locked threshold |
| `artifacts/linear.joblib` | LR scorecard, full LR, shrunken LDA |
| `artifacts/results.json`, `metadata.json`, `eda.json` | headline metrics, run provenance, data notes |
| `artifacts/tables/*.csv` | comparison, CV, calibration, cost, gains, segments, PSI, VIF, correlations, reasons, regulatory |
| `reports/figures/*.png` | SHAP, reliability, threshold, PDP/ICE, waterfalls, learning curves |
| `data/raw/cs-training.csv` | EDA page only (read once and cached; git-ignored, optional upload when absent) |

`validation_cost_curve.csv` was produced at a fixed 5:1 ratio. The ratio slider re-prices
those same decisions from the per-threshold approval rate and approved-bad rate:

```
cost = (ratio × approved_defaults + declined_good) / applicants
```

At 5:1 the re-priced value reproduces the saved curve to within rounding (checked by the
smoke test).

---

## Assumptions made while building

- **Cost ratio stays 5:1** for decisions and badges; the slider is an analysis tool, not a
  new production policy.
- **Age is never displayed** in reasons or waterfalls, even though it is a model input; it
  is folded into "Other factors" in the local waterfall so the total margin stays honest.
- **Missing values** are represented by empty widgets: income/dependents checkboxes, and a
  "delinquency record unknown" checkbox that feeds the 96 placeholder code to the pipeline,
  exactly as the raw data does.
- **Calibration curves** are shown from the saved report figure; the dashboard does not
  re-fit calibrators. Calibration *metrics* are read from `calibration.csv`.
- **No retraining, no threshold changes**: the app only performs inference with the saved
  bundles.
- **Pre-computed evidence** is preferred over recomputation; the only live calculations are
  scoring, SHAP for the on-screen applicant, and re-pricing the cost curve at a chosen ratio.

---

## Troubleshooting

- **`Missing required columns` on upload** – use the template; column names must match the
  ten Kaggle fields exactly.
- **`Infinite or negative credit fields are invalid`** – same rule as `scripts/predict.py`;
  clean the file before scoring.
- **First page load is slow** – the 150k-row CSV and the model bundle are cached for the
  session (`st.cache_data` / `st.cache_resource`); the EDA page is the only one that reads it.
- **Data & EDA shows an upload box** – `data/raw/` is git-ignored, so a fresh clone has no CSV.
  Upload `cs-training.csv` to draw the row-level distribution; every other chart and number on
  the page still works.
- **Deployment** – start with [DEPLOY.md](DEPLOY.md); it covers the three supported hosts, the
  required files and the post-deploy checks.
- **Matplotlib/Shap import errors** – install the dashboard requirements, which include the
  project's pinned `shap`, `matplotlib` and `statsmodels`.
