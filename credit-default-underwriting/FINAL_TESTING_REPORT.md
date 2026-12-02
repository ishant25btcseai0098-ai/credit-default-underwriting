# FINAL_TESTING_REPORT.md

**Project:** Credit Default Underwriting Dashboard
**Scope:** full end-to-end audit of the Streamlit dashboard and the ML artifacts it serves
**Date of audit:** 2026-12-02
**Environment:** Python 3.12.3, Linux (64-bit), single CPU, project-local venv, Streamlit 1.68.0, Plotly 6.9.0, pandas 2.2.3, scikit-learn 1.6.1, LightGBM 4.6.0, SHAP 0.49.1

Everything below was executed on this machine. Nothing is reported as passing that was
not actually run. Where a check could not be run (Docker build, live cloud deploy), it is
marked **NOT TESTED** with the reason.

---

## 1. Project overview

A reproducible credit-risk experiment on the public Kaggle *Give Me Some Credit* data, with a
ten-page read-only Streamlit dashboard on top of the saved artifacts.

- **Data:** 150,000 rows, 10 predictors, 6.68% two-year serious-delinquency rate.
- **Splits:** stratified 90,000 / 30,000 / 30,000 (train / validation / test), seed 42, index
  hashes recorded in `artifacts/tables/split.csv`.
- **Champion:** LightGBM on engineered features, raw probability mapping, locked threshold
  **0.16694507533312228**, cost assumption **5:1**.
- **Held-out test:** ROC-AUC 0.8660, Gini 0.7321, KS 0.5789, AP 0.4046, Brier 0.0490,
  ECE 0.0029, approval 89.59%, approved-bad rate 3.25%, simulated cost 0.2121 per applicant
  (approve-all 0.3342, decline-all 0.9332).
- **Dashboard architecture:** `dashboard/app.py` (page config, sidebar, `st.navigation`) +
  ten page modules in `dashboard/pages/` + `dashboard/utils.py` (paths, cached loaders,
  scoring via the project's own `scripts/predict.py`, SHAP grouping, chart builders).
  No ML code is duplicated or modified; every number comes from `artifacts/` or `reports/`.

---

## 2. Files inspected

**101 files** (excluding `.venv`, `__pycache__`, `.pytest_cache`), ~5,700 lines of Python.

| Area | Contents |
|---|---|
| `dashboard/` | `app.py`, `utils.py` (559 lines), 10 pages, `smoke_test.py`, `test_dashboard.py`, `README.md`, `DEPLOY.md`, `requirements.txt`, `.streamlit/config.toml` |
| `src/credit/` | `data.py`, `features.py`, `pipelines.py`, `evaluate.py`, `costs.py`, `policy.py`, `explain.py`, `fairness.py`, `psi.py` |
| `scripts/` | `train.py`, `validation.py`, `predict.py`, `reporting.py` |
| `artifacts/` | 7 JSON ledgers, 24 CSV tables, `model.joblib`, `linear.joblib` |
| `reports/` | `REPORT.md`, `MODEL_CARD.md`, `VIVA_PREP.md`, 12 figures |
| repo root | `README.md`, `CHANGELOG.md`, `config.yaml`, `requirements.txt`, `Dockerfile`, `render.yaml`, `Procfile`, `.dockerignore`, `.streamlit/config.toml`, `.gitignore` |
| `tests/`, `notebooks/`, `data/raw/` | project test suite, 5 executed notebooks, Kaggle CSV |

No broken imports: `python -m compileall dashboard scripts src tests` passes, and every module
imports cleanly in the venv.

---

## 3. Pages tested

All ten pages, twice: through Streamlit's `AppTest` harness, and by clicking the real sidebar
in a browser against the running server (headings, chart counts, tables, images, traceback scan).

| # | Page | Route | Result |
|---|---|---|---|
| 1 | Overview | `/` | **PASS** — 8 KPIs, cost chart, 2 tables, expander |
| 2 | Single applicant scoring | `/scoring` | **PASS** — gauge, badge, reasons, flags, SHAP waterfall, what-if |
| 3 | Batch scoring | `/batch` | **PASS** — template download, upload, summary, table, histogram, CSV download |
| 4 | Model comparison | `/comparison` | **PASS** — 6 charts, test table, CV toggle, interval selector |
| 5 | Calibration & threshold | `/calibration` | **PASS** — reliability figure, cost-ratio slider, gains/lift |
| 6 | Explainability | `/explainability` | **PASS** — 3 image tabs, 3 waterfall tabs, reason cards, regulatory table |
| 7 | Fairness & segments | `/fairness` | **PASS** — segment table, 4 charts, age-band expander |
| 8 | Data & EDA | `/data_eda` | **PASS** — 6 charts, 2 selectors, missingness, VIF, stats table |
| 9 | Monitoring | `/monitoring` | **PASS** — PSI chart, status table, guidance cards |
| 10 | Documentation | `/documentation` | **PASS** — 3 report tabs, 10 figures, no dead links |

No blank pages, no runtime exceptions, no failed navigation. Every page shows the disclaimer
banner.

---

## 4. Automated tests

| Suite | Command | Result |
|---|---|---|
| Dashboard suite (new) | `python -m pytest dashboard/test_dashboard.py -q` | **97 passed** (pytest 9.0.3) |
| Project suite | `python -m pytest tests/test_project.py -q` | **14 passed** |
| Smoke test | `python dashboard/smoke_test.py` | **80 checks passed** |
| Byte-compile | `python -m compileall dashboard scripts src tests` | **OK** |

The new `dashboard/test_dashboard.py` covers artifact readability, model bundles, presets,
boundary/invalid inputs, batch validation (missing/negative/non-numeric/duplicate/extra/blank
columns, all-missing rows), the re-priced cost curve, chart builders, all ten pages, navigation,
the preset→submit→what-if interaction, and report rendering.

---

## 5. Passed tests (highlights)

**Application**
- All ten pages render; sidebar navigation works; page routes resolve.
- All charts and tables render (Plotly figures, `st.dataframe`, saved PNGs).
- Filters and selectors work: metric multiselect, CV toggle, calibration view, interval metric,
  EDA feature selectors, batch PD/decision filters.
- Scoring form: presets load, submit rescores, what-if sliders re-score live.
- Download buttons present and produce the documented files.

**Single applicant**
- Good preset: PD **1.31%**, APPROVE, no flags, no reasons.
- Risky preset: PD **64.91%**, DECLINE, 3 adverse factors, none mentioning age.
- Thin-file preset: PD **18.18%**, DECLINE, `income_missing` flag.
- Age 0 → scored with `invalid_age_treated_as_missing` flag (not rejected).
- 96/98 codes → `delinquency_placeholder_96_98_treated_as_unknown` flag.
- Missing income (`None` and `NaN`) score identically and flag `income_missing`.
- Negative or infinite values → clean `ValueError`, surfaced as a page error, never a crash.
- Utilisation 1e6 accepted and capped by the pipeline (tail handling works).
- All probabilities bounded in [0, 1]; decision = PD ≥ 0.166945…

**Batch**
- Template (4 rows) validates and scores; download present.
- Valid CSV via the browser: *"Validated 4 applicants · 10 required columns present"*, 2 approved
  / 2 declined, mean PD 21.93%, 2 flagged rows, `decisions.csv` download available.
- JSON upload (same 4 rows) validates and scores identically.
- Missing column (`age`) → *"Validation failed — nothing was scored"*, no traceback.
- Negative `DebtRatio` → rejected with the column named.
- Non-numeric value → rejected.
- Extra columns allowed and preserved in the output; `age.1`-style duplicates ignored.
- Headers-only file → "no rows" warning, no crash.

**ML**
- Champion bundle loads (`calibrated`, `base`, `threshold`); linear bundle loads
  (`scorecard`, `full`, `lda`).
- Feature order matches training exactly: transformed columns == `booster_.feature_name()`
  (16 features).
- Threshold behaviour verified end-to-end on presets and on 30,000-row artifacts.
- Saved metrics are internally consistent: `test.csv` boost row matches the overview numbers,
  splits sum to 150,000, approved-bad rate 3.2519% ≈ the "3.25%" caption, accuracy 0.90447 ≈
  "90.4%", 3-decile capture 82.5% matches the calibration caption.
- No leakage signals: ROC 0.866 / AP 0.405 are plausible for this dataset, not ~0.99;
  `duplicate_check.csv` shows metrics change by <0.0005 when train-duplicated rows are removed.
- SHAP grouping is faithful: grouped contributions plus base equal the booster margin; age is
  removed from the display but folded into "Other factors" so totals stay honest.

**Data**
- Raw CSV present, 150,000 × 11, columns as documented, no modification made.
- Verification table matches expected row count, prevalence and missingness.
- Duplicate-row audit present (`duplicate_check.csv`).

---

## 6. Bugs discovered and fixed

| # | Bug | Severity | Evidence | Fix |
|---|---|---|---|---|
| 1 | **Data & EDA crashed** with `FileNotFoundError` when `data/raw/cs-training.csv` is absent | High for deployment (the file is git-ignored, so a fresh clone/Streamlit Cloud deploy hits it) | Removed the file and ran the page: full traceback, no content | Page now checks `RAW_CSV.is_file()` and shows an explanatory `st.error` naming the path, the reason and which pages still work; `st.stop()` prevents the traceback |
| 2 | **Batch validation could crash** on a frame with duplicate column names (`ValueError: truth value of a Series is ambiguous`) | Medium | Direct call with `pd.concat([tpl, tpl[["age"]]], axis=1)` | `validate_frame` now detects duplicated headers and returns *"Duplicate column name(s): …"* instead of raising. (CSV files are auto-renamed by pandas, so the UI could not reach it — this is a robustness fix, verified by test) |
| 3 | **pandas `FutureWarning`** on every template build (concat with all-NA columns) — a future hard break | Low | Warning printed by `sample_batch_template()` | Template is now built in a single `DataFrame(rows + [unknown])`; retested with `-W error::FutureWarning`: clean, dtypes stay numeric |
| 4 | **Documentation page showed broken images and dead links** — the reports use relative paths (`figures/*.png`, `../artifacts/...`) that are not app routes | Medium (visible in the viva) | Browser: images failed to load, links pointed at non-existent routes | New `utils.prepare_report()` inlines report images as data URLs and renders other relative links as ``text (`path`)``; cached. Browser re-check: **10/10 images embedded, 0 relative links, 0 tracebacks** |
| 5 | **README stated "a web app is not part of this project"** — false since the dashboard exists | Low (documentation) | `README.md` repository map | Sentence corrected to describe the dashboard |
| 6 | **No upload size cap** (framework default 200 MB) | Low (abuse/DoS hardening) | Config inspection | `maxUploadSize = 50` added to the root Streamlit config used by hosted deployments |

After each fix the affected checks were rerun: `pytest` (111 passing), `smoke_test.py` (80
checks), and the browser flow for the fixed page.

---

## 7. Warnings (working, but worth knowing)

1. **Data & EDA and the raw CSV** — **RESOLVED (2026-12-02).** `data/raw/*` is git-ignored on
   purpose (Kaggle terms), so a clone has no raw file. The page now reads every summary number
   from `artifacts/` and offers an in-page upload of `cs-training.csv` for the row-level
   distribution chart and duplicate count. Verified both with and without the file; regression
   test `test_data_page_survives_missing_raw` covers the no-data path.
2. **Two Streamlit configs** (`./.streamlit/config.toml` and `dashboard/.streamlit/config.toml`).
   Hosts run from the repo root, so the root one wins; the dashboard copy is only used when
   running from inside `dashboard/`. Harmless, slightly redundant.
3. **Hardcoded figures on Overview / Calibration** — **RESOLVED (2026-12-02).** Every quoted
   number is now computed at render time from `segments.csv`, `split.csv`, `verification.csv`,
   `test.csv`, `calibration.csv`, `gains.csv` and `config.yaml`. Rendered values verified
   identical: 3.25%, 90.4%, 36.5%, 82.5%, 7,120, 150,000 / 10, 90,000 / 30,000 / 30,000,
   19.8%, 2.6%, ECE 0.0029, 30,000 / 12 / 1,000.
4. **Unused helpers** `utils.money()` and `utils.status_pill()` — **RESOLVED (2026-12-02).**
   Both deleted; a repository-wide grep finds no remaining references and all suites pass.
5. **`pytest` 8.4.1 advisory** (PYSEC-2026-1845) — **RESOLVED (2026-12-02).** Pinned to
   `pytest==9.0.3`; the full suite passes on it and `pip-audit` reports **no known
   vulnerabilities**.
6. **Age remains a model input** in the champion benchmark (never printed as a reason). This is a
   documented design decision, not a defect; it carries legal implications for real lending.
7. **Flash of empty frame on cold start** is normal Streamlit behaviour; a 1–2 s first render was
   measured, not an error.

---

## 8. Remaining issues

| Issue | Status |
|---|---|
| Docker image build/run | **NOT TESTED** — no Docker daemon in this environment. `Dockerfile` reviewed; the exact `CMD` pattern (`--server.port=${PORT:-8501}`) was executed locally with `PORT=3001` and served health 200 |
| Live deployment to Streamlit Community Cloud / Render / Hugging Face | **NOT TESTED** — requires an account and a repository owner action; no deployment was performed |
| Batch scoring beyond 1,000 rows in the UI | **NOT TESTED** at full scale (chunked 500/row progress path exercised at 1,000 rows; 20k-row warning branch not exercised) |
| Browser download *files* (template / decisions) | WARNING — buttons and generated CSV payloads verified; the actual browser download was not saved to disk |
| `pytest` advisory | **Resolved** — 9.0.3, `pip-audit` clean |
| No automated visual regression tests | Out of scope; layout was inspected page by page instead |

---

## 9. ML model validation results

| Check | Result |
|---|---|
| Bundle loads, keys `calibrated`/`base`/`threshold` | **PASS** |
| Feature order vs training (`HEADERS` → pipeline → booster) | **PASS** — exact match, 16/16 |
| Prediction bounds | **PASS** — all probabilities in [0, 1] |
| Threshold decision rule (PD ≥ 0.166945…) | **PASS** — matches `scripts/predict.py` on every test |
| Missing / placeholder / invalid-value handling | **PASS** — imputed or flagged, never silently coerced |
| Calibration honesty (ECE 0.0029, Brier 0.0490) | **PASS** — consistent with reliability figure |
| Data leakage | **PASS (no evidence found)** — disjoint split indices asserted; duplicate-row sensitivity <0.0005 ROC; performance plausible |
| SHAP explanations (global figures, local waterfall, reason codes) | **PASS** — grouped contributions reconcile to the model margin; age excluded from text by policy |
| Reproducibility signals | **PASS** — seed 42, data sha256 recorded, split hashes present |

---

## 10. Performance results (measured)

| Operation | Time |
|---|---|
| Server cold start to healthy (`/_stcore/health` 200) | **2 s** |
| `import utils` (includes sklearn/LightGBM/SHAP) | 1.90 s |
| Model bundle load (cached once) | 0.59 s |
| First single-applicant score (cold, includes interpretors) | 1.04 s |
| Warm single-applicant score | **3.9 ms** |
| Batch scoring | **0.16 ms/row** (1,000 rows in 0.16 s) |
| Raw CSV load (150k rows) | 0.17 s, then 0.015 s from cache |
| Page render (AppTest, warm) | overview 0.27 s, comparison 0.41 s, calibration 0.56 s, data_eda 0.58 s, explainability 0.29 s, fairness 0.31 s, monitoring 0.26 s, documentation 0.30 s, scoring 1.35 s, batch 3.17 s (cold template/scoring) |

Caching is used correctly: `st.cache_resource` for both bundles, `st.cache_data` for JSON, tables,
raw CSV, report text and `score_frame` (64 entries). No unnecessary re-computation was found;
the score is memoised per frame, and the cost slider re-prices saved decisions rather than
re-scoring. The only repeated cost is the 1.1 MB inlined Documentation report, computed once per
session thanks to caching.

---

## 11. Security findings

| Check | Result |
|---|---|
| Hardcoded API keys / tokens / passwords | **PASS** — none. Grep over all `.py/.md/.yaml/.toml/.txt` found only prose uses of "token" |
| Secrets in config or git | **PASS** — no `.env`, no credentials; `.gitignore` covers `.venv`, caches, `data/raw` |
| Sensitive data exposure | **PASS** — data are public, anonymised Kaggle rows used as row indices; no names, emails or IDs exist to expose |
| Unsafe file uploads | **PASS (hardened)** — CSV/JSON only, parsed with pandas, never executed; malformed files rejected before scoring; size capped at 50 MB |
| Path traversal via upload | **PASS** — uploads are read in memory; no path is built from user input |
| Unsafe deserialisation | **WARNING (documented)** — `joblib.load` on local trusted artifacts, exactly as the project README warns; never load untrusted `.joblib` |
| Dependency vulnerabilities | **PASS** — `pip-audit`: no known vulnerabilities after the `pytest` 9.0.3 bump |
| Auth / access control | **N/A by design** — read-only educational app, no accounts, no personal data |

---

## 12. Deployment readiness

| Item | Status |
|---|---|
| `requirements.txt` (root) | **PASS** — pins resolve in a clean venv; includes `streamlit==1.68.0`, `plotly==6.9.0` |
| `dashboard/requirements.txt` | **PASS** — `-r ../requirements.txt` + Streamlit/Plotly |
| Python version compatibility | **PASS** on 3.12.3; code uses `from __future__ import annotations`, no 3.13-only syntax |
| Entry point `streamlit run dashboard/app.py` | **PASS** — served health 200 and rendered all pages |
| Streamlit configuration | **PASS** — headless, theme, `maxUploadSize`; note the two-config duplication |
| GitHub readiness | **PASS with caveat** — no secrets; `data/raw` intentionally ignored; no remote configured in this checkout |
| Streamlit Community Cloud | **PASS by inspection** — main file `dashboard/app.py`, root requirements, Python 3.12; live deploy **NOT TESTED**; Data & EDA caveat documented |
| Render blueprint / Dockerfile / Procfile | **PASS by inspection** — `render.yaml` health check `/_stcore/health`, Dockerfile honours `$PORT`; image build **NOT TESTED** (no Docker) |
| Required model/data files present | **PASS** — both joblib bundles, 24 tables, 7 JSONs, 12 figures, 3 reports; 7.5 MB raw CSV present locally |
| Documentation for deployment | **PASS** — `dashboard/DEPLOY.md` covers three hosts, post-deploy checks and troubleshooting |

---

## 13. Verdict

**Is the project working correctly?** Yes. All ten pages render, every documented feature works,
and 111 automated tests plus 80 smoke checks pass (also verified in a clean venv).

**Is the ML prediction pipeline working?** Yes. The saved champion loads, preprocesses with the
same feature order it was trained on, produces bounded calibrated probabilities, and applies the
locked threshold consistently across the API, CLI and dashboard. No leakage or suspicious
performance was found.

**Are all 10 dashboard pages functional?** Yes — verified in a real browser and by automated
tests, with charts, tables, filters and downloads present.

**Is it ready for deployment?** Yes on code, data and security grounds: a clean venv install
passes 111 tests, the server starts and all ten pages render, and Data & EDA no longer depends on
the git-ignored CSV. Two things remain outside this environment: the repository still has to be
committed/pushed by its owner, and the Docker image plus any live cloud deploy were not executed
here. Nothing in the code prevents deployment.

**What remains?** The repository still needs to be committed and pushed by its owner, and the
Docker image and live host deploys were not executed here. Code-quality items (derived figures,
unused helpers, `pytest` advisory), the Data & EDA fresh-clone path, and the upload cap were all
applied and re-tested on 2026-12-02. See `DEPLOYMENT_CHECKLIST.md`.

### Final recommendation

Ship it for the viva as-is. Before the demonstration: open the link a few minutes early (free
hosts sleep), walk Overview → Single applicant → Batch → Model comparison, and have the Risky
applicant preset ready (PD 64.91%, DECLINE). State the Data & EDA data caveat openly if you
publish without the Kaggle file.

---

### Reproduction commands

```bash
# setup
python3 -m venv .venv && source .venv/bin/activate
pip install -r dashboard/requirements.txt

# tests
python -m pytest tests/test_project.py -q            # 14 passed
python -m pytest dashboard/test_dashboard.py -q      # 97 passed
python dashboard/smoke_test.py                       # 80 checks passed

# run
streamlit run dashboard/app.py
```
