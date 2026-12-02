# DEPLOYMENT_CHECKLIST.md

Production-readiness checklist for the **Credit Default Underwriting Dashboard**.
Every item below was executed on 2026-12-02 unless marked **NOT TESTED**.
Nothing in this repository was published or deployed.

---

## 0. Snapshot of what will ship

| Item | Value |
|---|---|
| App entry point | `dashboard/app.py` (run with `streamlit run dashboard/app.py`) |
| Python | 3.12.3 verified; 3.10+ declared in README |
| Runtime deps | `requirements.txt` (root) — pinned, clean install in a fresh venv in **47 s** |
| Dashboard deps | `dashboard/requirements.txt` (`-r ../requirements.txt` + Streamlit/Plotly) |
| Assets | `artifacts/` 2.1 MB · `reports/` 1.1 MB · `dashboard/` 429 KB · `src/` 95 KB |
| Model checksums (sha256, first 16) | `model.joblib` 6410094991904bd0 · `linear.joblib` 96b7f01b60222d66 |
| Data checksum | `data/raw/cs-training.csv` 1bd46da486a5708c (7.2 MB, **git-ignored**) |
| Config checksum | `config.yaml` 8cfecac04dca52ad (**must ship** — `dashboard/utils.py` reads it at import) |
| Largest file in repo | 7.2 MB (the ignored CSV); largest shipped file 1.35 MB (`artifacts/metrics.json`) |
| Files > 50 MB | none (GitHub safe) |

---

## 1. Pre-flight inventory — PASS

- [x] `dashboard/app.py` + 10 page modules present, byte-compiled cleanly.
- [x] `dashboard/utils.py` resolves all paths from `__file__`, so the app runs from any CWD.
- [x] `config.yaml` present at repo root (missing it breaks every page — it supplies the bootstrap count).
- [x] `artifacts/`: both joblib bundles, 7 JSON ledgers, 24 CSV tables.
- [x] `reports/`: 3 markdown reports, 12 figures.
- [x] `.streamlit/config.toml` at repo root (theme, headless, `maxUploadSize = 50`).
- [x] `dashboard/.streamlit/config.toml` kept for running from inside `dashboard/` (root wins on hosts).
- [x] `Dockerfile`, `render.yaml`, `Procfile`, `.dockerignore`, `dashboard/DEPLOY.md`.

---

## 2. Fresh-install verification — PASS

```bash
python3 -m venv /tmp/fresh-venv
/tmp/fresh-venv/bin/python -m pip install -r requirements.txt     # 47 s, no resolution errors
```

| Check | Result |
|---|---|
| Installed versions | streamlit 1.68.0 · plotly 6.9.0 · pandas 2.2.3 · scikit-learn 1.6.1 · lightgbm 4.6.0 · shap 0.49.1 · pytest 9.0.3 |
| `pytest tests/test_project.py dashboard/test_dashboard.py` | **111 passed** |
| `python dashboard/smoke_test.py` | **80 checks passed** |
| `python -m compileall dashboard scripts src tests` | clean |
| `streamlit run dashboard/app.py` (fresh venv) | health 200, root 200 |
| All 10 pages in a browser | 10/10 render, no traceback |

Python 3.12 compatibility: no removed-stdlib usage, `from __future__ import annotations` everywhere,
pandas/numpy/sklearn pins all publish cp312 wheels.

---

## 3. Data & EDA on a fresh clone — FIXED

`data/raw/*` is git-ignored (Kaggle terms), so a clone has no raw CSV. Before the fix the page
raised `FileNotFoundError`. Now:

- [x] Summary numbers (rows 150,000; predictors 10; prevalence 6.68%; missing income 19.8%;
      missing dependents 2.6%; class balance; missingness; descriptive stats; default rate by bin;
      split provenance) all come from `artifacts/`, so the page is informative with no data file.
- [x] The row-level distribution chart and duplicate count offer an **in-page upload** of
      `cs-training.csv` for that session; the duplicate metric shows `–` until uploaded.
- [x] Verified both paths: with the file (6 charts, duplicates 609) and without it (no exception,
      explanatory `st.info`, uploader shown, metrics populated from artifacts).
- [x] Regression test `test_data_page_survives_missing_raw` added and passing.

No dataset or trained model was modified.

---

## 4. Secrets and privacy — PASS

- [x] No `.env`, no `secrets.toml`, no credentials in any tracked file.
- [x] Regex scan for private keys, `sk-…`, `ghp_…`, `AKIA…`, `password =` → no matches.
- [x] `.gitignore` now also covers `.streamlit/secrets.toml`, `.env*`, `.DS_Store`, `*.log`.
- [x] Data are the public, anonymised Kaggle sample; the only identifier is the Kaggle row index.
      No names, addresses, e-mails, account numbers or applicant-level real records exist.
- [x] Uploads are parsed with pandas, never executed, capped at 50 MB, and never written to disk.
- [x] `joblib.load` is limited to trusted local artifacts (documented in the README).
- [x] `pip-audit` → **No known vulnerabilities found**.

---

## 5. GitHub repository readiness — ACTION REQUIRED BY OWNER

**Repository initialised and committed locally on 2026-12-02** — commit `e733419`, 98 files,
no remote configured. `git diff --cached` was checked: no `data/raw`, `.venv`, caches, `.env` or
`secrets.toml` entered the commit. The remaining step needs the repository owner (no credentials
are available here): create the empty GitHub repository, then:

```bash
cd credit-default-underwriting
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

Confirm on GitHub that `data/` is absent from the file list.

- [x] `.gitignore` covers `data/raw/*`, `__pycache__/`, `.pytest_cache/`, `.ipynb_checkpoints/`,
      `.venv/`, secrets and OS noise.
- [x] No file exceeds GitHub's limits; total ≈ 4 MB without `.venv`.
- [ ] **License file** — none present. Add one (e.g. MIT for your code) if the repository is public;
      the Kaggle data keep their own terms and must not be re-licensed.
- [ ] Decide on the raw CSV: keep it ignored (default, recommended) or commit it only if the
      competition rules allow redistribution. The page works either way.

---

## 6. Host configuration — PASS by inspection, **NOT TESTED live**

| Host | Config | Status |
|---|---|---|
| Streamlit Community Cloud | repo + branch `main`, main file `dashboard/app.py`, Python 3.12, root `requirements.txt` | ready; deploy not executed |
| Render | `render.yaml` (Docker, health check `/_stcore/health`) or `Procfile` | ready; build not executed (no Docker here) |
| Hugging Face Spaces | Streamlit SDK, `app_file: dashboard/app.py`, front-matter snippet in `dashboard/DEPLOY.md` | ready; deploy not executed |

- [x] Dockerfile `CMD` honours `$PORT`; the exact command was run locally with `PORT=3001` → health 200.
- [x] No environment variables or secrets are required by the app.
- [x] Free-tier sleeping behaviour documented (open the link before the viva).

---

## 7. Post-deployment smoke test (run on the live URL)

1. **Overview** — ROC-AUC 0.8660, approval 89.6%, cost 0.2121, disclaimer visible.
2. **Single applicant scoring** — Risky preset → PD **64.91%**, **DECLINE**, 3 reasons, no age mention.
3. **Batch scoring** — download template, re-upload it → 4 rows scored, 2 approve / 2 decline,
   `decisions.csv` downloads.
4. **Model comparison** — 4-model test table, radar and CV chart render.
5. **Calibration & threshold** — move the ratio slider; cost-optimal threshold and cost update.
6. **Explainability** — 3 global figures + 3 waterfall tabs load.
7. **Fairness & segments** — segment table and 4 charts render.
8. **Data & EDA** — summary KPIs render; uploader offered (no raw CSV) or distributions shown.
9. **Monitoring** — PSI chart and status table render.
10. **Documentation** — 3 report tabs, figures embedded, no dead links.

Record: deployed URL, commit hash, UTC timestamp, and the outcome of each item.

---

## 8. Rollback

- **Streamlit Cloud**: *Manage app → Reboot*; to revert code, push the previous commit.
- **Render**: *Manual Deploy → Deploy previous commit*, or rollback to the last successful deploy.
- **Data**: no migration; the app is read-only. Nothing to restore.

---

## 9. Known limitations (state these, do not hide them)

1. `data/raw/cs-training.csv` is not in the repository, so Data & EDA's row-level chart needs an
   upload on a published copy. All other pages and all summary numbers are unaffected.
2. Docker image build and any live cloud deployment were **not executed** in this environment.
3. Free tiers sleep; the first visit after idle takes 30–60 s.
4. Educational simulation only — not for real lending decisions. Age remains a model input in the
   benchmark (never printed as a decline reason).
5. `pytest` and the project's `requirements.txt` are installed on hosts even though the app does
   not import them; harmless, but a lean runtime requirements file could trim the image later.

---

## 10. Sign-off

| Gate | Status |
|---|---|
| Code quality | PASS — 111 automated tests, 80 smoke checks, compile clean |
| Security / privacy | PASS — no secrets, no personal data, uploads capped |
| Data availability | PASS — every page loads without the git-ignored CSV |
| Dependency health | PASS — pinned, clean install, `pip-audit` clean, Python 3.12 |
| Git readiness | **PASS locally** — commit `e733419`, 98 files, no data/venv/secrets; **push pending owner** |
| Live deployment | **PENDING — owner approval; nothing has been published** |
