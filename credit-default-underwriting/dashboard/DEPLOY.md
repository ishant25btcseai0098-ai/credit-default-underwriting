# Publishing the dashboard (shareable link)

The dashboard is a Streamlit app, so it needs a host that keeps a **Python process**
running. Static/JS hosting (including Freebuff's own Sites hosting) cannot serve it.

Everything needed is already in the repository:

| File | Purpose |
|---|---|
| `requirements.txt` | now includes `streamlit==1.68.0` and `plotly==6.9.0`, which the hosts install automatically |
| `dashboard/app.py` | the entrypoint (`streamlit run dashboard/app.py`) |
| `.streamlit/config.toml` | theme + headless defaults |
| `Dockerfile` | container image for Render / Railway / Fly.io / Cloud Run |
| `render.yaml` | Render blueprint (one click once the repo is connected) |
| `Procfile` | start command for Render's Python runtime or Heroku-style hosts |

No environment variables or secrets are needed. The app only reads files that are already in
the repository.

### Data requirement (handled)

`data/raw/*` is git-ignored (the Kaggle file has its own terms), so a fresh clone **does not
contain** `data/raw/cs-training.csv`. All ten pages still load: Data & EDA reads its summary
numbers (rows, prevalence, missingness, descriptive statistics, default rate by bin, split
provenance) from `artifacts/`, and offers an in-page upload of `cs-training.csv` to draw the
row-level distribution chart and count duplicates for that session. Nothing crashes and no page
is blank. To get the row-level chart without an upload, add the CSV to the repository only if the
competition terms allow redistribution.

> Educational simulation – not for real lending decisions. Keep that disclaimer visible when
> you share the link.

---

## Option A — Streamlit Community Cloud (recommended: free, made for Streamlit)

1. Push this folder to a GitHub repository (public is simplest for a viva).
   ```bash
   git init
   git add .
   git commit -m "Credit default underwriting dashboard"
   git branch -M main
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```
2. Open <https://share.streamlit.io> and sign in with GitHub.
3. **Create app → Deploy a public app from GitHub**, then choose:
   - Repository: `<you>/<repo>`, Branch: `main`
   - **Main file path:** `dashboard/app.py`
   - Python version: **3.12**
   - Advanced settings: nothing needed (requirements come from the root `requirements.txt`).
4. **Deploy**. The build installs the pinned stack (pandas, LightGBM, SHAP, Streamlit) and
   gives you a public URL like `https://<app-name>.streamlit.app`.

Free-tier notes: the app sleeps after a period of inactivity and wakes on the next visit
(cold start ~30–60 s). **Open the link a few minutes before your viva** so the examiner does
not see the spinner. No app-level configuration is required.

---

## Option B — Render (Docker, free tier)

1. Push the repository to GitHub as above.
2. In Render: **New → Blueprint**, connect the repo. Render reads `render.yaml` and creates a
   Docker web service with the health check on `/_stcore/health`.
   - Manual alternative: **New → Web Service → Docker**, Dockerfile path `./Dockerfile`.
3. Wait for the first build, then share the `https://<service>.onrender.com` URL.

Free-tier notes: services spin down after ~15 minutes idle; the first request can take about
a minute. The same `Dockerfile` works on Railway, Fly.io and Google Cloud Run if you prefer
another host.

---

## Option C — Hugging Face Spaces (free, public, good for a coursework link)

1. Create a **Streamlit** Space at <https://huggingface.co/new-space> (CPU basic, public).
2. Upload the repository contents to the Space. With the CLI:
   ```bash
   pip install huggingface_hub
   huggingface-cli login          # paste a write token
   huggingface-cli upload <user>/<space-name> . --repo-type space
   ```
3. The Space needs a `README.md` with YAML front matter pointing at the app. Either add this
   block to the top of the repository `README.md`, or upload a separate `README.md` for the
   Space:

   ```yaml
   ---
   title: Credit Default Underwriting
   emoji: 💳
   colorFrom: blue
   colorTo: green
   sdk: streamlit
   sdk_version: 1.68.0
   app_file: dashboard/app.py
   pinned: false
   ---
   ```

4. The Space rebuilds automatically and serves `https://huggingface.co/spaces/<user>/<space-name>`.

Free Spaces sleep after 48 h of inactivity and wake on visit. No secrets are needed.

---

## After deploying — five-minute check

Do this once, before you send the link:

1. The **Overview** page shows KPIs (ROC 0.866, approval 89.6%).
2. **Single applicant scoring** → *Risky applicant* preset → **PD 64.91%, DECLINE**.
3. **Batch scoring** → download the template → upload it unchanged → 4 rows scored.
4. **Data & EDA** loads (this is the page that reads the 7.5 MB CSV).
5. The disclaimer banner is visible on every page.

If a page is slow on the first visit, it is the one-time cache warm-up, not an error.

---

## Troubleshooting

- **`ModuleNotFoundError: streamlit` during build** – the host is installing
  `dashboard/requirements.txt`; point it at the root `requirements.txt` (Streamlit Cloud and
  Render do this by default).
- **`Missing required columns` in batch** – expected for a malformed upload; use the
  template.
- **App sleeps** – free tiers sleep; open the link in advance and mention it in the viva.
- **Build runs out of memory** – the stack is ~600 MB installed; stay on the free CPU tier
  and do not add heavy NLP/vision packages.
