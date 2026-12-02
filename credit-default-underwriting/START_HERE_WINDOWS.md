# Start here on Windows

Everything needed to run the dashboard offline is in this folder: source code, saved model
artifacts, result tables, reports, notebooks and the training CSV (`data/raw/`).

## 1. Unzip

Right-click the ZIP -> **Extract All...** -> choose a short path such as `C:\Projects\`.
Extraction creates one folder: `credit-default-underwriting\`. Open it - you should see
`README.md`, `requirements.txt`, `dashboard\`, `artifacts\`, `data\`.

Avoid running from inside the ZIP preview window, from OneDrive-synced folders with very long
paths, or from `Program Files`.

## 2. Check Python

In Windows PowerShell, inside the project folder:

```powershell
py --version
```

You need Python 3.10 or newer (3.12 recommended). If `py` is not found, install Python from
python.org and tick **Add python.exe to PATH** during setup.

## 3. Create the environment and install

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks the activation script, run this once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

then activate again. Installation downloads roughly 150 MB and takes a few minutes.

## 4. Run the dashboard

```powershell
streamlit run dashboard/app.py
```

Streamlit prints `Local URL: http://localhost:8501` and normally opens your default browser.
If it does not, open Chrome yourself and go to:

```
http://localhost:8501
```

Keep that terminal window open while you use the dashboard. `Ctrl+C` stops it.

## 5. If something goes wrong

| Symptom | Fix |
| --- | --- |
| `Port 8501 is already in use` | `streamlit run dashboard/app.py --server.port 8502`, then open `http://localhost:8502` |
| Import error mentioning `vcomp140.dll` or LightGBM | Install the Microsoft Visual C++ Redistributable (x64), then rerun |
| Browser shows "can't reach this page" | Check the terminal is still running and the URL is exactly `http://localhost:8501` |
| Blank page after an update | `Ctrl+Shift+R` in Chrome to bypass the cache |
| `streamlit` is not recognised | The virtual environment is not active - rerun the activate command from step 3 |

## 6. Optional checks

```powershell
python -m pytest dashboard/test_dashboard.py -q   # 97 dashboard checks
python dashboard/smoke_test.py                    # 80 end-to-end checks
python -m pytest -q                               # 111 project checks
```

## 7. If you ever want to retrain

`artifacts\` already contains the trained model and every reported number, so retraining is not
needed for a demonstration. To reproduce it from scratch (about 10-20 minutes on a laptop):

```powershell
python scripts/train.py
```

Batch scoring without the dashboard:

```powershell
python scripts/predict.py applicants.csv --output decisions.csv
```

## Demonstration order

1. **Overview** - headline metrics.
2. **Single applicant scoring** - press *Risky applicant*, then *Score applicant* (DECLINE with grouped reasons).
3. **Batch scoring** - download the template, upload it, show decisions and `decisions.csv`.
4. **Model comparison -> Calibration -> Explainability** - the model story.
5. **Fairness & segments -> Data & EDA -> Monitoring -> Documentation** - governance.

`reports\VIVA_PREP.md` holds the likely questions and answers.

This is an educational simulation on Kaggle *Give Me Some Credit* data, not a lending system.
