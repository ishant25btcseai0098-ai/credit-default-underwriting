import sys, hashlib, platform, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from importlib.metadata import version
from datetime import datetime, timezone
import pandas as pd, numpy as np, joblib, matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
from credit.data import *


def read(n):
    return pd.read_csv(T / (n + ".csv"))


def md(n, cols=None):
    d = read(n)
    d = d if cols is None else d[cols]
    # tabulate prints NaN floats as "nan"; None is rendered as a blank cell.
    return d.astype(object).where(d.notna(), None).to_markdown(
        index=False, floatfmt=".4f", missingval=""
    )


def short(best):
    """Readable best-parameter string (no 17-digit floats, no 'model__' prefixes)."""
    return ", ".join(
        f"{k.replace('model__', '')}={v:.4g}"
        if isinstance(v, float)
        else f"{k.replace('model__', '')}={v}"
        for k, v in best.items()
    )


def info(n):
    return json.loads((A / (n + ".json")).read_text())


def savefig(name):
    plt.tight_layout()
    plt.savefig(F / (name + ".png"), dpi=140)
    plt.close("all")


def review_plots():
    (x, y), _, (z, zy) = load()
    g = read("default_by_feature")
    fig, axes = plt.subplots(5, 2, figsize=(12, 15))
    for (k, v), ax in zip(g.groupby("feature"), axes.flat):
        # Use ordered risk bins instead of lexical interval labels on the horizontal axis.
        v = v.copy()
        v["order"] = (
            v.bin.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)")[0].astype(float)
        )
        v = v.sort_values("order")
        ax.bar(np.arange(len(v)), v["mean"], color="#17675a")
        ax.set_title(k)
        ax.set_ylabel("Observed default rate")
        ax.set_xlabel("Ascending bin; missing last if present")
    savefig("eda_rates")
    b = joblib.load(A / "model.joblib")
    p = b["calibrated"].predict_proba(z)[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    RocCurveDisplay.from_predictions(
        zy, p, ax=ax[0], name="Locked booster", plot_chance_level=True
    )
    PrecisionRecallDisplay.from_predictions(
        zy, p, ax=ax[1], name="Locked booster", plot_chance_level=True
    )
    savefig("test_ranking")
    d = read("cv")
    g = d[(d.imbalance == "plain") & (d.features == "engineered")]
    plt.barh(g.model, g.AP, xerr=g.AP_sd, color="#17675a")
    plt.xlabel("Mean fold average precision ± fold SD")
    savefig("benchmark")


def notebooks():
    import nbformat as nb
    from nbclient import NotebookClient
    import tempfile, os, textwrap

    def md_cell(t):
        return nb.v4.new_markdown_cell(textwrap.dedent(t).strip())

    def code_cell(t):
        return nb.v4.new_code_cell(textwrap.dedent(t).strip())

    SETUP = code_cell(
        """
        from pathlib import Path
        import sys, json, time, warnings
        warnings.filterwarnings("ignore")
        import numpy as np, pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import Image, display
        root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "config.yaml").exists())
        sys.path[:0] = [str(root / "src"), str(root / "scripts")]
        tables, figures = root / "artifacts/tables", root / "reports/figures"
        pd.options.display.width = 140
        pd.options.display.float_format = "{:.4f}".format
        show = lambda name: display(pd.read_csv(tables / f"{name}.csv"))
        fig = lambda name, w=760: display(Image(filename=str(figures / f"{name}.png"), width=w))
        """
    )

    def head(criterion, note):
        return md_cell(
            f"""
            Rubric criterion → what this notebook proves: **{criterion}**

            {note}

            Cells that fit or score models run **live** on the training/validation rows defined in `config.yaml`. Saved tables and figures come from the single canonical run of `scripts/train.py`. Nothing here tunes on test outcomes.
            """
        )

    def saved(*names):
        out = []
        for k in names:
            out += [
                md_cell("#### Saved evidence · " + k.replace("_", " ")),
                code_cell(f'show("{k}")'),
            ]
        return out

    def figs(*names):
        return [code_cell(f'fig("{k}")') for k in names]

    LOAD = code_cell(
        """
        from credit.data import load, thin, C
        (x, y), (v, vy), (z, zy) = load()   # stratified 60/20/20 split; seed and sizes come from config.yaml
        """
    )

    nb1 = [
        head(
            "1 · Define the outcome and seal the test set",
            "Which quantities are observations, and which are policy assumptions? Compare tails and missingness before choosing a transformation.",
        ),
        SETUP,
        md_cell("### 1.1 Seal the test set (live)"),
        LOAD,
        code_cell(
            """
            split = pd.DataFrame(
                {"rows": [len(x), len(v), len(z)],
                 "defaults": [int(y.sum()), int(vy.sum()), int(zy.sum())],
                 "default rate": [y.mean(), vy.mean(), zy.mean()]},
                index=["train", "validation", "test"])
            display(split)
            print({k: C[k] for k in ("seed", "train", "validation", "test")})
            """
        ),
        md_cell(
            "### 1.2 EDA on the training rows only (live)\n\nEvery statistic below is computed on `x, y` (train). The validation and test rows are not touched."
        ),
        code_cell(
            """
            unknown = x[["late30", "late60", "late90"]].isin([96, 98]).any(axis=1)
            audit = pd.Series({
                "training rows": len(x),
                "income missing (share)": x.income.isna().mean(),
                "dependents missing (share)": x.dependents.isna().mean(),
                "rows with 96/98 late-count codes": int(unknown.sum()),
                "default rate with 96/98 codes": y[unknown].mean(),
                "default rate otherwise": y[~unknown].mean(),
                "utilisation above 1,000 (rows)": int((x.util > 1000).sum()),
                "median DebtRatio, income missing": x.loc[x.income.isna(), "debt_ratio"].median(),
                "median DebtRatio, income reported": x.loc[x.income.notna(), "debt_ratio"].median(),
                "default rate, income missing": y[x.income.isna()].mean(),
                "default rate, income reported": y[x.income.notna()].mean(),
            })
            display(audit.map(lambda v: f"{v:,.4f}" if abs(v) < 100 else f"{v:,.0f}").to_frame("training split"))
            """
        ),
        code_cell(
            """
            def rate_by_bin(col, q=8):
                s = x[col]
                bins = pd.qcut(s, q, duplicates="drop") if s.nunique() > 15 else s
                return y.groupby(bins, observed=True).agg(rows="size", default_rate="mean")

            for col in ["util", "age", "late90"]:
                print(col)
                display(rate_by_bin(col))
            """
        ),
        md_cell(
            "Each finding turns into a cleaning decision: 96/98 become *unknown* (not severe delinquency), utilisation is capped at the training 99.5th percentile, `DebtRatio` is split into a ratio (income reported) and a proxy amount (income missing), and a missing-income flag is kept."
        ),
        md_cell("### 1.3 Evidence from the full run (saved)"),
        *saved("verification", "split", "eda", "vif"),
        *figs("eda_rates"),
        md_cell(
            """
            ### 1.4 Leakage controls
            | Risk | Control |
            |---|---|
            | Index memorisation | The source row ID is dropped; it is only used for joins. |
            | Validation distribution shapes feature thresholds | `CreditFeatures` and the `ColumnTransformer` are refit inside each training fold. |
            | SMOTE neighbours cross fold boundaries | `imblearn.Pipeline` resamples only the current training partition. |
            | Model selection consumes holdout labels | One five-fold CV on train with an AP objective. |
            | Calibrator, method and cutoff overfit the same rows | Validation is split into disjoint calibration-fit / method-selection / policy rows. |
            | Comparator or metric chosen after seeing test | Interpretable champion fixed in `config.yaml`; ranking is measured on pre-calibration scores for every model. |
            """
        ),
    ]

    nb2 = [
        head(
            "2 · Show fold-local preprocessing and verify repeatability",
            "Compare raw and engineered variants at a fixed estimator and imbalance setting. No fold observes the held-out feature distribution during fitting.",
        ),
        SETUP,
        md_cell("### 2.1 The pipeline object (live)"),
        LOAD,
        code_cell(
            """
            from credit.pipelines import pipeline
            p = pipeline("LR")      # CreditFeatures -> imputer/scaler (ColumnTransformer) -> optional SMOTE -> model
            p
            """
        ),
        md_cell(
            "### 2.2 Fit on the training rows only, inspect what was learned (live)"
        ),
        code_cell(
            """
            p.fit(x, y)
            feats = p[0]
            print("fitted on", f"{feats.n_fit_:,}", "rows;", len(feats.names_), "model inputs")
            display(feats.caps_.to_frame("99.5th-percentile cap (learned from train)"))
            print("NaNs after the pipeline:", int(p[:2].transform(x).isna().sum().sum()))
            """
        ),
        code_cell(
            """
            caps_before = feats.caps_.copy()
            _ = p[:2].transform(v)          # transforming validation rows must not refit anything
            assert caps_before.equals(feats.caps_)
            twin = pipeline("LR").fit(x, y)
            print("max |difference| between two independent fits:",
                  float(np.abs(p.predict_proba(x) - twin.predict_proba(x)).max()))
            """
        ),
        md_cell(
            "### 2.3 The regulatory scorecard drops redundant engineered columns (live)"
        ),
        code_cell(
            """
            sc = pipeline("LR-scorecard").fit(x, y)
            print("scorecard inputs  :", sc[0].names_)
            print("dropped (redundant):", sorted(set(p[0].names_) - set(sc[0].names_)))
            """
        ),
        md_cell(
            "### 2.4 Raw vs. engineered features (live, fitted on train and scored on validation)"
        ),
        code_cell(
            """
            from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
            rows = []
            for name in ["LR", "LightGBM"]:
                for engineered in [False, True]:
                    m = pipeline(name, engineered=engineered).fit(x, y)
                    s = m.predict_proba(v)[:, 1]
                    rows.append({"model": name, "features": "engineered" if engineered else "raw",
                                 "validation AP": ap(vy, s), "validation ROC": auc(vy, s)})
            display(pd.DataFrame(rows))
            """
        ),
        md_cell("### 2.5 Evidence from the full run (saved)"),
        code_cell(
            "display(json.loads((root / 'artifacts/pipeline_checks.json').read_text()))"
        ),
        code_cell(
            """
            cv = pd.read_csv(tables / "cv.csv")
            display(cv[(cv.imbalance == "plain") & cv.model.isin(["LR", "LightGBM"])][["model", "features", "AP", "AP_sd", "ROC", "Brier", "LogLoss"]])
            """
        ),
    ]

    nb3 = [
        head(
            "3 · Benchmark linear, discriminant and nonlinear models",
            "Compare ranking with Brier and log loss. A more complex model is justified only by an improvement that survives validation.",
        ),
        SETUP,
        md_cell(
            "### 3.1 Climb the ladder (live): fit every model on train, score on validation"
        ),
        LOAD,
        code_cell(
            """
            from credit.pipelines import pipeline
            from credit.evaluate import metrics
            names = ["Dummy", "LR", "LR-scorecard", "LR-L1", "LR-EN", "LDA", "LDA-shrink",
                     "Tree", "RF", "LightGBM", "LightGBM-mono"]
            rows = []
            for n in names:
                t0 = time.perf_counter()
                m = pipeline(n).fit(x, y)                 # train rows only
                r = metrics(vy, m.predict_proba(v)[:, 1])   # validation rows
                rows.append({"model": n, "AP": r["AP"], "ROC": r["ROC"], "Brier": r["Brier"],
                             "LogLoss": r["LogLoss"], "seconds": time.perf_counter() - t0})
            display(pd.DataFrame(rows))
            """
        ),
        md_cell(
            "Reading guide: `Dummy` fixes the no-skill AP (the prevalence); `LR-scorecard` is the 12-column interpretable champion; `LightGBM-mono` enforces non-decreasing risk in utilisation and delinquency and non-increasing risk in age."
        ),
        md_cell(
            "### 3.2 Class imbalance changes the *probability scale* (live, logistic regression)"
        ),
        code_cell(
            """
            rows = []
            for mode in ["plain", "weighted", "SMOTE"]:
                m = pipeline("LR", mode=mode).fit(x, y)
                s = m.predict_proba(v)[:, 1]
                r = metrics(vy, s)
                rows.append({"treatment": mode, "AP": r["AP"], "ROC": r["ROC"], "Brier": r["Brier"],
                             "LogLoss": r["LogLoss"], "mean predicted PD": s.mean(), "actual default rate": vy.mean()})
            display(pd.DataFrame(rows))
            """
        ),
        md_cell(
            "Weighting and SMOTE leave ranking almost unchanged but inflate the predicted PD, which is why the unweighted treatment is retained for a default-probability model."
        ),
        md_cell(
            "### 3.3 Canonical five-fold CV on the training rows (saved) and LDA assumptions"
        ),
        *saved("cv"),
        *figs("benchmark"),
        code_cell(
            """
            normal = pd.read_csv(tables / "lda_normality.csv")
            print((normal.p < 0.05).sum(), "of", len(normal), "class-conditional normality checks reject at 5% (exploratory, unadjusted)")
            print(json.loads((root / "artifacts/lda_covariance.json").read_text()))
            """
        ),
    ]

    nb4 = [
        head(
            "4 · Select, calibrate and lock an economic decision",
            "Compare the paired AP interval with zero, then examine the cost in the original decision units.",
        ),
        SETUP,
        md_cell("### 4.1 Tuning ledger and bias–variance audit (saved)"),
        code_cell(
            """
            search = json.loads((root / "artifacts/search.json").read_text())
            display(pd.DataFrame([{"model": k, "candidates": v["budget"], "selected by": v["selected_by"],
                                   "CV AP": v["best_cv_AP"], "CV log loss": v["best_cv_LogLoss"],
                                   "seconds": v["seconds"], "best params": str(v["best"])}
                                  for k, v in search.items()]))
            """
        ),
        *saved("learning_curves"),
        *figs("learning_curves"),
        md_cell(
            "### 4.2 Calibration (live): fit maps on the calibration rows, compare on separate selection rows"
        ),
        code_cell(
            """
            import joblib
            from credit.data import load, C
            from credit.policy import roles, calibration_options
            from credit.evaluate import metrics, ece
            from credit.costs import choose
            (x, y), (v, vy), (z, zy) = load()
            bundle = joblib.load(root / "artifacts/model.joblib")
            cf, sel, policy = roles(v, vy)
            print({k: len(i) for k, i in dict(calibration_fit=cf, method_selection=sel, cutoff_policy=policy).items()})
            rows = []
            for method, model in calibration_options(bundle["base"], v, vy, cf).items():
                p = model.predict_proba(v.loc[sel])[:, 1]
                m = metrics(vy.loc[sel], p)
                rows.append({"map": method, "ECE": ece(vy.loc[sel], p), "LogLoss": m["LogLoss"],
                             "Brier": m["Brier"], "AP of these scores": m["AP"], "distinct scores": len(np.unique(p))})
            display(pd.DataFrame(rows))
            """
        ),
        md_cell(
            "Isotonic maps merge scores into plateaus (`distinct scores` drops) and lower the AP of the calibrated scores. That is why ranking metrics are measured on the **pre-calibration** scores everywhere else, and calibrated probabilities are used only for calibration metrics and decisions."
        ),
        *figs("reliability"),
        md_cell("### 4.3 Cost-based cutoff (live, validation policy rows only)"),
        code_cell(
            """
            ratio = C["cost"]["approve_default"] / C["cost"]["decline_good"]
            thr, curve_df = choose(bundle["calibrated"], v.loc[policy], vy.loc[policy], ratio)
            print("recomputed cutoff:", round(thr, 6), "| locked in the bundle:", round(bundle["threshold"], 6))
            assert abs(thr - bundle["threshold"]) < 1e-12
            print("break-even cutoff for perfectly calibrated PD:", round(1 / (1 + ratio), 4))
            plt.plot(curve_df.threshold, curve_df.cost)
            plt.axvline(thr, ls="--", label="locked cutoff")
            plt.xlabel("Decline at or above cutoff"); plt.ylabel("Loss units per applicant"); plt.legend(); plt.show()
            """
        ),
        md_cell(
            "### 4.4 Locked test evaluation (saved by `train.py`; the test rows are not used above)"
        ),
        code_cell(
            """
            ci = pd.read_csv(tables / "test_intervals.csv")
            display(ci[ci.metric.isin(["AP", "ROC", "Cost"])])
            """
        ),
        *saved("test", "locked_policies", "duplicate_check", "cost_sweep", "gains"),
        *figs("test_ranking", "threshold", "frontier"),
    ]

    nb5 = [
        head(
            "5 · Explain the model and identify deployment risks",
            "A contribution to modeled risk is not a cause. Review sample size, calibration, error rates and missing attributes before interpreting a group gap.",
        ),
        SETUP,
        md_cell("### 5.1 The interpretable scorecard (live)"),
        code_cell(
            """
            import joblib
            from credit.data import load, thin, C
            (x, y), (v, vy), (z, zy) = load()
            bundle = joblib.load(root / "artifacts/model.joblib")
            sc = joblib.load(root / "artifacts/linear.joblib")["scorecard"]
            cols = sc[:2].transform(x.iloc[:5]).columns
            coef = pd.Series(sc[-1].coef_[0], index=cols)
            display(pd.DataFrame({"coefficient per 1 SD": coef, "odds ratio": np.exp(coef)})
                    .sort_values("odds ratio", ascending=False))
            print("L2 regularisation C =", sc[-1].C)
            """
        ),
        md_cell("### 5.2 Regulatory feature-importance table (saved)"),
        code_cell(
            """
            reg = pd.read_csv(tables / "regulatory.csv")
            display(reg[["feature", "expected_sign", "OR", "OR_low", "OR_high", "full_LR_OR", "perm_rank", "SHAP_rank", "pdp_shape", "sign_review"]])
            display(reg[["feature", "rationale"]])
            """
        ),
        *saved("agreement"),
        md_cell(
            "### 5.3 SHAP and reason codes for the booster (live, 400 test rows, after the cutoff was locked)"
        ),
        code_cell(
            """
            import shap
            from credit.explain import reasons
            xs = z.sample(400, random_state=C["seed"])
            zz = bundle["base"][:2].transform(xs)
            sv = shap.TreeExplainer(bundle["base"][-1])(zz, check_additivity=False)
            shap.plots.bar(sv, max_display=10)
            """
        ),
        code_cell(
            """
            pdv = pd.Series(bundle["calibrated"].predict_proba(z)[:, 1], index=z.index)
            declined = z.loc[pdv[pdv >= bundle["threshold"]].index[:5]]
            display(pd.DataFrame({"PD": pdv[declined.index], "adverse factors (age excluded by policy)": reasons(bundle["base"], declined)}))
            """
        ),
        md_cell(
            "### 5.4 Subgroups and thin-file audit (live approval rates; full error rates are saved below)"
        ),
        code_cell(
            """
            dec = pdv >= bundle["threshold"]
            band = pd.cut(z.age.where(z.age > 0), [0, 30, 45, 60, np.inf], right=False,
                          labels=["<30", "30-44", "45-59", "60+"])
            display(pd.DataFrame({"approval rate": 1 - dec.groupby(band, observed=True).mean(),
                                  "observed default rate": zy.groupby(band, observed=True).mean(),
                                  "rows": zy.groupby(band, observed=True).size()}))
            display(pd.DataFrame({"approval rate": [1 - dec[thin(z)].mean(), 1 - dec[~thin(z)].mean()],
                                  "observed default rate": [zy[thin(z)].mean(), zy[~thin(z)].mean()],
                                  "rows": [int(thin(z).sum()), int((~thin(z)).sum())]}, index=["thin-file proxy", "rest"]))
            """
        ),
        *saved("segments", "psi", "local_examples", "test"),
        *figs(
            "shap_beeswarm",
            "pdp_ice",
            "waterfall_decline",
            "waterfall_approve",
            "waterfall_thin_borderline",
        ),
    ]

    specs = [
        ("01_formulation_split_eda", nb1),
        ("02_preprocessing_pipeline", nb2),
        ("03_model_progression", nb3),
        ("04_validation_calibration_threshold", nb4),
        ("05_interpretability_fairness_recommendations", nb5),
    ]
    # Execute with this interpreter, not a different global Jupyter Python.
    with tempfile.TemporaryDirectory() as tmp:
        kd = Path(tmp) / "kernels/credit"
        kd.mkdir(parents=True)
        (kd / "kernel.json").write_text(
            json.dumps(
                dict(
                    argv=[
                        sys.executable,
                        "-m",
                        "ipykernel_launcher",
                        "-f",
                        "{connection_file}",
                    ],
                    display_name="Credit experiment",
                    language="python",
                )
            )
        )
        old = os.environ.get("JUPYTER_PATH", "")
        os.environ["JUPYTER_PATH"] = tmp + (os.pathsep + old if old else "")
        for name, cells in specs:
            book = nb.v4.new_notebook(cells=cells)
            NotebookClient(
                book,
                timeout=900,
                kernel_name="credit",
                resources={"metadata": {"path": str(ROOT / "notebooks")}},
            ).execute()
            book.metadata.kernelspec = dict(
                display_name="Python 3", language="python", name="python3"
            )
            nb.write(book, ROOT / "notebooks" / (name + ".ipynb"))
            print("Executed", name, flush=True)
        if old:
            os.environ["JUPYTER_PATH"] = old
        else:
            os.environ.pop("JUPYTER_PATH", None)


def run():
    review_plots()
    q = info("eda")
    c = info("pipeline_checks")
    res = info("results")
    df = read("test").set_index("model")
    b = df.loc["boost"]
    l = df.loc["scorecard"]
    ld = df.loc["lda"]
    a = df.loc["no_age"]
    base = res["baseline"]
    gain = 1 - b.cost / base["approve_all"]
    seg = read("segments").set_index("group")
    ci = read("test_intervals")
    def pick(model, metric):
        return ci[(ci.model == model) & (ci.metric == metric)].iloc[0]

    delta = pick("boost minus scorecard", "AP")
    delta_lda = pick("boost minus lda", "AP")
    cost_delta = pick("boost minus scorecard", "Cost")
    dup = read("duplicate_check")
    imp = read("regulatory")
    top = ", ".join(imp.nlargest(4, "mean_abs_SHAP").feature)
    sel = read("locked_policies").set_index("model")
    cur = read("cv")
    normal = read("lda_normality")
    lc = read("learning_curves")
    agr = read("agreement")
    maxpsi = read("psi").nlargest(1, "PSI").iloc[0]
    vif = read("vif").nlargest(1, "VIF").iloc[0]
    low = cur[(cur.imbalance == "plain") & (cur.features == "engineered")].set_index(
        "model"
    )
    sw = read("cost_sweep").set_index("ratio")
    tests = md(
        "test",
        [
            "model",
            "calibration",
            "threshold",
            "approval",
            "cost",
            "AP",
            "ROC",
            "Brier",
            "LogLoss",
        ],
    )
    gcols = [
        "group",
        "n",
        "defaults",
        "approval",
        "observed",
        "mean_PD",
        "FPR",
        "FNR",
        "AP",
        "ROC",
        "ECE",
        "Brier",
    ]
    brief = f"At the 5:1 assumed cost ratio, the validation-selected {b.threshold:.4f} cutoff approved {b.approval:.1%} of held-out applicants. The approved group's observed default rate was {seg.loc['overall', 'approved_bad_rate']:.2%}. Mean loss was {b.cost:.4f} units per applicant, {gain:.1%} below approve-all ({base['approve_all']:.4f}); reject-all cost {base['reject_all']:.4f}. These are simulated decisions, not realized loan profits."
    n_test = int(seg.loc["overall", "n"])
    outcome = (
        f"On {n_test:,} held-out applicants, boosting minus the LR scorecard improved ranking AP by {delta.estimate:.4f} "
        f"(paired 95% interval {delta.low:.4f} to {delta.high:.4f}); minus LDA-shrink the gain was {delta_lda.estimate:.4f} "
        f"({delta_lda.low:.4f} to {delta_lda.high:.4f}). Ranking is measured on pre-calibration scores. "
        f"Boosting's simulated policy cost differed from the scorecard's by {cost_delta.estimate:+.4f} units per applicant "
        f"(95% interval {cost_delta.low:+.4f} to {cost_delta.high:+.4f}). "
        f"The ranking gain is {'supported' if delta.low > 0 else 'not clearly separated from zero'} on this split. "
        f"The economic gain is {'favorable and its interval excludes zero' if cost_delta.high < 0 else 'favorable in the point estimate but its interval includes zero' if cost_delta.estimate < 0 else 'not demonstrated'} "
        "under the assumed costs; without actual exposure, implementation cost and recoveries, production materiality is unproven."
    )

    def ci_wide(order, names):
        rows = []
        for m in order:
            row = {"model": m}
            for k in names:
                e = pick(m, k)
                row[k] = f"{e.estimate:.4f} [{e.low:.4f}, {e.high:.4f}]"
            rows.append(row)
        return pd.DataFrame(rows).to_markdown(index=False)

    order = ["boost", "scorecard", "lda", "boost minus scorecard", "boost minus lda"]
    ci_rank = ci_wide(order, ["AP", "ROC", "Gini", "KS"])
    ci_prob = ci_wide(order, ["LogLoss", "Brier", "Cost"])
    srch = info("search")
    tuning_table = pd.DataFrame(
        [
            dict(
                model=k,
                candidates=v["budget"],
                selected_by=v["selected_by"],
                CV_AP=f'{v["best_cv_AP"]:.4f}',
                CV_LogLoss=f'{v["best_cv_LogLoss"]:.4f}',
                seconds=f'{v["seconds"]:.1f}',
                best=short(v["best"]),
            )
            for k, v in srch.items()
        ]
    ).to_markdown(index=False)
    cv_sd = low.loc["LR", "AP_sd"]
    champ_note = (
        "The interpretable champion is fixed a priori in `config.yaml`, not chosen on test: "
        f"its tuned CV AP is {srch['LR-scorecard']['best_cv_AP']:.4f}, against {srch['LR']['best_cv_AP']:.4f} for the full 16-column LR "
        f"and {low.loc['LDA-shrink', 'AP']:.4f} for LDA-shrink, all within about one fold SD ({cv_sd:.4f})."
    )
    mono_gap = low.loc["LightGBM-mono", "AP"] - low.loc["LightGBM", "AP"]
    mono_note = (
        f"Forcing monotone risk direction (LightGBM-mono) gives CV AP {low.loc['LightGBM-mono', 'AP']:.4f} against {low.loc['LightGBM', 'AP']:.4f} unconstrained, "
        f"a difference of {mono_gap:+.4f} ({'within' if abs(mono_gap) < low.loc['LightGBM', 'AP_sd'] else 'beyond'} one fold SD)."
    )
    ties_note = ""
    if ld.deployed_distinct_scores < ld.raw_distinct_scores:
        ties_note = (
            f"**Why ranking uses raw scores.** The deployed LDA-shrink probabilities ({ld.calibration} map) take only {int(ld.deployed_distinct_scores):,} distinct values on {n_test:,} test rows "
            f"and score AP {ld.AP_deployed:.4f}; its raw scores take {int(ld.raw_distinct_scores):,} values and score AP {ld.AP:.4f}. "
            f"Measuring the calibrated version would show a {b.AP - ld.AP_deployed:.4f} boosting advantage where the like-for-like gap is {delta_lda.estimate:.4f}."
        )
    dd = dup[dup.model == "boost"].set_index("subset")
    n_dup = int(
        dd.loc["all test rows", "n"]
        - dd.loc["excluding rows duplicated in train", "n"]
    )
    dup_note = (
        f"**Duplicate check.** {n_dup} of {n_test:,} test rows have an exact feature duplicate in the training fold (the Kaggle file contains repeated rows). "
        f"Excluding them moves the boosted test AP from {dd.loc['all test rows', 'AP']:.4f} to {dd.loc['excluding rows duplicated in train', 'AP']:.4f} "
        f"and ROC-AUC from {dd.loc['all test rows', 'ROC']:.4f} to {dd.loc['excluding rows duplicated in train', 'ROC']:.4f}; the comparators are in `duplicate_check.csv`."
    )
    report = f"""# Automated Credit Default & Micro-Loan Underwriting
**Machine Learning Foundations · Capstone 6 | Independent held-out evaluation**

## Executive decision
{brief}

{outcome} Use the model as a research challenger, not an automatic lending authority. See the [model card](MODEL_CARD.md) for release conditions.

## 1. Formulation, split and data audit · 15%
The modeled event is serious delinquency (90+ days past due) within two years.\nA lender that approves someone who defaults bears assumed credit loss.\nDeclining a good applicant costs the lender opportunity and the applicant access; the latter is not monetized by this matrix.\nRanking identifies whom to examine first; a probability estimates the frequency of the event.\nA cutoff turns a probability into an action, conditional on error costs.\nNo amount of good ranking validates a probability or makes a decision legally permissible.

### Source verification
{md("verification")}

### Split ledger
{md("split", ["split", "rows", "defaults", "prevalence"])}

The source row ID is excluded from all models. Seeded stratification precedes target-aware EDA. The only full-file target statistic is the requested verification prevalence. No timestamp or reliable customer-group identifier is available: this is an internal random holdout, not temporal validation.

### Findings → decisions
* Each of the three late-count fields contains {q["late30"]} training entries coded 96/98 (per-field counts in `eda.json`). Treat them as unknown, expose an unknown-history flag, and impute inside folds rather than calling these people severely delinquent.
* Utilization peaks at {q["util_max"]:,.0f}; {q["util_over_1000"]} training values exceed 1,000. Cap at the training 99.5th percentile instead of discarding entire rows or forcing all values above 1 to equal 1.
* Median DebtRatio is {q["debt_median_missing"]:.2f} without income versus {q["debt_median_observed"]:.4f} when reported. Use separate ratio and proxy-burden fields. Scale separation suggests a coding regime, not proof of a particular currency amount.
* Default rates are {q["pd_missing_income"]:.2%} with income missing and {q["pd_known_income"]:.2%} otherwise. Keep a missingness indicator; never assume nonreporting itself is adverse.
* Zero-age training rows: {q["age_zero"]}. A non-positive age is invalid by schema: the pipeline treats it as missing, `predict.py` flags it in `data_flags`, and the subgroup audit keeps invalid ages separate.
* Largest uncleaned VIF: {vif.feature}, {vif.VIF:.2f}. Shared sentinel values and overlapping credit behaviors can inflate dependence: clean first, regularize slopes, and avoid interpreting an isolated coefficient as causal.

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

The repeat fit used {c["fit_rows"]:,} train rows, produced {c["features"]} columns and {c["nan_count"]} NaNs, with maximum repeat probability difference {c["max_repeat_difference"]}. `test_fold_scope` verifies a fitted transformer's caps do not change when transforming validation. The thin-file mask (≤2 open lines and no real-estate line) is never explicitly fed into a pipeline.

**Scorecard variant.** The interpretable champion keeps {c["scorecard_features"]} of the {c["features"]} columns: it drops `total_late`, `severity`, `any_late` and `debt_proxy`. In the full logistic regression those aggregates duplicate the individual late counts and income × debt ratio, which makes late-count and total-late coefficients unstable and in places negative (see `full_LR_OR` in section 5). The three late counts, the ratio, income and both flags carry the same information with stable signs. The decision rests on training-fold evidence (section 3) and was made before any test evaluation.

## 3. Baseline → advanced benchmark · 25%
Dummy sets the no-information precision reference. L2 LR learns an additive log-odds surface; L1 tests sparse coefficients. LDA tests a shared-covariance class-conditional model; shrinkage stabilizes covariance estimation. A shallow tree tests simple cut points but has high bias. RF averages decorrelated trees; LightGBM sequentially fits gradients and can capture conditional effects. Elastic Net (LR-EN, l1_ratio 0.5) blends both penalties. **LR-scorecard** is the {c["scorecard_features"]}-column interpretable champion fixed in `config.yaml` before the test fold was opened. **LightGBM-mono** forces risk to be non-decreasing in utilisation and in every delinquency field and non-increasing in age. None earns selection on complexity alone.

{md("cv", ["model", "imbalance", "features", "AP", "AP_sd", "ROC", "ROC_sd", "Brier", "LogLoss"])}

![Benchmark](figures/benchmark.png)

All means are across five stratified train folds; `_sd` columns are sample SDs, not confidence intervals. All metric SDs are in [the full run ledger](../artifacts/tables/cv.csv). Engineered LR achieved {low.loc["LR", "AP"]:.4f} AP, the scorecard {low.loc["LR-scorecard", "AP"]:.4f}, Elastic Net {low.loc["LR-EN", "AP"]:.4f}, LDA-shrink {low.loc["LDA-shrink", "AP"]:.4f} and boosting {low.loc["LightGBM", "AP"]:.4f}. {mono_note} The row-wise ablation shows how much signal each family recovers from raw fields alone. Class weighting changes effective misclassification costs and SMOTE changes training prevalence; neither corrects the PD scale automatically. SMOTE can interpolate fractional indicators and inconsistent engineered behaviors, especially in unscaled tree-feature space. Retain the unweighted treatment here.

**LDA diagnostic.** On class-conditional transformed columns, {(normal.p < 0.05).sum()} of {len(normal)} normality checks reject at 5% (exploratory, unadjusted). Large samples are sensitive to small deviations, but binary indicators are structurally non-Gaussian. The Frobenius norm of the class covariance difference divided by the nondefault covariance norm was {info("lda_covariance")["relative_frobenius_difference"]:.3f}. This descriptive discrepancy and the skewness ledger caution against literal generative assumptions; LDA can still rank well.

## 4. Validation, calibration and economics · 20%
The low base rate makes ROC and PR tell different stories: a small false-positive fraction of the many nondefaulters can overwhelm detected defaults. ROC measures ordering; AP weights precision by increments in recall. The random-ranking AP reference is prevalence. Log loss penalizes confident wrong answers; Brier measures squared probability error. Gini rescales ROC; KS reports maximum class separation.

### Tuning and capacity
Random search with the per-model candidate budgets below (set in `config.yaml`), five training folds each. Tree models are refitted on the best mean AP. The two logistic regressions are refitted on the best mean log loss: they are probability models whose slopes are read as odds ratios, and their AP is almost flat in C (differences far below the fold SD) while an AP-optimal C over-shrinks the slopes. ROC, AP and log loss are recorded for every candidate. [Candidate scores](../artifacts/tables/search.csv) and [spaces, winners and measured seconds](../artifacts/search.json) are preserved. This budget is a bounded comparison, not proof of global optimality.

{tuning_table}

![Train and validation curves](figures/learning_curves.png)

At the largest learning-curve size, scorecard train/CV AP were {lc[lc.model == res["interpretable"]].iloc[-1].train:.3f}/{lc[lc.model == res["interpretable"]].iloc[-1].validation:.3f}; the booster values were {lc[lc.model == "LightGBM"].iloc[-1].train:.3f}/{lc[lc.model == "LightGBM"].iloc[-1].validation:.3f}. A widening gap indicates variance; a plateau in both suggests limited signal or bias. Curves use a fixed stratified training subsample, not the test set.

### Calibration choice
{md("calibration", ["model", "method", "ECE", "LogLoss", "Brier", "AP", "distinct_scores"])}

Compare raw scores, sigmoid and isotonic mappings by held-out validation selection log loss. Only calibration-fit rows train the monotone maps; the base models are frozen. Equal-width 10-bin ECE weights absolute gaps by group size. Diagrams omit empty bins; small high-PD bins may be noisy. Isotonic maps merge scores into plateaus (`distinct_scores`), which lowers the AP and ROC of the *calibrated* scores. Ranking is therefore measured on pre-calibration scores everywhere below; calibrated probabilities are used only for log loss, Brier, ECE and decisions.

![Reliability on calibration-selection rows](figures/reliability.png)

### Locked test evaluation
**Ranking (pre-calibration scores)**

{ci_rank}

**Probability quality and policy cost (deployed probabilities, locked cutoff)**

{ci_prob}

Intervals are 2.5th–97.5th percentiles over 1,000 paired row bootstraps, conditional on this fitted policy. Differences are boosting minus the named comparator; negative log-loss, Brier and cost differences favor boosting. {outcome}

{champ_note}

{ties_note}

{dup_note}

![Final ROC and PR](figures/test_ranking.png)

### Decision frontier
A false approval costs five loss units; a false decline costs one. Correct actions cost zero. Perfect PD and fixed costs imply a one-sixth break-even cutoff. Empirical cutoffs can differ: costs are measured on a finite policy partition and calibration is imperfect. We enumerate distinct validation scores (including approve-all and decline-all), keep ties together, then use `TunedThresholdClassifierCV` on the frozen estimator. Here `cv='prefit'` is for the **threshold tuner only**, not the calibrator.

{tests}

AP and ROC in this table are ranking metrics on pre-calibration scores; Brier, log loss, approval and cost use the deployed probabilities and the locked cutoff.

{brief} Across the validation sensitivity sweep, a 2:1 ratio selected {sw.loc[2, "threshold"]:.4f} while 20:1 selected {sw.loc[20, "threshold"]:.4f}. The [full sweep](../artifacts/tables/cost_sweep.csv) is not a set of alternatives chosen on test.

![Cost vs cutoff](figures/threshold.png)\n![Approval and bad rate](figures/frontier.png)

**Decile gains:** sorted descending by PD; tied scores broken by stable row order for equal-sized descriptive groups only. Policy decisions never break score ties.

{md("gains")}

## 5. Interpretability, fairness and business recommendations · 20%
**What the explanation means.** TreeSHAP explains the underlying booster in raw log-odds units, not probability points after calibration. Highest mean absolute contributions: {top}. Permutation measures AP loss when a transformed feature is broken; correlated inputs can dilute individual importance, and permuting one derived input can create an impossible record. PDP/ICE show marginal responses on transformed axes, not causal recommendations.

![Global SHAP](figures/shap_bar.png)\n![Signed contributions](figures/shap_beeswarm.png)\n![PDP and ICE](figures/pdp_ice.png)

### Regulatory evidence
{md("regulatory", ["feature", "expected_sign", "OR", "OR_low", "OR_high", "full_LR_OR", "perm_rank", "SHAP_rank", "pdp_shape", "sign_review"])}

{md("regulatory", ["feature", "rationale"])}

Odds ratios (scorecard) reference one training SD of the transformed input, not one currency unit or an unscaled flag flip. Intervals are approximate penalized sandwich-Wald intervals conditional on preprocessing and the selected C, not post-selection or causal intervals. `full_LR_OR` is the odds ratio of the 16-column logistic regression: with the redundant aggregates its late-count and total-late odds ratios are unstable, which is why the scorecard omits them. A sign is flagged for review only when its interval excludes 1 in the unexpected direction; `not distinguishable from zero` means the data support no effect either way, and `context dependent` features carry no a-priori direction. `pdp_shape` is the empirical shape of the unconstrained booster's partial dependence (steps below 0.002 PD ignored); `non-monotone` marks where the booster departs from a scorecard-like shape. The [full regulatory table](../artifacts/tables/regulatory.csv) adds definitions, standardized LR/LDA slopes, the challenger's monotone constraints and an unpenalized statsmodels Logit cross-check on independent columns. No monotonic constraint was imposed on the main booster.

{md("agreement")}

These Spearman correlations compare the scorecard's columns, the only features all three methods score. LR ranks absolute conditional coefficients; SHAP averages absolute attribution; permutation evaluates change in AP. Agreement suggests broadly shared signal; differing ranks are not necessarily model errors. In particular, overlapping totals, weights and individual late counts can substitute for one another.

### Individual explanations
{md("local_examples")}

[Clear decline](figures/waterfall_decline.png) · [Clear approval](figures/waterfall_approve.png) · [Borderline thin-file](figures/waterfall_thin_borderline.png). See [five real held-out decline examples](../artifacts/tables/reason_examples.csv). Group related positive contributions to avoid reporting three variants of the same delinquency event. Never invent a third adverse reason when fewer than three groups increase the margin. Age is excluded from the printed reasons by policy (it still contributes to the score); pass `exclude=()` to `reasons()` to include it. These are model explanations, not legally validated adverse-action notices.

### Subgroups and drift
{md("segments", gcols)}

FPR is decline among nondefaulters; FNR is approval among defaulters. Undefined rates are blank/NaN. The thin-file group comprised {int(seg.loc["thin-file", "n"]):,} applicants with AP {seg.loc["thin-file", "AP"]:.3f} versus {seg.loc["rest", "AP"]:.3f} elsewhere; approval was {seg.loc["thin-file", "approval"]:.1%} versus {seg.loc["rest", "approval"]:.1%}. Compare prevalence alongside AP before attributing gaps to the model. Small groups need uncertainty estimates before policy changes. Under identical tuning parameters and separately validated calibration/policy, excluding age changed test AP by {a.AP - b.AP:+.4f}, ROC-AUC by {a.ROC - b.ROC:+.4f}, and decision accuracy by {100 * (a.decision_accuracy - b.decision_accuracy):+.2f} percentage points. Age exclusion does not remove proxies.

Largest train/test PSI: {maxpsi.feature}, {maxpsi.PSI:.4f}. [Every raw field and score](../artifacts/tables/psi.csv) uses train-defined quantile bins, a missing bin and half-count smoothing. This random split tests internal stability only, not drift over time.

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
"""
    (R / "REPORT.md").write_text(report)
    (R / "MODEL_CARD.md").write_text(f"""# Model card · research challenger

**Intended use:** offline education and comparison of two-year serious-delinquency scores. **Not for:** autonomous lending, adverse-action notices, legal compliance claims, or predicting realized loan losses. The data are from Kaggle Give Me Some Credit, not a sample from a specific NBFC.

**Model:** engineered, unweighted LightGBM with {sel.loc["boost", "calibration"]} probability mapping; threshold {b.threshold:.6f}. See config, search ledger and metadata for reproducibility. The thin-file mask is evaluation-only; age is an input to the main academic benchmark. Interpretable comparator: {c["scorecard_features"]}-column L2 logistic-regression scorecard ({sel.loc["scorecard", "calibration"]} probability mapping). Reason codes never print age by policy, and `predict.py` reports per-row data-quality flags (`data_flags`).

## Performance and calibration
{tests}

{brief} {outcome}

## Segment evaluation
{md("segments", gcols)}

Calibration ECE uses ten equal-width bins. The raw/Platt/isotonic comparison is in `artifacts/tables/calibration.csv`. Subgroup estimates have different prevalences and sample sizes. The age-excluded challenger changes AP by {a.AP - b.AP:+.4f}; omission is not proof of fairness.

## Limitations and oversight
No true alternative data, temporal split, verified thin-file indicator, exposure or realized monetary costs. Age may be restricted; causal explanations and fairness certification are unsupported. Use the full report §5 before proposing any deployment. Provide independent review, corrected-data rescores and appeals.

## Monitoring and retraining
Monthly input/score PSI, reporting completeness and segment approval reviews. PSI >0.10: investigate; >0.25: escalate. After outcomes mature, monitor AP, ECE, Brier, realized cost, FPR and FNR. Investigate sustained AP degradation >10% relative or ECE >0.05 across two adequately sized vintages. Retrain only on verified new labels and release after external validation and independent approval. No automatic rejection or retraining trigger is authorized by this card.
""")
    rd = ROOT / "README.md"
    s = rd.read_text().split("\n## Measured result")[0]
    rd.write_text(s + "\n## Measured result\n" + brief + " " + outcome + "\n")
    versions = {
        line.split("==")[0]: version(line.split("==")[0])
        for line in (ROOT / "requirements.txt").read_text().splitlines()
        if "==" in line
    }
    dump(
        A / "metadata.json",
        dict(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            python=platform.python_version(),
            seed=SEED,
            versions=versions,
            data_sha256=hashlib.sha256((ROOT / C["raw"]).read_bytes()).hexdigest(),
            test=res["test"],
            threshold=b.threshold,
        ),
    )
    dump(
        A / "metrics.json",
        dict(
            results=res,
            verification=info("eda"),
            pipeline=info("pipeline_checks"),
            tables={
                f.stem: json.loads(
                    pd.read_csv(f).to_json(orient="records", double_precision=15)
                )
                for f in T.glob("*.csv")
            },
        ),
    )
    notebooks()
    print(brief)


if __name__ == "__main__":
    run()
