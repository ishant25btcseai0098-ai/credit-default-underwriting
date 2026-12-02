import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib, shap
import statsmodels.api as sm
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from scipy.linalg import qr
from .data import *
from .pipelines import MONOTONE

LABEL = {
    "util": "Use of available revolving credit",
    "age": "Age at application",
    "late30": "30–59 day late-payment history",
    "late60": "60–89 day late-payment history",
    "late90": "90+ day late-payment history",
    "debt_ratio": "Debt relative to reported income",
    "income": "Reported monthly income",
    "lines": "Number of open credit accounts",
    "estate": "Number of property credit lines",
    "dependents": "Reported dependent count",
    "income_missing": "Income reporting status",
    "delinq_unknown": "Incomplete delinquency record",
    "total_late": "Total reported late payments",
    "severity": "Severity of late-payment history",
    "any_late": "Presence of past delinquency",
    "debt_proxy": "Estimated debt burden",
}
GROUP = {k: k for k in LABEL}
GROUP.update(
    {
        k: "delinquency history"
        for k in [
            "late30",
            "late60",
            "late90",
            "total_late",
            "severity",
            "any_late",
            "delinq_unknown",
        ]
    }
)
GROUP.update(income_missing="income", debt_proxy="debt_ratio")


# Business expectation for the sign of each feature's effect on default odds
# ("?" = no a-priori direction; the data decide and the report says so).
EXPECTED = {
    "util": "+",
    "age": "-",
    "late30": "+",
    "late60": "+",
    "late90": "+",
    "debt_ratio": "+",
    "income": "-",
    "lines": "?",
    "estate": "?",
    "dependents": "+",
    "income_missing": "?",
    "delinq_unknown": "+",
    "total_late": "+",
    "severity": "+",
    "any_late": "+",
    "debt_proxy": "+",
}
# One business rationale per feature (shown in the regulatory table). Figures quoted here
# are training-split observations from this project's EDA.
RATIONALE = {
    "util": "Share of available revolving credit in use. High utilisation signals liquidity stress; the strongest and most intuitive risk driver.",
    "age": "Proxy for repayment-history length and life stage; default falls from 11.2% (<30) to 3.3% (60+) in training. Age is a restricted attribute in many lending settings, so an age-excluded variant is evaluated.",
    "late30": "Count of 30-59 day late payments in the past two years (placeholder codes 96/98 treated as unknown). Direct repayment-behaviour evidence; more lates should never lower risk.",
    "late60": "Count of 60-89 day late payments (96/98 treated as unknown). Same logic as late30 with a more serious delay band.",
    "late90": "Count of 90+ day late payments (96/98 treated as unknown). The most serious delinquency band and the same event as the target definition.",
    "debt_ratio": "Monthly debt payments relative to income, defined only when income is reported (otherwise the field behaves like a raw amount). A higher burden leaves less capacity to repay.",
    "income": "Reported monthly income, capped at the training 99.5th percentile. Higher income adds repayment capacity, but its effect is small once debt burden and the reporting flag are in the model.",
    "lines": "Open credit lines and loans. Ambiguous: very few lines mean a thin history (12.9% default with 0-2 lines in training) while many lines mean more leverage; direction is data-driven.",
    "estate": "Real-estate loans or lines. Signals asset ownership and also mortgage obligations; not monotone in training (8.3% default with none, 5.2% with one, 6.4% with two or more), so no direction is asserted.",
    "dependents": "Number of dependents (missing values imputed). More dependents reduce disposable income; a weak positive association with default in training.",
    "income_missing": "Flag for income not reported. Non-reporters default slightly less often in training (5.45% vs 6.99%); a data-collection regime marker, not a causal factor.",
    "delinq_unknown": "Flag for a delinquency count carrying placeholder code 96/98. Rare (0.18% of training rows) but 52.5% defaulted; a data-quality marker that needs a business owner before use.",
    "total_late": "Sum of the three late counts (log scale). Redundant with the individual counts and severity; kept in the boosted model, dropped from the scorecard.",
    "severity": "Weighted late count 1x(30-59) + 2x(60-89) + 3x(90+), log scale. Summarises how serious the repayment history is; redundant with the late counts, so dropped from the scorecard.",
    "any_late": "Flag for at least one late payment. Redundant with the late counts; dropped from the scorecard.",
    "debt_proxy": "Estimated debt amount: ratio x (income + 1) when income is reported, otherwise the raw field. A heuristic that needs external validation; dropped from the scorecard because it duplicates income x debt ratio.",
}


def review(expected, lo, hi):
    """Sign review that respects uncertainty: flag only when the interval excludes 1
    in the unexpected direction."""
    if pd.isna(lo):
        return "not in scorecard"
    if expected == "+":
        return (
            "review: unexpected negative"
            if hi < 1
            else "expected" if lo > 1 else "not distinguishable from zero"
        )
    if expected == "-":
        return (
            "review: unexpected positive"
            if lo > 1
            else "expected" if hi < 1 else "not distinguishable from zero"
        )
    return "context dependent"


def lr_table(lr, x, y):
    """Standardised-slope odds ratios with approximate penalised sandwich-Wald intervals
    and an unpenalised statsmodels Logit cross-check on linearly independent columns."""
    zz = lr[:2].transform(x)
    names = zz.columns
    X = sm.add_constant(zz).to_numpy()
    coef = lr[-1].coef_[0]
    p = lr.predict_proba(x)[:, 1]
    w = p * (1 - p)
    reg = np.diag([0] + [1 / lr[-1].C] * len(coef))
    h = np.linalg.pinv((X.T * w) @ X + reg)
    sand = h @ ((X.T * ((np.asarray(y) - p) ** 2)) @ X) @ h
    se = np.sqrt(np.maximum(0, np.diag(sand)[1:]))
    _, rr, ix = qr(X, mode="economic", pivoting=True)
    ix = np.sort(ix[: np.linalg.matrix_rank(rr)])
    fit = sm.Logit(y, X[:, ix]).fit(disp=0)
    cross = np.full(X.shape[1], np.nan)
    cross[ix] = np.asarray(fit.params)
    return pd.DataFrame(
        dict(
            feature=names,
            LR_coef=coef,
            OR=np.exp(coef),
            OR_low=np.exp(coef - 1.96 * se),
            OR_high=np.exp(coef + 1.96 * se),
            Logit_coef=cross[1:],
        )
    )


def pdp_shape(model, z, feature, tol=0.002, grid=15):
    """Empirical shape of the booster's average partial dependence, in PD units.

    Brute force: set the feature to each grid value for every row and average the
    predicted probability. (scikit-learn's partial_dependence fails on two-valued flags
    in the pinned version, so the loop is written out.) Steps smaller than tol are ignored.
    """
    v = z[feature].dropna()
    u = np.unique(v)
    if len(u) > grid:
        u = np.unique(np.quantile(v, np.linspace(0.05, 0.95, grid)))
    if len(u) < 2:
        return "flat"
    avg = np.array(
        [model.predict_proba(z.assign(**{feature: g}))[:, 1].mean() for g in u]
    )
    d = np.diff(avg)
    if np.abs(d).max() <= tol:
        return "flat"
    if d.min() >= -tol:
        return "increasing"
    if d.max() <= tol:
        return "decreasing"
    return "non-monotone"


def reasons(base, x, exclude=("age",)):
    """Top-3 plain-English adverse factors per row (TreeSHAP log-odds, grouped).
    Attributes in `exclude` still affect the score but are never printed as a reason
    (default: age, a restricted attribute in many lending settings)."""
    z = base[:2].transform(x)
    phi = base[-1].booster_.predict(z, pred_contrib=True)[:, :-1]
    groups = pd.DataFrame(phi, columns=z.columns).T.groupby(GROUP).sum().T
    groups = groups.drop(columns=[k for k in exclude if k in groups])
    # Do not pad with factors that reduced risk; some rows have fewer than three adverse groups.
    return [
        [
            "The "
            + LABEL.get(k, k).lower()
            + " increased estimated risk relative to the model baseline."
            for k, v in row.sort_values(ascending=False).items()
            if v > 1e-8
        ][:3]
        for _, row in groups.iterrows()
    ]


def run():
    (x, y), _, (xt, yt) = load()
    b = joblib.load(A / "model.joblib")
    base = b["base"]
    lin = joblib.load(A / "linear.joblib")
    xs = xt.sample(min(1800, len(xt)), random_state=SEED)
    z = base[:2].transform(xs)
    model = base[-1]
    # One row per boosted-model feature; scorecard / LDA statistics are merged by name
    # because the scorecard intentionally has fewer columns.
    d = pd.DataFrame({"feature": z.columns})
    d["meaning"] = d.feature.map(LABEL)
    d["rationale"] = d.feature.map(RATIONALE)
    d["expected_sign"] = d.feature.map(EXPECTED)
    d = d.merge(lr_table(lin["scorecard"], x, y), on="feature", how="left")
    full = lr_table(lin["full"], x, y)[["feature", "OR"]]
    d = d.merge(full.rename(columns={"OR": "full_LR_OR"}), on="feature", how="left")
    lda = lin["lda"]
    ldac = pd.DataFrame(
        {
            "feature": lda[:2].transform(x.iloc[:5]).columns,
            "LDA_coef": lda[-1].coef_[0],
        }
    )
    d = d.merge(ldac, on="feature", how="left")
    d["in_scorecard"] = d.LR_coef.notna()
    d["direction"] = np.where(
        ~d.in_scorecard,
        "not in scorecard",
        np.where(d.LR_coef >= 0, "higher modeled odds", "lower modeled odds"),
    )
    d["sign_review"] = [
        review(e, lo, hi) for e, lo, hi in zip(d.expected_sign, d.OR_low, d.OR_high)
    ]
    per = permutation_importance(
        model,
        z,
        yt.loc[xs.index],
        scoring="average_precision",
        n_repeats=5,
        random_state=SEED,
    )
    expl = shap.TreeExplainer(model)
    phi = expl(z, check_additivity=False)
    d["permutation_AP_loss"] = per.importances_mean
    d["mean_abs_SHAP"] = np.abs(phi.values).mean(axis=0)
    d["LR_rank"] = d.LR_coef.abs().rank(ascending=False)
    d["perm_rank"] = d.permutation_AP_loss.rank(ascending=False)
    d["SHAP_rank"] = d.mean_abs_SHAP.rank(ascending=False)
    d["pdp_shape"] = [pdp_shape(model, z, f) for f in d.feature]
    d["constraint_in_challenger"] = [
        {1: "+1 (non-decreasing)", -1: "-1 (non-increasing)"}.get(MONOTONE.get(f, 0), "none")
        for f in d.feature
    ]
    table("regulatory", d)
    # Agreement is measured on the features every method scores (the scorecard's columns).
    common = d[d.in_scorecard]
    table(
        "agreement",
        pd.DataFrame(
            {
                "LR_rank": common.LR_coef.abs(),
                "perm_rank": common.permutation_AP_loss,
                "SHAP_rank": common.mean_abs_SHAP,
            }
        )
        .corr(method="spearman")
        .rename_axis("ranking")
        .reset_index(),
    )
    for name, func in [
        ("shap_bar", shap.plots.bar),
        ("shap_beeswarm", shap.plots.beeswarm),
    ]:
        func(phi, max_display=16, show=False)
        plt.tight_layout()
        plt.savefig(F / (name + ".png"), bbox_inches="tight", dpi=130)
        plt.close("all")
    top = d.nlargest(4, "mean_abs_SHAP").feature.tolist()
    PartialDependenceDisplay.from_estimator(
        model,
        z,
        top,
        kind="both",
        subsample=45,
        grid_resolution=15,
        random_state=SEED,
        method="brute",
        n_cols=2,
    )
    plt.gcf().set_size_inches(10, 7)
    plt.tight_layout()
    plt.savefig(F / "pdp_ice.png", dpi=140)
    plt.close("all")
    p = b["calibrated"].predict_proba(xt)[:, 1]
    score = pd.Series(p, index=xt.index)
    t = b["threshold"]
    mask = thin(xt)
    ids = [score.idxmax(), score.idxmin(), (score[mask] - t).abs().idxmin()]
    local = []
    for name, i in zip(["decline", "approve", "thin_borderline"], ids):
        row = xt.loc[[i]]
        e = expl(base[:2].transform(row), check_additivity=False)
        shap.plots.waterfall(e[0], show=False)
        plt.gcf().set_size_inches(9, 6)
        plt.savefig(F / ("waterfall_" + name + ".png"), bbox_inches="tight", dpi=130)
        plt.close("all")
        local.append(
            dict(
                example=name,
                id=i,
                PD=score[i],
                decline=bool(score[i] >= t),
                thin=bool(mask[i]),
            )
        )
    table("local_examples", pd.DataFrame(local))
    sel = xt.loc[score[score >= t].index[:5]]
    table(
        "reason_examples",
        pd.DataFrame(
            {
                "id": sel.index,
                "PD": score.loc[sel.index],
                "adverse_factors": reasons(base, sel),
            }
        ),
    )
    print(
        d.nlargest(4, "mean_abs_SHAP")[
            ["feature", "mean_abs_SHAP", "perm_rank"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
