import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    roc_curve,
)
from scipy.stats import normaltest
from .data import load, table, SEED, A, dump
from .pipelines import pipeline

CV = StratifiedKFold(5, shuffle=True, random_state=SEED)
SC = {
    "AP": "average_precision",
    "ROC": "roc_auc",
    "Brier": "neg_brier_score",
    "LogLoss": "neg_log_loss",
}


def benchmark():
    (x, y), *_ = load()
    rows = []
    specs = (
        [
            (n, "plain", True)
            for n in [
                "Dummy",
                "LR",
                "LR-scorecard",
                "LR-L1",
                "LR-EN",
                "LDA",
                "LDA-shrink",
                "Tree",
                "RF",
                "LightGBM",
                "LightGBM-mono",
            ]
        ]
        + [(n, m, True) for n in ["LR", "LightGBM"] for m in ["weighted", "SMOTE"]]
        + [(n, "plain", False) for n in ["LR", "LightGBM"]]
    )
    for n, m, eng in specs:
        scores = cross_validate(
            pipeline(n, m, eng), x, y, cv=CV, scoring=SC, error_score="raise"
        )
        r = dict(model=n, imbalance=m, features="engineered" if eng else "raw")
        for k in SC:
            v = scores["test_" + k] * (-1 if k in ["Brier", "LogLoss"] else 1)
            r[k] = v.mean()
            r[k + "_sd"] = v.std(ddof=1)
        rows.append(r)
        table("cv", pd.DataFrame(rows))
        print(n, m, eng, round(r["AP"], 4), round(r["Brier"], 4), flush=True)
    p = pipeline("LDA")
    z = p[:2].fit_transform(x, y)
    c0 = z[y == 0].cov()
    c1 = z[y == 1].cov()
    table(
        "lda_normality",
        pd.DataFrame(
            [
                dict(
                    feature=k,
                    group=j,
                    p=normaltest(z.loc[y == j, k]).pvalue,
                    skew=z.loc[y == j, k].skew(),
                )
                for k in z
                for j in (0, 1)
            ]
        ),
    )
    dump(
        A / "lda_covariance.json",
        {"relative_frobenius_difference": np.linalg.norm(c1 - c0) / np.linalg.norm(c0)},
    )


def metrics(y, p):
    f, t, _ = roc_curve(y, p)
    r = roc_auc_score(y, p)
    return dict(
        ROC=r,
        Gini=2 * r - 1,
        KS=max(t - f),
        AP=average_precision_score(y, p),
        LogLoss=log_loss(y, p, labels=[0, 1]),
        Brier=brier_score_loss(y, p),
    )


def reliability(y, p):
    d = pd.DataFrame({"y": np.asarray(y), "p": p})
    return (
        d.groupby(
            pd.cut(d.p, np.linspace(0, 1, 11), include_lowest=True), observed=True
        )
        .agg(n=("y", "size"), observed=("y", "mean"), predicted=("p", "mean"))
        .reset_index(drop=True)
    )


def ece(y, p):
    d = reliability(y, p)
    return np.average(abs(d.observed - d.predicted), weights=d.n)


if __name__ == "__main__":
    benchmark()
