import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from .features import CreditFeatures
from .data import SEED, A, HEADERS, dump, load

# The regulatory scorecard drops engineered columns that duplicate the individual late
# counts (total_late, severity, any_late) or income x debt ratio (debt_proxy). Keeping them
# makes logistic-regression signs unstable (e.g. a negative late-30 coefficient).
SCORECARD_DROP = ("total_late", "severity", "any_late", "debt_proxy")
# Business-logic risk direction imposed on the monotone-constrained LightGBM challenger.
MONOTONE = {
    "util": 1,
    "late30": 1,
    "late60": 1,
    "late90": 1,
    "total_late": 1,
    "severity": 1,
    "any_late": 1,
    "age": -1,
}


def columns(engineered=True, age=True, drop=()):
    """Column order produced by CreditFeatures; needed to align monotone constraints."""
    probe = pd.DataFrame([[0.0] * len(HEADERS)], columns=HEADERS)
    return CreditFeatures(engineered, age, drop).prepare(probe).columns.tolist()


def pipeline(name, mode="plain", engineered=True, age=True):
    weight = "balanced" if mode == "weighted" else None
    drop = SCORECARD_DROP if name == "LR-scorecard" else ()
    if name == "Dummy":
        model = DummyClassifier(strategy="prior")
    elif name == "LR-EN":
        model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.5,
            max_iter=2000,
            random_state=SEED,
            class_weight=weight,
        )
    elif name.startswith("LR"):
        model = LogisticRegression(
            penalty="l1" if name == "LR-L1" else "l2",
            solver="liblinear" if name == "LR-L1" else "lbfgs",
            max_iter=500,
            random_state=SEED,
            class_weight=weight,
        )
    elif name.startswith("LDA"):
        model = LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage="auto" if name.endswith("shrink") else None
        )
    elif name == "Tree":
        model = DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=100, random_state=SEED
        )
    elif name == "RF":
        model = RandomForestClassifier(
            n_estimators=40,
            max_depth=10,
            min_samples_leaf=35,
            n_jobs=2,
            random_state=SEED,
        )
    elif name in ("LightGBM", "LightGBM-mono"):
        model = LGBMClassifier(
            n_estimators=90,
            num_leaves=15,
            learning_rate=0.07,
            min_child_samples=80,
            n_jobs=2,
            verbosity=-1,
            random_state=SEED,
            class_weight=weight,
            deterministic=True,
            force_col_wise=True,
            # LightGBM-mono: constraint vector is aligned to the default column set.
            monotone_constraints=(
                [MONOTONE.get(c, 0) for c in columns(engineered, age, drop)]
                if name == "LightGBM-mono"
                else None
            ),
        )
    else:
        raise ValueError(name)
    impute = SimpleImputer(strategy="median")
    lin = name.startswith(("LR", "LDA"))  # LR-L1, LR-EN, LR-scorecard included
    prep = ColumnTransformer(
        [
            (
                "numeric",
                make_pipeline(impute, StandardScaler()) if lin else impute,
                make_column_selector(dtype_include=np.number),
            )
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    return Pipeline(
        [
            ("features", CreditFeatures(engineered, age, drop)),
            ("prep", prep),
            ("sample", SMOTE(random_state=SEED) if mode == "SMOTE" else "passthrough"),
            ("model", model),
        ]
    )


def verify():
    (x, y), *_ = load()
    a = pipeline("LR")
    b = pipeline("LR")
    a.fit(x, y)
    b.fit(x, y)
    z = a[:2].transform(x)
    sc = pipeline("LR-scorecard").fit(x, y)
    mono = pipeline("LightGBM-mono").fit(x.iloc[:5000], y.iloc[:5000])
    out = dict(
        train_rows=len(x),
        fit_rows=a[0].n_fit_,
        features=z.shape[1],
        scorecard_features=len(sc[0].names_),
        monotone_constraints_aligned=bool(
            mono[:2].transform(x.iloc[:5]).columns.tolist() == columns()
            and len(mono[-1].get_params()["monotone_constraints"]) == z.shape[1]
        ),
        nan_count=int(z.isna().sum().sum()),
        max_repeat_difference=float(abs(a.predict_proba(x) - b.predict_proba(x)).max()),
    )
    assert out["nan_count"] == out["max_repeat_difference"] == 0
    assert out["monotone_constraints_aligned"]
    dump(A / "pipeline_checks.json", out)
    print(out)


if __name__ == "__main__":
    verify()
