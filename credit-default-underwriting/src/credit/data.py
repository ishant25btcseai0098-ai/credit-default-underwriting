from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[2]
C = yaml.safe_load((ROOT / "config.yaml").read_text())
SEED = C["seed"]
A = ROOT / C["artifacts"]
T = A / "tables"
R = ROOT / C["reports"]
F = R / "figures"
for d in (A, T, R, F):
    d.mkdir(parents=True, exist_ok=True)
TARGET = "SeriousDlqin2yrs"
NAMES = (
    "util age late30 debt_ratio income lines late90 estate late60 dependents".split()
)
HEADERS = "RevolvingUtilizationOfUnsecuredLines age NumberOfTime30-59DaysPastDueNotWorse DebtRatio MonthlyIncome NumberOfOpenCreditLinesAndLoans NumberOfTimes90DaysLate NumberRealEstateLoansOrLines NumberOfTime60-89DaysPastDueNotWorse NumberOfDependents".split()


def table(name, df):
    df.to_csv(T / (name + ".csv"), index=False)
    return df


def dump(path, obj):
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=lambda v: v.item() if isinstance(v, np.generic) else str(v),
            allow_nan=False,
        )
    )


def load():
    path = ROOT / C["raw"]
    if not path.is_file():
        raise SystemExit(f"Place the labeled cs-training.csv at {path}")
    df = pd.read_csv(path, index_col=0)
    assert set(df) == set([TARGET] + HEADERS) and df.index.is_unique
    y = df.pop(TARGET)
    assert set(y.unique()) == {0, 1}
    X = df[HEADERS].set_axis(NAMES, axis=1)
    a, h = train_test_split(
        X.index, test_size=C["validation"] + C["test"], random_state=SEED, stratify=y
    )
    b, c = train_test_split(
        h,
        test_size=C["test"] / (C["validation"] + C["test"]),
        random_state=SEED,
        stratify=y.loc[h],
    )
    assert not (set(a) & set(b) or set(a) & set(c) or set(b) & set(c))
    return [(X.loc[i], y.loc[i]) for i in (a, b, c)]


def thin(x):
    return (x.lines <= 2) & (x.estate == 0)


def audit():
    ds = load()
    x, y = ds[0]
    allx = pd.concat([d[0] for d in ds])
    ally = pd.concat([d[1] for d in ds])
    observed = [
        len(allx),
        len(allx.columns),
        ally.mean(),
        allx.income.isna().mean(),
        allx.dependents.isna().mean(),
    ]
    exp = [150000, 10, 0.0668, 0.198, 0.026]
    tol = [0, 0, 0.001, 0.002, 0.002]
    checks = table(
        "verification",
        pd.DataFrame(
            {
                "check": [
                    "rows",
                    "predictors",
                    "default_rate",
                    "missing_income",
                    "missing_dependents",
                ],
                "observed": observed,
                "expected": exp,
                "within_tolerance": np.abs(np.subtract(observed, exp)) <= tol,
            }
        ),
    )
    print(checks.to_string(index=False))
    print(
        table(
            "split",
            pd.DataFrame(
                [
                    dict(
                        split=n,
                        rows=len(z),
                        defaults=v.sum(),
                        prevalence=v.mean(),
                        id_sha256=hashlib.sha256(
                            np.sort(z.index).tobytes()
                        ).hexdigest(),
                    )
                    for n, (z, v) in zip(["train", "validation", "test"], ds)
                ]
            ),
        ).to_string(index=False)
    )
    table(
        "eda",
        x.describe(percentiles=[0.5, 0.95, 0.99, 0.995])
        .T.assign(missing=x.isna().sum())
        .rename_axis("feature")
        .reset_index(),
    )
    bins = []
    for col, s in x.items():
        g = (
            pd.qcut(s, 10, duplicates="drop").astype(str)
            if s.nunique() > 15 and col not in ("late30", "late60", "late90")
            else s.astype(str)
        )
        bins.append(
            pd.DataFrame({"bin": g, "y": y})
            .groupby("bin")
            .y.agg(["size", "mean"])
            .reset_index()
            .assign(feature=col)
        )
    table("default_by_feature", pd.concat(bins))
    table("correlation", x.corr(method="spearman").rename_axis("feature").reset_index())
    z = x.fillna(x.median())
    m = np.c_[np.ones(len(z)), z]
    table(
        "vif",
        pd.DataFrame(
            {
                "feature": NAMES,
                "VIF": [variance_inflation_factor(m, i + 1) for i in range(len(NAMES))],
            }
        ),
    )
    q = {k: int(x[k].isin([96, 98]).sum()) for k in ["late30", "late60", "late90"]}
    q.update(
        age_zero=int((x.age == 0).sum()),
        util_max=x.util.max(),
        util_over_1000=int((x.util > 1000).sum()),
        debt_median_missing=x.loc[x.income.isna(), "debt_ratio"].median(),
        debt_median_observed=x.loc[x.income.notna(), "debt_ratio"].median(),
        pd_missing_income=y[x.income.isna()].mean(),
        pd_known_income=y[x.income.notna()].mean(),
    )
    dump(A / "eda.json", q)
    print(q)


if __name__ == "__main__":
    audit()
