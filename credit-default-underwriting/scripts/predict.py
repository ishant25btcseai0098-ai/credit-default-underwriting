import argparse, sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib, pandas as pd, numpy as np
from credit.data import A, HEADERS
from credit.explain import reasons


LATE = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]


def flags(x):
    """Per-row data-quality notes. The pipeline already handles each case (invalid ages and
    placeholder codes become missing values); the flags make that handling visible."""
    checks = {
        "invalid_age_treated_as_missing": x["age"] <= 0,
        "age_missing": x["age"].isna(),
        "delinquency_placeholder_96_98_treated_as_unknown": x[LATE]
        .isin([96, 98])
        .any(axis=1),
        "income_missing": x["MonthlyIncome"].isna(),
    }
    out = [[] for _ in range(len(x))]
    for name, mask in checks.items():
        for i in np.flatnonzero(mask.to_numpy()):
            out[i].append(name)
    return [json.dumps(f) for f in out]


def predict(df, b):
    missing = set(HEADERS) - set(df)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    x = df[HEADERS].apply(pd.to_numeric, errors="raise")
    if np.isinf(x.to_numpy(dtype=float)).any() or (x < 0).any().any():
        raise ValueError("Infinite or negative credit fields are invalid")
    p = b["calibrated"].predict_proba(x)[:, 1]
    decline = p >= b["threshold"]
    r = [[] for _ in p]
    if decline.any():
        for i, why in zip(np.flatnonzero(decline), reasons(b["base"], x.loc[decline])):
            r[i] = why
    return pd.DataFrame(
        {
            "PD": p,
            "decision": np.where(decline, "decline", "approve"),
            "reasons": [json.dumps(z) for z in r],
            "data_flags": flags(x),
        }
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(
        description="Research-only two-year delinquency scoring; load only trusted model files."
    )
    a.add_argument("input", type=Path)
    a.add_argument("--output", type=Path, required=True)
    args = a.parse_args()
    x = (
        pd.read_json(args.input)
        if args.input.suffix.lower() == ".json"
        else pd.read_csv(args.input)
    )
    predict(x, joblib.load(A / "model.joblib")).to_csv(args.output, index=False)
