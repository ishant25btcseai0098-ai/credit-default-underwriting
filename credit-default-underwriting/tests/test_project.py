import sys, subprocess, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pytest, numpy as np, pandas as pd, joblib
from credit.data import *
from credit.features import CreditFeatures
from credit.pipelines import pipeline
from credit.evaluate import metrics
from credit.costs import loss, curve


@pytest.fixture(scope="module")
def ds():
    return load()


def test_config():
    assert C["seed"] == 42 and abs(C["train"] + C["validation"] + C["test"] - 1) < 1e-12


def test_split(ds):
    ids = [set(x.index) for x, y in ds]
    assert len(set.union(*ids)) == sum(map(len, ids))


def test_placeholders(ds):
    x = ds[0][0]
    f = CreditFeatures().fit(x)
    i = x.late30.isin([96, 98])
    assert i.any() and f.transform(x.loc[i]).late30.isna().all()


def test_fold_scope(ds):
    x, y = ds[0]
    m = pipeline("LR").fit(x.iloc[:1800], y.iloc[:1800])
    caps = m[0].caps_.copy()
    z = m[:2].transform(ds[1][0].iloc[:100])
    assert np.isfinite(z).all().all() and m[0].n_fit_ == 1800
    pd.testing.assert_series_equal(caps, m[0].caps_)


def test_seed(ds):
    x, y = ds[0]
    x = x.iloc[:1500]
    y = y.loc[x.index]
    assert metrics(y, pipeline("LR").fit(x, y).predict_proba(x)[:, 1]) == metrics(
        y, pipeline("LR").fit(x, y).predict_proba(x)[:, 1]
    )


def test_bounds(ds):
    p = joblib.load(A / "model.joblib")["calibrated"].predict_proba(ds[1][0].iloc[:300])
    assert ((p >= 0) & (p <= 1)).all()


def test_cost_curve(ds):
    x, y = ds[1]
    x = x.iloc[:100]
    y = y.loc[x.index]
    p = joblib.load(A / "model.joblib")["calibrated"].predict_proba(x)[:, 1]
    d = curve(y, p, 5)
    assert all(np.isclose(loss(y, p >= r.threshold, 5), r.cost) for r in d.itertuples())


@pytest.mark.parametrize("ext", ["json", "csv"])
def test_round_trip(ds, tmp_path, ext):
    x = ds[1][0].iloc[:10].set_axis(HEADERS, axis=1)
    i = tmp_path / ("in." + ext)
    o = tmp_path / "out.csv"
    x.to_json(i, orient="records", double_precision=15) if ext == "json" else x.to_csv(
        i, index=False
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/predict.py"), str(i), "--output", str(o)],
        check=True,
    )
    out = pd.read_csv(o)
    b = joblib.load(A / "model.joblib")
    assert np.allclose(out.PD, b["calibrated"].predict_proba(x)[:, 1])
    assert all(len(json.loads(s)) <= 3 for s in out.reasons)
    assert all(isinstance(json.loads(s), list) for s in out.data_flags)


def test_predict_flags(ds):
    sys.path.insert(0, str(ROOT / "scripts"))
    import predict as P

    b = joblib.load(A / "model.joblib")
    x = ds[1][0].iloc[:3].set_axis(HEADERS, axis=1).copy()
    x.iloc[0, HEADERS.index("age")] = 0
    x.iloc[1, HEADERS.index("NumberOfTimes90DaysLate")] = 98
    x.iloc[2, HEADERS.index("MonthlyIncome")] = np.nan
    f = [json.loads(s) for s in P.predict(x, b).data_flags]
    assert "invalid_age_treated_as_missing" in f[0]
    assert "delinquency_placeholder_96_98_treated_as_unknown" in f[1]
    assert "income_missing" in f[2]


def test_reasons_exclude_age(ds):
    from credit.explain import reasons

    b = joblib.load(A / "model.joblib")
    x, y = ds[1]
    p = pd.Series(b["calibrated"].predict_proba(x)[:, 1], index=x.index)
    risky = x.loc[p.nlargest(1500).index]
    assert all("age at application" not in r for row in reasons(b["base"], risky) for r in row)
    # The exclusion is a switch, not a deletion: with it off, age does appear for some rows.
    assert any(
        "age at application" in r
        for row in reasons(b["base"], risky, exclude=())
        for r in row
    )


def test_monotone_constraints(ds):
    from credit.pipelines import columns

    x, y = ds[0]
    m = pipeline("LightGBM-mono").fit(x.iloc[:6000], y.iloc[:6000])
    assert m[:2].transform(x.iloc[:5]).columns.tolist() == columns()
    assert len(m[-1].get_params()["monotone_constraints"]) == len(columns())
    probe = ds[1][0].iloc[:200]
    for feat, grid in [("util", [0, 0.3, 1, 3]), ("late90", [0, 1, 2, 5])]:
        p = np.vstack([m.predict_proba(probe.assign(**{feat: g}))[:, 1] for g in grid])
        assert (np.diff(p, axis=0) >= -1e-12).all()


def test_scorecard(ds):
    from credit.pipelines import SCORECARD_DROP

    sc = joblib.load(A / "linear.joblib")["scorecard"]
    names = sc[:2].transform(ds[0][0].iloc[:5]).columns
    assert not set(SCORECARD_DROP) & set(names)
    coef = pd.Series(sc[-1].coef_[0], index=names)
    assert (coef[["util", "late30", "late60", "late90"]] > 0).all() and coef["age"] < 0


def test_ranking_uses_raw_scores(ds):
    t = pd.read_csv(T / "test.csv").set_index("model")
    # A monotone calibration map can merge scores but never create new distinct values.
    assert (t.raw_distinct_scores >= t.deployed_distinct_scores).all()
    z, zy = ds[2]
    m = metrics(zy, joblib.load(A / "model.joblib")["base"].predict_proba(z)[:, 1])
    assert np.isclose(m["AP"], t.loc["boost", "AP"]) and np.isclose(m["ROC"], t.loc["boost", "ROC"])
