import numpy as np
import pandas as pd
from sklearn.model_selection import TunedThresholdClassifierCV
from sklearn.metrics import make_scorer


def loss(y, d, ratio):
    return np.mean(ratio * ((y == 1) & (d == 0)) + 1.0 * ((y == 0) & (d == 1)))


def curve(y, p, ratio):
    # Group tied scores: a single cutoff cannot split one isotonic plateau.
    g = pd.DataFrame({"p": p, "y": np.asarray(y)}).groupby("p").y.agg(["size", "sum"])
    n = np.r_[0, g["size"].cumsum()]
    bad = np.r_[0, g["sum"].cumsum()]
    good = n - bad
    n_good = len(y) - sum(y)
    return pd.DataFrame(
        {
            "threshold": np.r_[g.index, np.nextafter(g.index[-1], np.inf)],
            "cost": (ratio * bad + n_good - good) / len(y),
            "approval": n / len(y),
            "approved_bad_rate": np.divide(
                bad, n, out=np.full(len(n), np.nan), where=n > 0
            ),
        }
    )


def choose(model, X, y, ratio):
    p = model.predict_proba(X)[:, 1]
    d = curve(y, p, ratio)
    best = d.loc[d.cost.idxmin(), "threshold"]
    grid = np.unique([d.threshold.min(), best, d.threshold.max()])
    tuner = TunedThresholdClassifierCV(
        model,
        cv="prefit",
        refit=False,
        thresholds=grid,
        scoring=make_scorer(loss, greater_is_better=False, ratio=ratio),
        response_method="predict_proba",
    )
    tuner.fit(X, y)
    return float(tuner.best_threshold_), d
