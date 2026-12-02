import numpy as np
import pandas as pd
from .data import thin, table
from .evaluate import metrics, ece
from .costs import loss


def audit(x, y, p, threshold, ratio):
    d = p >= threshold
    age = pd.cut(
        x.age.where(x.age > 0),
        [0, 30, 45, 60, np.inf],
        right=False,
        labels=["<30", "30–44", "45–59", "60+"],
    )
    m = thin(x)
    groups = {
        "overall": np.ones(len(x), bool),
        "thin-file": m,
        "rest": ~m,
        **{k: age == k for k in age.cat.categories},
        "invalid age": age.isna(),
    }
    rows = []
    for g, mask in groups.items():
        if not mask.sum():
            continue
        s = np.asarray(y[mask])
        v = p[mask]
        z = d[mask]
        row = dict(
            group=g,
            n=len(s),
            defaults=sum(s),
            observed=s.mean(),
            mean_PD=v.mean(),
            approval=1 - z.mean(),
            approved_bad_rate=s[~z].mean() if (~z).any() else np.nan,
            FPR=z[s == 0].mean() if (s == 0).any() else np.nan,
            FNR=1 - z[s == 1].mean() if (s == 1).any() else np.nan,
            ECE=ece(s, v),
            cost=loss(s, z, ratio),
        )
        row.update(metrics(s, v) if len(set(s)) == 2 else {})
        rows.append(row)
    return table("segments", pd.DataFrame(rows))
