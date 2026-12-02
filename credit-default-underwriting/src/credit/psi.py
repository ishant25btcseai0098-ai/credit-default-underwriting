import numpy as np
import pandas as pd
from .data import table


def psi(a, b):
    a, b = pd.Series(a), pd.Series(b)
    q = np.unique(a.dropna().quantile(np.arange(0.1, 1, 0.1)))
    edges = np.r_[-np.inf, q, np.inf]
    counts = []
    for v in [a, b]:
        n = pd.cut(v, edges).value_counts(sort=False).to_numpy()
        n = np.r_[n, v.isna().sum()] + 0.5
        counts.append(n / n.sum())
    x, y = counts
    return sum((y - x) * np.log(y / x))


def audit(x, z, p, q):
    return table(
        "psi",
        pd.DataFrame(
            [{"feature": k, "PSI": psi(x[k], z[k])} for k in x]
            + [{"feature": "calibrated_PD", "PSI": psi(p, q)}]
        ),
    )
