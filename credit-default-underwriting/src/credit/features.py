import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from .data import NAMES, HEADERS

LATE = ["late30", "late60", "late90"]


class CreditFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, engineered=True, age=True, drop=()):
        # drop: engineered columns to omit, e.g. redundant delinquency aggregates in the scorecard.
        self.engineered = engineered
        self.age = age
        self.drop = drop

    def prepare(self, X):
        x = X.rename(columns=dict(zip(HEADERS, NAMES)))[NAMES].astype(float).copy()
        x[LATE] = x[LATE].mask(x[LATE].isin([96, 98]))
        x["age"] = x.age.mask(x.age <= 0)
        if self.engineered:
            x["income_missing"] = x.income.isna().astype(float)
            x["delinq_unknown"] = x[LATE].isna().any(axis=1).astype(float)
            x["total_late"] = x[LATE].sum(axis=1, min_count=3)
            x["severity"] = x.late30 + 2 * x.late60 + 3 * x.late90
            x["any_late"] = (x.total_late > 0).astype(float).where(x.total_late.notna())
            x["debt_proxy"] = np.where(
                x.income.fillna(0) > 0, x.debt_ratio * (x.income + 1), x.debt_ratio
            )
            x["debt_ratio"] = x.debt_ratio.where(x.income > 0)
        x = x if self.age else x.drop(columns="age")
        return x.drop(columns=[c for c in self.drop if c in x])

    def fit(self, X, y=None):
        x = self.prepare(X)
        self.names_ = x.columns.tolist()
        self.n_fit_ = len(X)
        capped = ["util", "income", "debt_ratio"] + (
            ["debt_proxy"] if self.engineered else []
        )
        self.caps_ = x[[c for c in capped if c in x]].quantile(0.995)
        return self

    def transform(self, X):
        x = self.prepare(X)
        cols = list(self.caps_.index)
        x[cols] = x[cols].clip(upper=self.caps_, axis=1)
        if self.engineered:
            # Compress positive tails without equating an unknown count to a clean history.
            cols = cols + [c for c in LATE + ["total_late", "severity"] if c in x]
            x[cols] = np.log1p(x[cols])
        return x

    def get_feature_names_out(self, input_features=None):
        return np.array(self.names_, dtype=object)
