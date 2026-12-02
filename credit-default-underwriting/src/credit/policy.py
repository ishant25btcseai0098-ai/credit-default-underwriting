from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import train_test_split
from .data import SEED


def roles(v, vy):
    """Split the validation rows into three disjoint parts with different jobs:
    calibration fit (cf), calibration-method selection (sel) and cutoff policy (policy)."""
    cf, rest = train_test_split(v.index, train_size=0.5, stratify=vy, random_state=SEED)
    sel, policy = train_test_split(
        rest, test_size=0.5, stratify=vy.loc[rest], random_state=SEED
    )
    return cf, sel, policy


def calibration_options(base, v, vy, cf):
    """Raw scores plus Platt (sigmoid) and isotonic maps. The base model stays frozen;
    only the monotone map is fitted, and only on the calibration-fit rows."""
    opts = {"raw": base}
    for m in ("sigmoid", "isotonic"):
        opts[m] = CalibratedClassifierCV(FrozenEstimator(base), method=m).fit(
            v.loc[cf], vy.loc[cf]
        )
    return opts
