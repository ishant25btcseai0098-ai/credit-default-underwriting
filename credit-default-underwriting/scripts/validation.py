import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import (
    RandomizedSearchCV,
    train_test_split,
    learning_curve,
    StratifiedKFold,
)
from sklearn.base import clone
from scipy.stats import loguniform
from credit.data import *
from credit.evaluate import CV, metrics, ece, reliability
from credit.pipelines import pipeline
from credit.costs import choose, curve, loss
from credit.policy import roles, calibration_options
from credit import fairness, psi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Random-search spaces. Lists are sampled uniformly; C is sampled log-uniformly.
SPACES = {
    "LR": {"model__C": loguniform(1e-4, 1e2)},
    "LR-scorecard": {"model__C": loguniform(1e-4, 1e2)},
    "RF": {
        "model__n_estimators": [40, 80],
        "model__max_depth": [8, 10, 12, 16],
        "model__min_samples_leaf": [20, 35, 50, 90],
    },
    "LightGBM": {
        "model__num_leaves": [7, 15, 31, 63],
        "model__learning_rate": [0.03, 0.05, 0.07, 0.1],
        "model__n_estimators": [80, 120, 200, 300],
        "model__min_child_samples": [40, 80, 160, 320],
        "model__reg_lambda": [0, 1, 5, 20],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
    },
}
# Selection metric per model. The logistic regressions are probability models whose coefficients
# are documented as odds ratios, so they are tuned on log loss (a proper scoring rule). AP is almost
# flat in C (differences far below the fold SD) and its optimum over-shrinks the coefficients.
# Tree models are tuned on average precision. ROC and log loss are always recorded as well.
SELECT = {"LR": "LogLoss", "LR-scorecard": "LogLoss"}
# JSON-friendly description of the same spaces (distributions are not serialisable).
SPACE_TEXT = {
    k: {p: (v if isinstance(v, list) else "log-uniform 1e-4 to 1e2") for p, v in s.items()}
    for k, s in SPACES.items()
}


def plot(name, xlabel, ylabel):
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(F / (name + ".png"), dpi=140)
    plt.close()


def bootstrap(y, rank, prob, dec, ratio, pairs):
    """Paired row bootstrap (multinomial case weights, sorted once, ties preserved).

    rank: model -> pre-calibration scores, used for ROC / Gini / KS / AP. Calibration maps
          (especially isotonic) create ties that lower AP and ROC, so ranking is never
          measured on calibrated scores.
    prob: model -> deployed (calibrated) probabilities, used for log loss and Brier.
    dec:  model -> boolean decline decisions at the locked cutoff, used for policy cost.
    pairs: name -> (a, b); the reported difference is a minus b, row by row.
    """
    y = np.asarray(y)
    n = len(y)
    rng = np.random.default_rng(SEED)
    cache = {}
    for k in rank:
        _, inv = np.unique(-rank[k], return_inverse=True)
        p = np.clip(prob[k], 1e-15, 1 - 1e-15)
        d = np.asarray(dec[k], bool)
        cost = ratio * ((y == 1) & ~d) + 1.0 * ((y == 0) & d)
        cache[k] = (
            inv,
            -y * np.log(p) - (1 - y) * np.log1p(-p),
            (y - p) ** 2,
            cost.astype(float),
        )
    rows = []
    for i in range(C["bootstrap"]):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        pos = w * y
        neg = w - pos
        for k, (inv, ll, bs, cv) in cache.items():
            t = np.bincount(inv, weights=pos).cumsum()
            f = np.bincount(inv, weights=neg).cumsum()
            rec = t / t[-1]
            fpr = f / f[-1]
            roc = np.trapezoid(np.r_[0, rec], np.r_[0, fpr])
            ap = np.sum(
                np.diff(np.r_[0, rec])
                * np.divide(t, t + f, out=np.zeros_like(t), where=(t + f) > 0)
            )
            rows.append(
                dict(
                    rep=i,
                    model=k,
                    ROC=roc,
                    Gini=2 * roc - 1,
                    KS=max(rec - fpr),
                    AP=ap,
                    LogLoss=w @ ll / n,
                    Brier=w @ bs / n,
                    Cost=w @ cv / n,
                )
            )
    b = pd.DataFrame(rows)
    point = {}
    for k in rank:
        r, q = metrics(y, rank[k]), metrics(y, prob[k])
        point[k] = dict(
            ROC=r["ROC"],
            Gini=r["Gini"],
            KS=r["KS"],
            AP=r["AP"],
            LogLoss=q["LogLoss"],
            Brier=q["Brier"],
            Cost=loss(y, dec[k], ratio),
        )
    per = {k: b[b.model == k].set_index("rep").drop(columns="model") for k in rank}
    groups = [(k, per[k], point[k]) for k in rank]
    for name, (a, c) in pairs.items():
        groups.append(
            (name, per[a] - per[c], {m: point[a][m] - point[c][m] for m in point[a]})
        )
    out = [
        dict(
            model=name,
            metric=m,
            estimate=v,
            low=g[m].quantile(0.025),
            high=g[m].quantile(0.975),
        )
        for name, g, est in groups
        for m, v in est.items()
    ]
    return table("test_intervals", pd.DataFrame(out))


def run():
    (x, y), (v, vy), (z, zy) = load()
    models, scores, searchrows, configs, lc = {}, {}, [], {}, []
    for name, space in SPACES.items():
        n_iter = C["search"][name]
        s = RandomizedSearchCV(
            pipeline(name),
            space,
            n_iter=n_iter,
            scoring={
                "AP": "average_precision",
                "ROC": "roc_auc",
                "LogLoss": "neg_log_loss",
            },
            refit=SELECT.get(name, "AP"),
            cv=CV,
            random_state=SEED,
            error_score="raise",
        )
        start = time.monotonic()
        s.fit(x, y)
        models[name] = s.best_estimator_
        i = s.best_index_
        scores[name] = float(s.cv_results_["mean_test_AP"][i])
        configs[name] = dict(
            space=SPACE_TEXT[name],
            budget=n_iter,
            folds=5,
            seconds=time.monotonic() - start,
            best=s.best_params_,
            selected_by=SELECT.get(name, "AP"),
            best_cv_AP=scores[name],
            best_cv_LogLoss=float(-s.cv_results_["mean_test_LogLoss"][i]),
        )
        t = pd.DataFrame(s.cv_results_)
        t["model"] = name
        searchrows.append(t)
        print(
            "Search",
            name,
            s.best_params_,
            "CV AP",
            round(scores[name], 4),
            "CV log loss",
            round(configs[name]["best_cv_LogLoss"], 4),
            flush=True,
        )
    table("search", pd.concat(searchrows, ignore_index=True))
    dump(A / "search.json", configs)
    # The interpretable champion is fixed a priori (config.yaml). LDA-shrink stays as a
    # second comparator because the syllabus asks for LR and LDA against boosted trees.
    interp = C["interpretable"]
    models["LDA-shrink"] = pipeline("LDA-shrink").fit(x, y)
    for n in ["LR", "LR-scorecard"]:
        print(f"CV AP of tuned {n}: {scores[n]:.4f}")
    for n in [interp, "LightGBM"]:
        xx, _, yy, _ = train_test_split(
            x, y, train_size=18000, stratify=y, random_state=SEED
        )
        sizes, tr, va = learning_curve(
            clone(models[n]),
            xx,
            yy,
            cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
            train_sizes=[0.2, 0.5, 1.0],
            scoring="average_precision",
            shuffle=True,
            random_state=SEED,
        )
        lc.extend(
            dict(model=n, n=int(i), train=a, validation=b)
            for i, a, b in zip(sizes, tr.mean(axis=1), va.mean(axis=1))
        )
        plt.plot(sizes, tr.mean(axis=1), "--o", label=n + " train")
        plt.plot(sizes, va.mean(axis=1), "-o", label=n + " CV")
    plot("learning_curves", "Training rows per fold", "Average precision")
    table("learning_curves", pd.DataFrame(lc))
    cf, sel, policy = roles(v, vy)
    calrows, chosen, bases, thresholds, policies = [], {}, {}, {}, []
    ratio = C["cost"]["approve_default"] / C["cost"]["decline_good"]
    noage = clone(models["LightGBM"]).set_params(features__age=False).fit(x, y)
    for label, base in [
        ("boost", models["LightGBM"]),
        ("scorecard", models[interp]),
        ("lda", models["LDA-shrink"]),
        ("no_age", noage),
    ]:
        bases[label] = base
        losses = {}
        for method, model in calibration_options(base, v, vy, cf).items():
            p = model.predict_proba(v.loc[sel])[:, 1]
            d = reliability(vy.loc[sel], p)
            met = metrics(vy.loc[sel], p)
            losses[method] = (met["LogLoss"], model)
            calrows.append(
                dict(
                    model=label,
                    method=method,
                    ECE=ece(vy.loc[sel], p),
                    distinct_scores=int(len(np.unique(p))),
                    **met,
                )
            )
            if label == "boost":
                plt.plot(d.predicted, d.observed, "o-", label=method)
        method = min(losses, key=lambda m: losses[m][0])
        chosen[label] = losses[method][1]
        thr, d = choose(chosen[label], v.loc[policy], vy.loc[policy], ratio)
        thresholds[label] = thr
        policies.append(dict(model=label, calibration=method, threshold=thr))
        if label == "boost":
            table("validation_cost_curve", d)
            vp = chosen[label].predict_proba(v.loc[policy])[:, 1]
            sweep = []
            for r in C["cost_sweep"]:
                h = curve(vy.loc[policy], vp, r)
                sweep.append({"ratio": r, **h.loc[h.cost.idxmin()].to_dict()})
            table("cost_sweep", pd.DataFrame(sweep))
    plt.plot([0, 1], [0, 1], ":", label="perfect")
    plot(
        "reliability",
        "Mean predicted PD (validation selection)",
        "Observed default rate",
    )
    table("calibration", pd.DataFrame(calrows))
    table("locked_policies", pd.DataFrame(policies))
    d = pd.read_csv(T / "validation_cost_curve.csv")
    plt.plot(d.threshold, d.cost, label="5:1 cost")
    plt.axvline(thresholds["boost"], ls="--", label="locked cutoff")
    plot("threshold", "Decline at or above cutoff", "Loss units per applicant")
    plt.plot(d.approval, d.approved_bad_rate, label="Validation policy set")
    plot("frontier", "Approval rate", "Default rate among approved")
    # All variants, mappings, cutoffs and comparisons are frozen before opening test labels.
    raw = {k: m.predict_proba(z)[:, 1] for k, m in bases.items()}  # pre-calibration
    dep = {k: m.predict_proba(z)[:, 1] for k, m in chosen.items()}  # deployed PD
    dec = {k: dep[k] >= thresholds[k] for k in dep}
    p = dep["boost"]
    thr = thresholds["boost"]
    summary = []
    for k in dep:
        rank, prob = metrics(zy, raw[k]), metrics(zy, dep[k])
        summary.append(
            dict(
                model=k,
                calibration=next(r["calibration"] for r in policies if r["model"] == k),
                threshold=thresholds[k],
                approval=1 - dec[k].mean(),
                cost=loss(zy, dec[k], ratio),
                decision_accuracy=np.mean(dec[k] == zy),
                ECE=ece(zy, dep[k]),
                # Ranking is measured on pre-calibration scores; calibration maps only
                # change probability quality and the cutoff, not who ranks above whom.
                ROC=rank["ROC"],
                Gini=rank["Gini"],
                KS=rank["KS"],
                AP=rank["AP"],
                LogLoss=prob["LogLoss"],
                Brier=prob["Brier"],
                AP_deployed=prob["AP"],
                ROC_deployed=prob["ROC"],
                raw_distinct_scores=int(len(np.unique(raw[k]))),
                deployed_distinct_scores=int(len(np.unique(dep[k]))),
            )
        )
    table("test", pd.DataFrame(summary))
    keep = ["boost", "scorecard", "lda"]
    ci = bootstrap(
        zy,
        {k: raw[k] for k in keep},
        {k: dep[k] for k in keep},
        {k: dec[k] for k in keep},
        ratio,
        {"boost minus scorecard": ("boost", "scorecard"), "boost minus lda": ("boost", "lda")},
    )
    print(ci[ci.metric.isin(["AP", "Cost"])].to_string(index=False))
    # Exact duplicates of training rows inside the test fold (the Kaggle file has repeats).
    dup = (
        z.merge(x.drop_duplicates(), how="left", on=list(z.columns), indicator=True)[
            "_merge"
        ]
        .eq("both")
        .to_numpy()
    )
    yz = np.asarray(zy)
    rows = []
    for k in keep:
        for label, mask in [
            ("all test rows", np.ones(len(z), bool)),
            ("excluding rows duplicated in train", ~dup),
        ]:
            m = metrics(yz[mask], raw[k][mask])
            rows.append(
                dict(model=k, subset=label, n=int(mask.sum()), ROC=m["ROC"], AP=m["AP"])
            )
    table("duplicate_check", pd.DataFrame(rows))
    fairness.audit(z, zy, p, thr, ratio)
    psi.audit(x, z, chosen["boost"].predict_proba(x)[:, 1], p)
    g = pd.DataFrame({"p": p, "y": zy}).sort_values("p", ascending=False, kind="stable")
    g["decile"] = np.arange(len(g)) * 10 // len(g) + 1
    gains = g.groupby("decile").agg(
        n=("y", "size"),
        defaults=("y", "sum"),
        rate=("y", "mean"),
        min_PD=("p", "min"),
        max_PD=("p", "max"),
    )
    gains["lift"] = gains.rate / zy.mean()
    gains["cumulative_capture"] = gains.defaults.cumsum() / zy.sum()
    table("gains", gains.reset_index())
    base = dict(approve_all=ratio * zy.mean(), reject_all=1 - zy.mean())
    bundle = dict(
        base=models["LightGBM"],
        calibrated=chosen["boost"],
        threshold=thr,
        headers=HEADERS,
    )
    joblib.dump(bundle, A / "model.joblib", compress=3)
    joblib.dump(
        dict(scorecard=models[interp], full=models["LR"], lda=models["LDA-shrink"]),
        A / "linear.joblib",
        compress=3,
    )
    dump(
        A / "results.json",
        dict(interpretable=interp, test=summary, baseline=base, policy=policies),
    )
    print(pd.DataFrame(summary).to_string(index=False), base, flush=True)


if __name__ == "__main__":
    run()
