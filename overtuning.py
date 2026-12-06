"""Overtuning in hyperparameter optimisation: search spaces, resampling schemes,
optimisers and trajectory metrics.

Definitions follow Schneider, Bischl & Feurer, "Overtuning in Hyperparameter
Optimization", AutoML 2025 (PMLR 293):

* incumbent at step t: the configuration with the lowest *validation* loss
  among the first t evaluations;
* overtuning at step t: test loss of the current incumbent minus the best test
  loss of any earlier incumbent;
* relative overtuning: overtuning divided by the test improvement achieved
  over the first incumbent (here: the library default configuration).
"""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import sklearn
from scipy.stats import norm
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SKLEARN_GE_18 = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8)

# --------------------------------------------------------------------------
# Search spaces: (name, kind, low, high) or (name, "cat", choices)
# --------------------------------------------------------------------------
SPACES = {
    "hgb": [
        ("learning_rate", "logfloat", 0.01, 0.3),
        ("max_iter", "logint", 20, 150),
        ("max_leaf_nodes", "logint", 4, 64),
        ("min_samples_leaf", "logint", 2, 64),
        ("l2_regularization", "logfloat", 1e-6, 10.0),
        ("max_features", "float", 0.3, 1.0),
    ],
    "knn": [
        ("n_neighbors", "logint", 1, 64),
        ("weights", "cat", ["uniform", "distance"]),
        ("p", "cat", [1, 2]),
    ],
    "enet": [
        ("C", "logfloat", 1e-4, 1e3),
        ("l1_ratio", "float", 0.0, 1.0),
    ],
}

# Library defaults, evaluated first in every run (the reference point for
# relative overtuning and for "did tuning beat the default?").
DEFAULTS = {
    "hgb": {"learning_rate": 0.1, "max_iter": 100, "max_leaf_nodes": 31,
            "min_samples_leaf": 20, "l2_regularization": 1e-6, "max_features": 1.0},
    "knn": {"n_neighbors": 5, "weights": "uniform", "p": 2},
    "enet": {"C": 1.0, "l1_ratio": 0.0},
}

LEARNERS = list(SPACES)
SCHEMES = ["holdout", "reshuffled_holdout", "cv5"]
METRICS = ["logloss", "error", "auc_loss"]


def decode(learner: str, u: np.ndarray) -> dict:
    """Map a point of the unit hypercube to a configuration."""
    cfg = {}
    for ui, spec in zip(u, SPACES[learner]):
        name, kind = spec[0], spec[1]
        ui = float(np.clip(ui, 0.0, 1.0))
        if kind == "float":
            cfg[name] = spec[2] + ui * (spec[3] - spec[2])
        elif kind == "logfloat":
            lo, hi = math.log(spec[2]), math.log(spec[3])
            cfg[name] = math.exp(lo + ui * (hi - lo))
        elif kind == "logint":
            lo, hi = math.log(spec[2]), math.log(spec[3])
            cfg[name] = int(np.clip(round(math.exp(lo + ui * (hi - lo))), spec[2], spec[3]))
        elif kind == "cat":
            choices = spec[2]
            cfg[name] = choices[min(int(ui * len(choices)), len(choices) - 1)]
    return cfg


def encode(learner: str, cfg: dict) -> np.ndarray:
    """Inverse of :func:`decode` (used to feed the default into the BO model)."""
    u = []
    for spec in SPACES[learner]:
        name, kind = spec[0], spec[1]
        v = cfg[name]
        if kind == "float":
            u.append((v - spec[2]) / (spec[3] - spec[2]))
        elif kind in ("logfloat", "logint"):
            v = min(max(v, spec[2]), spec[3])
            u.append((math.log(v) - math.log(spec[2])) / (math.log(spec[3]) - math.log(spec[2])))
        elif kind == "cat":
            u.append((spec[2].index(v) + 0.5) / len(spec[2]))
    return np.clip(np.array(u, dtype=float), 0.0, 1.0)


def make_model(learner: str, cfg: dict, n_fit: int, seed: int):
    if learner == "hgb":
        return HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **cfg)
    if learner == "knn":
        k = min(int(cfg["n_neighbors"]), n_fit)
        return make_pipeline(StandardScaler(), KNeighborsClassifier(
            n_neighbors=k, weights=cfg["weights"], p=cfg["p"]))
    if learner == "enet":
        kw = dict(C=cfg["C"], l1_ratio=cfg["l1_ratio"], solver="saga", max_iter=1000, tol=1e-3,
                  random_state=seed)  # saga shuffles the data; fix it for reproducibility
        if not SKLEARN_GE_18:
            kw["penalty"] = "elasticnet"
        return make_pipeline(StandardScaler(), LogisticRegression(**kw))
    raise ValueError(learner)


# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------
TASKS = ["breast_cancer", "digits_lt5", "synth_n500", "synth_n1000", "synth_n2000"]


def load_task(name: str, seed: int):
    """Return X_train, y_train, X_test, y_test for one replication.

    Real data: a fresh stratified 70/30 outer split per seed.
    Synthetic data: a fresh task instance per seed with n training points and
    a large independent test set (20,000 points), so the test loss is close
    to the true generalisation error.
    """
    if name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
    elif name == "digits_lt5":
        X, y = load_digits(return_X_y=True)
        y = (y < 5).astype(int)
    elif name.startswith("synth_n"):
        n = int(name.split("_n")[1])
        X, y = make_classification(n_samples=n + 20_000, n_features=20, n_informative=5,
                                   n_redundant=5, flip_y=0.1, class_sep=1.0,
                                   random_state=1000 + seed)
        return X[:n], y[:n], X[n:], y[n:]
    else:
        raise ValueError(name)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    return Xtr, ytr, Xte, yte


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def _scores(y, proba) -> dict:
    p1 = proba[:, 1]
    return {
        "logloss": float(log_loss(y, proba, labels=[0, 1])),
        "error": float(np.mean((p1 >= 0.5).astype(int) != y)),
        "auc_loss": float(1.0 - roc_auc_score(y, p1)),
    }


def fit_score(learner, cfg, Xa, ya, Xb, yb, seed) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = make_model(learner, cfg, len(ya), seed).fit(Xa, ya)
    return _scores(yb, model.predict_proba(Xb))


class Resampler:
    """Validation-loss estimators for one outer training set."""

    def __init__(self, X, y, seed: int):
        self.X, self.y, self.seed = X, y, seed
        idx = np.arange(len(y))
        self.holdout = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        self.folds = list(skf.split(X, y))

    def validate(self, scheme: str, learner: str, cfg: dict, step: int) -> dict:
        X, y = self.X, self.y
        if scheme == "holdout":
            tr, va = self.holdout
            return fit_score(learner, cfg, X[tr], y[tr], X[va], y[va], self.seed)
        if scheme == "reshuffled_holdout":
            # a new random split for every configuration (Nagler et al., NeurIPS 2024)
            idx = np.arange(len(y))
            tr, va = train_test_split(idx, test_size=0.2, stratify=y,
                                      random_state=10_000 * (self.seed + 1) + step)
            return fit_score(learner, cfg, X[tr], y[tr], X[va], y[va], self.seed)
        if scheme == "cv5":
            fold_scores = [fit_score(learner, cfg, X[tr], y[tr], X[va], y[va], self.seed)
                           for tr, va in self.folds]
            return {m: float(np.mean([s[m] for s in fold_scores])) for m in METRICS}
        raise ValueError(scheme)


# --------------------------------------------------------------------------
# Optimisers
# --------------------------------------------------------------------------
def random_search_configs(learner: str, n_evals: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    d = len(SPACES[learner])
    return [dict(DEFAULTS[learner])] + [decode(learner, rng.random(d)) for _ in range(n_evals - 1)]


def expected_improvement(mu, sd, best, xi=0.0):
    sd = np.maximum(sd, 1e-12)
    imp = best - mu - xi
    z = imp / sd
    return imp * norm.cdf(z) + sd * norm.pdf(z)


def bo_propose(U, y, rng, n_random=2000, n_local=500):
    """One step of GP-based Bayesian optimisation with expected improvement.

    U: (n, d) evaluated points in the unit cube; y: (n,) objective (minimised).
    """
    d = U.shape[1]
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.full(d, 0.3), length_scale_bounds=(1e-2, 1e1), nu=2.5)
              + WhiteKernel(1e-3, (1e-6, 1e-1)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2,
                                  random_state=int(rng.integers(1 << 31)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(U, y)
    best = U[np.argmin(y)]
    cand = np.vstack([rng.random((n_random, d)),
                      np.clip(best + rng.normal(0, 0.05, (n_local, d)), 0, 1)])
    mu, sd = gp.predict(cand, return_std=True)
    return cand[np.argmax(expected_improvement(mu, sd, y.min()))]


# --------------------------------------------------------------------------
# Trajectory metrics
# --------------------------------------------------------------------------
def incumbent_trajectory(val, test):
    """Return (incumbent index, test loss of incumbent, overtuning) for every step."""
    val = np.asarray(val, dtype=float)
    test = np.asarray(test, dtype=float)
    inc = np.empty(len(val), dtype=int)
    best, cur = np.inf, 0
    for t, v in enumerate(val):
        if v < best:  # strict: ties keep the earlier incumbent
            best, cur = v, t
        inc[t] = cur
    test_inc = test[inc]
    overtuning = test_inc - np.minimum.accumulate(test_inc)
    return inc, test_inc, overtuning


def relative_overtuning(test_inc, eps=1e-3):
    """Overtuning at the final step divided by the test gain over the first incumbent.

    NaN when the gain is below eps (the ratio is unstable there, as in the paper).
    """
    test_inc = np.asarray(test_inc, dtype=float)
    best = test_inc.min()
    gain = test_inc[0] - best
    if gain <= eps:
        return float("nan")
    return float((test_inc[-1] - best) / gain)


def cfg_json(cfg: dict) -> str:
    return json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in cfg.items()},
                      sort_keys=True)
