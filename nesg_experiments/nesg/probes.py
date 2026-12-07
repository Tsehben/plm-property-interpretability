"""The linear probe used throughout: standardise, then L2 logistic regression.

`fit_probe` fits at a given regularisation strength. `fit_probe_cv` first
chooses the strength exactly as the frozen pipeline did for the solubility and
family probes: the C from `C_GRID` with the highest mean AUROC over the five
frozen training-only homology folds, ties going to the smaller C.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)   # the frozen pipeline's grid

def fit_probe(X, y, C: float, max_iter: int = 5000, seed: int = 1031):
    """Fit the probe and return the sklearn pipeline.

    Score proteins with `probe.decision_function(X)` (a logit; higher = more
    likely the positive class). C is passed in, never tuned here; for solubility
    the saved per-layer values come from the pipeline's cross-validation.
    """
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter, random_state=seed)
    return make_pipeline(StandardScaler(), model).fit(X, y)



def fit_probe_cv(X, y, folds, C_grid=C_GRID, max_iter: int = 3000):
    """Choose C by cross-validation on the given folds, then fit on all rows.

    X, y    training rows only
    folds   (n,) fold number of each row (the cohort's `cv_fold`); every fold
            and its complement must contain both classes
    Returns (probe, chosen C, mean cross-validated AUROC at that C).
    """
    X, y, folds = np.asarray(X), np.asarray(y), np.asarray(folds)
    mean_auroc = {}
    for C in C_grid:
        scores = []
        for fold in np.unique(folds):
            held = folds == fold
            probe = fit_probe(X[~held], y[~held], C=C, max_iter=max_iter)
            scores.append(roc_auc_score(y[held], probe.decision_function(X[held])))
        mean_auroc[C] = float(np.mean(scores))
    chosen = min(C_grid, key=lambda C: (-mean_auroc[C], C))
    return fit_probe(X, y, C=chosen, max_iter=max_iter), chosen, mean_auroc[chosen]
