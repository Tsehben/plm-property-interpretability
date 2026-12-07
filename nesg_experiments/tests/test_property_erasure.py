"""experiments.property_erasure: the erasers, on synthetic data."""

import numpy as np

from experiments import property_erasure as pe


def test_leace_removes_all_linear_information_about_the_targets():
    rng = np.random.default_rng(0)
    n, d = 3000, 30
    X = rng.normal(size=(n, d)) @ rng.normal(size=(d, d))           # correlated features
    Y = np.stack([X[:, 0] + X[:, 1], X[:, 2] - 0.5 * X[:, 3]], 1) + 0.1 * rng.normal(size=(n, 2))
    erased = pe.leace_fit(X, Y, eps=1e-9)(X)
    cov = (erased - erased.mean(0)).T @ (Y - Y.mean(0)) / n
    assert np.abs(cov).max() < 1e-6 * np.abs(X.T @ (Y - Y.mean(0)) / n).max()
    # a least-squares fit on the erased features can no longer predict the targets
    beta = np.linalg.lstsq(erased - erased.mean(0), Y[:, 0] - Y[:, 0].mean(), rcond=None)[0]
    pred = (erased - erased.mean(0)) @ beta
    assert np.var(pred) < 1e-6 * np.var(Y[:, 0])


def test_projecting_out_removes_exactly_those_directions():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(200, 12))
    V, s = pe.orthonormal_rows(rng.normal(size=(3, 12)))
    E = pe.project_out(Z, V[:2])
    assert np.allclose(E @ V[:2].T, 0) and np.all(np.diff(s) <= 0)
    R = pe.random_orthonormal(12, 4, rng)
    assert np.allclose(R @ R.T, np.eye(4))
