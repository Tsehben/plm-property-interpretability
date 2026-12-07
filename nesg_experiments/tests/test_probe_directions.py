"""experiments.probe_directions: the pieces, on synthetic data where the answer is known."""

import numpy as np

from experiments import probe_directions as pdir


def test_ridge_recovers_a_planted_direction_and_cv_prefers_a_sensible_alpha():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(600, 40))
    w = np.zeros(40); w[3] = 1.0
    y = Z @ w + 0.1 * rng.normal(size=600)
    alpha, scores = pdir.ridge_cv(Z, y, np.arange(600) % 5)
    assert scores[alpha] > 0.95 and alpha <= 100
    fitted = pdir.ridge_operator(Z, alpha) @ (y - y.mean())
    assert pdir.cosine(fitted, w) > 0.99


def test_cov_ratio_is_one_for_a_calibrated_probability_and_zero_when_ignored():
    rng = np.random.default_rng(1)
    n = 20000
    v = rng.normal(size=n)                       # the property, a function of the "sequence"
    p = 1 / (1 + np.exp(-(0.8 * v)))             # the true P(soluble | x)
    y = (rng.random(n) < p).astype(int)
    groups = np.arange(n)
    exact = pdir.cov_ratio(p, y, v, groups, rng, n_boot=50)
    assert abs(exact["cov_ratio"] - 1) < 0.1
    ignores = pdir.cov_ratio(np.full(n, y.mean()) + 1e-9 * rng.normal(size=n), y, v, groups, rng, n_boot=50)
    assert abs(ignores["cov_ratio"]) < 0.05


def test_unit_and_cosine_are_signed():
    a, b = np.array([1.0, 0, 0]), np.array([-2.0, 0, 0])
    assert np.isclose(pdir.cosine(a, b), -1.0) and np.isclose(np.linalg.norm(pdir.unit(b)), 1)
