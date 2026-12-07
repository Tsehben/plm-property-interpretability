"""experiments.property_deletion: iterative deletion on synthetic data."""

import numpy as np

from experiments import property_deletion as pdel


def test_iterative_deletion_stops_when_the_target_is_unreadable_and_the_control_matches_its_size():
    rng = np.random.default_rng(0)
    n, d = 1500, 40
    Z = rng.normal(size=(n, d))
    y = Z[:, :6] @ rng.normal(size=6) + 0.2 * rng.normal(size=n)     # spread over six directions
    folds = np.arange(n) % 5
    V, rounds, history, stopped = pdel.iterative_delete(Z, y[:, None], [1.0], folds == 0, stop_r2=0.05, max_rounds=30)
    assert stopped and rounds >= 1 and history[-1] < 0.05 and history[0] > 0.9
    assert np.allclose(V @ V.T, np.eye(len(V)), atol=1e-8)
    assert pdel.cv_r2(pdel.project_out(Z, V), y, folds, 1.0) < 0.05
    V_ctrl = pdel.iterative_delete(Z, rng.permutation(y)[:, None], [1.0], folds == 0, rounds=rounds)[0]
    assert len(V_ctrl) == len(V)
    assert pdel.cv_r2(pdel.project_out(Z, V_ctrl), y, folds, 1.0) > 0.8        # the control leaves the target readable
    assert 0 < pdel.variance_removed(Z, V) < 1
