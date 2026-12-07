"""experiments.direction_deletion: candidate directions and subspace overlap."""

import numpy as np

from experiments import direction_deletion as dd


def test_within_family_candidates_recover_a_planted_solubility_direction():
    rng = np.random.default_rng(0)
    n, d = 900, 20
    fam = rng.integers(0, 30, n)
    y = rng.integers(0, 2, n)
    Z = rng.normal(size=(n, d)) + 5 * np.eye(d)[fam % d]          # family offsets
    Z[:, 0] += 1.5 * y                                             # solubility lives on axis 0
    candidates, used = dd.solubility_candidates(Z, y, [{f"F{f}"} for f in fam])
    assert used == 30 and len(candidates) == 31
    V, _ = dd.orthonormal_rows(candidates)
    assert abs(V[0, 0]) > 0.9                                      # the top SVD direction is axis 0


def test_overlap_is_one_for_shared_directions_and_zero_for_orthogonal():
    I = np.eye(6)
    assert np.allclose(dd.overlap(I[:2], I[1:4]), [1, 0])
