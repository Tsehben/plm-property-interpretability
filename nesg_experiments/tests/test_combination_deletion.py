"""experiments.combination_deletion: the fast deletion core and the family shift."""

import numpy as np

from experiments import combination_deletion as cd
from experiments import property_deletion as pdel


def test_fast_core_matches_the_reference_implementation():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(800, 30))
    Y = np.stack([Z[:, :4] @ rng.normal(size=4), Z[:, 4:7] @ rng.normal(size=3)], 1) + 0.3 * rng.normal(size=(800, 2))
    check = np.arange(800) % 5 == 0
    fast = cd.iterative_delete(Z, Y, [1.0, 10.0], check, 0.05, 30)
    slow = pdel.iterative_delete(Z, Y, [1.0, 10.0], check, 0.05, 30)
    assert fast[1] == slow[1] and fast[3] == slow[3]
    assert np.allclose(np.abs(fast[0] @ slow[0].T), np.eye(len(slow[0])), atol=1e-6)
    assert np.allclose(fast[2], slow[2])


def test_family_shift_moves_the_family_centre_onto_non_members_and_keeps_differences():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(600, 10))
    member = np.arange(600) < 100
    Z[member, 0] += 3.0
    U = cd.family_directions(Z, member, None, 1, 1.0)
    shift = {"F": cd.offsets(Z, member, U)}
    E = cd.apply_shift(Z, [["F"] if m else [] for m in member], shift)
    assert abs((E[member] @ U.T).mean() - (E[~member] @ U.T).mean()) < 1e-8      # centres coincide along U
    assert np.allclose(np.diff(E[member], axis=0), np.diff(Z[member], axis=0))     # differences within the family kept
    assert np.allclose(E[~member], Z[~member])


def test_global_family_deletion_stops_when_membership_is_unreadable():
    rng = np.random.default_rng(2)
    n, d, F = 1500, 60, 8
    fam = rng.integers(0, F, n)
    M = np.eye(F, dtype=bool)[fam]
    Z = rng.normal(size=(n, d))
    Z[:, :F] += 3 * M                                  # each family has its own axis
    check = np.arange(n) % 5 == 0
    V, rounds, history, stopped = cd.delete_families(Z, M, 1.0, check, 0.05, 6)
    assert stopped and history[0] > 0.5 and history[-1] < 0.05
    Vs = cd.delete_families(Z, M[rng.permutation(n)], 1.0, check, rounds=rounds)[0]
    assert len(Vs) == len(V)
