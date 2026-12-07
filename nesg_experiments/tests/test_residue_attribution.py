"""experiments.residue_attribution: exact decomposition, alignment columns, pair statistics."""

import numpy as np

from experiments import residue_attribution as ra
from nesg import probes


def test_mean_of_residue_contributions_plus_constant_is_the_probe_score():
    rng = np.random.default_rng(0)
    proteins = [rng.normal(size=(rng.integers(20, 60), 16)) * rng.uniform(0.5, 3, 16) + rng.normal(size=16)
                for _ in range(200)]
    X = np.stack([h.mean(0) for h in proteins])
    y = (X[:, 0] + 0.5 * rng.normal(size=200) > X[:, 0].mean()).astype(int)
    probe = probes.fit_probe(X, y, C=0.1)
    w, const = ra.decomposition(probe)
    got = np.array([(h @ w).mean() + const for h in proteins])
    assert np.allclose(got, probe.decision_function(X), atol=1e-10)


def test_alignment_columns_cover_both_sequences_and_classify_matches():
    al = ra.aligner()
    a, b = "MKTAYIAKQR", "MKTWYIAQR"
    cols = ra.columns(al, a, b)
    assert sorted(i for i, _, _ in cols if i >= 0) == list(range(len(a)))
    assert sorted(j for _, j, _ in cols if j >= 0) == list(range(len(b)))
    for i, j, k in cols:
        if k == "match":
            assert a[i] == b[j]
        elif k == "mismatch":
            assert a[i] != b[j]


def test_pair_stats_split_the_score_difference_exactly_and_detect_concentration():
    al = ra.aligner()
    a, b = "ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWW"          # one mismatch at the end
    cols = ra.columns(al, a, b)
    ca, cb = np.zeros(20), np.zeros(20)
    ca[-1] = 5.0                                                     # all difference at the mismatch
    st = ra.pair_stats(ca, cb, cols)
    assert np.isclose(st["score_difference"], ca.mean() - cb.mean())
    assert np.isclose(st["signed_match"] + st["signed_mismatch"] + st["signed_gap"], st["score_difference"])
    assert st["abs_share_mismatch"] == 1.0 and np.isclose(st["mismatch_enrichment"], 20.0)


def test_pairs_by_label_and_patches():
    disc, same = ra.pairs_by_label(np.array([1, 0, 1, 0]), [{"A"}, {"A"}, {"A"}, {"B"}])
    assert disc == [(0, 1), (2, 1)] and same == [(0, 2)]
    flag = ra.patches("DDDDDLLLLLLLLLLDDDDD")
    assert flag[7] and not flag[0]
