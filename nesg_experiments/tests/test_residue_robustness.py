"""experiments.residue_robustness: the fast summaries agree with residue_attribution's."""

import numpy as np

from experiments import residue_attribution as ra
from experiments import residue_robustness as rr
from nesg import probes


def _proteins(rng, n=30):
    seqs = ["".join(rng.choice(list(ra.AMINO), rng.integers(40, 120))) for _ in range(n)]
    contribs = [rng.normal(size=len(s)) for s in seqs]
    return seqs, contribs


def test_signature_matches_position_table():
    rng = np.random.default_rng(0)
    seqs, contribs = _proteins(rng)
    _, _, enrich = ra.position_table({str(k): c for k, c in enumerate(contribs)}, {str(k): s for k, s in enumerate(seqs)})
    fast = rr.signature(contribs, rr.prepare(seqs))
    assert np.allclose(fast, enrich.loc[["top", "bottom"]].to_numpy().ravel(), atol=1e-9)


def test_property_r_detects_a_charge_reading_direction():
    rng = np.random.default_rng(1)
    seqs, _ = _proteins(rng)
    aa = rr.prepare(seqs)
    contribs = [rr.CHARGED[a] + 0.1 * rng.normal(size=len(a)) for a in aa]
    assert rr.property_r(contribs, aa, rr.CHARGED) > 0.9
    assert abs(rr.property_r([rng.normal(size=len(a)) for a in aa], aa, rr.CHARGED)) < 0.2


def test_directions_have_the_expected_kinds_and_norms():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(120, 8)) * np.arange(1, 9)
    y = (X[:, 0] > 0).astype(int)
    folds = np.repeat(np.arange(4), 30)
    fitted = rr.probe_directions(X, y, folds, 0.1, rng, n_shuffled=3)
    kinds = [k for k, _, _ in fitted]
    assert kinds[0] == "main" and kinds.count("probe_fold") == 4 and kinds.count("shuffled") == 3
    assert kinds.count("probe_C") == len(probes.C_GRID) - 1
    rand = rr.random_directions(fitted[0][2][0].scale_, 2.5, rng, n=5)
    assert len(rand) == 10 and all(np.isclose(np.linalg.norm(v), 2.5) for _, _, v in rand)


def test_mismatch_summary_on_identical_contributions_is_zero_difference():
    al = ra.aligner()
    a, b = "ACDEFGHIKLMNPQRSTVWY", "ACDEFGHIKLMNPQRSTVWW"
    cols = ra.columns(al, a, b)
    rng = np.random.default_rng(3)
    c = [rng.normal(size=20), rng.normal(size=20)]
    md, sh = rr.mismatch_summary(c, [("discordant", 0, 1, cols), ("same-label", 0, 1, cols)])
    assert np.isclose(md, 0.0) and sh in (0.0, 1.0)


def test_aa_profile_is_the_mean_per_amino_acid():
    aa = np.array([0, 0, 1, -1, 19])
    p = np.array([1.0, 3.0, 5.0, 100.0, -2.0])
    prof = rr.aa_profile(p, aa)
    assert prof[0] == 2.0 and prof[1] == 5.0 and prof[19] == -2.0 and prof[5] == 0.0


def test_pc1_finds_the_dominant_axis():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(2000, 6))
    X[:, 2] *= 10
    (kind, setting, v), *_ = rr.pc_directions(X.astype(np.float32), n=2)
    assert kind == "pc" and setting.startswith("PC1") and abs(v[2]) > 0.99


def test_reading_key():
    import pandas as pd
    rows = [("main", "C", 0.7, 1.0)]
    rows += [(k, f"s{i}", 0.1 * (-1) ** i, 0.1) for k in rr.NULL_KINDS for i in range(20)]
    rows += [("property", "log_length", 0.2, 0.1), ("property", "charge_proxy", -0.3, 0.2),
             ("pc", "PC1 (9% var)", 0.4, 0.5), ("ceiling", "hydrophobicity", 0.95, 0.85),
             ("family", "PF1", 0.5, 0.3), ("family", "PF2", -0.6, 0.3)]
    t = pd.DataFrame(rows, columns=["kind", "setting", "aa_kd_r", "aa_sol_r"])
    key = rr.reading_key(t)
    assert key["not_noise"] and key["specific"] and not key["close_to_pc1"] and key["close_to_hydrophobicity"]
    t.loc[t.setting == "PF2", "aa_kd_r"] = -0.8
    assert not rr.reading_key(t)["specific"]
