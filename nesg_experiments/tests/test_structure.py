"""experiments.fold_structures features and experiments.residue_structure analysis."""

import numpy as np
import pandas as pd
import pytest

from experiments import fold_structures as fs
from experiments import residue_structure as rs


def _place(a, b, c, bond, angle, torsion):
    """NeRF: position of d given a, b, c, |cd|, angle bcd, dihedral abcd (degrees)."""
    angle, torsion = np.radians(angle), np.radians(torsion)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.stack([bc, np.cross(n, bc), n], axis=1)
    d2 = np.array([-bond * np.cos(angle), bond * np.sin(angle) * np.cos(torsion), bond * np.sin(angle) * np.sin(torsion)])
    return c + m @ d2


def _backbone_pdb(phipsi, resname="ALA"):
    N, CA = np.array([0.0, 1.458, 0.0]), np.zeros(3)
    C = np.array([1.525, 0.0, 0.0]) @ np.array([[np.cos(0.2), np.sin(0.2), 0], [-np.sin(0.2), np.cos(0.2), 0], [0, 0, 1]])
    atoms = []
    for k, (phi, psi) in enumerate(phipsi):
        if k > 0:
            N = _place(prev_N, prev_CA, prev_C, 1.329, 116.2, prev_psi)
            CA = _place(prev_CA, prev_C, N, 1.458, 121.7, 180.0)
            C = _place(prev_C, N, CA, 1.525, 111.2, phi)
        O = _place(N, CA, C, 1.231, 120.5, psi + 180.0)
        atoms += [("N", N), ("CA", CA), ("C", C), ("O", O)]
        prev_N, prev_CA, prev_C, prev_psi = N, CA, C, psi
    lines = []
    for i, (name, xyz) in enumerate(atoms):
        res = i // 4 + 1
        lines.append(f"ATOM  {i + 1:5d}  {name:<3s} {resname} A{res:4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 90.00           {name[0]}")
    return "\n".join(lines + ["END"])


def test_residue_features_on_an_ideal_helix_then_loop():
    pytest.importorskip("pydssp")
    phipsi = [(-57.0, -47.0)] * 20 + [(-75.0, 150.0)] * 8
    f = fs.residue_features(_backbone_pdb(phipsi), np.full(28, 85.0), "A" * 28)
    assert list(f.position) == list(range(1, 29)) and (f.plddt == 85).all()
    assert (f.ss.iloc[3:16] == "H").mean() > 0.9 and (f.ss.iloc[-5:] != "H").all()
    assert (f.rsa > 0).all() and (f.rsa < 2).all()


def test_residue_features_rejects_a_different_sequence():
    pytest.importorskip("pydssp")
    with pytest.raises(ValueError):
        fs.residue_features(_backbone_pdb([(-57.0, -47.0)] * 10), np.zeros(10), "A" * 9 + "K")


def _synthetic(seed=0, effect=-1.0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(150):
        n = rng.integers(60, 120)
        seq = rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), n)
        rsa = np.where(np.isin(seq, list("ILVF")), rng.uniform(0, 0.4, n), rng.uniform(0.1, 0.9, n))
        ss = rng.choice(["H", "E", "L"], n, p=[0.35, 0.2, 0.45])
        off = rng.normal()
        for i in range(n):
            hyd_exposed = seq[i] in rs.HYDROPHOBIC and rsa[i] >= 0.2
            rows.append((f"p{p}", i + 1, seq[i], off + effect * hyd_exposed + rng.normal(0, 0.5), 80.0, ss[i], rsa[i]))
    t = pd.DataFrame(rows, columns=["sha256", "position", "aa", "c", "plddt", "ss", "rsa"])
    return t[["sha256", "position", "aa", "c"]], t[["sha256", "position", "aa", "plddt", "ss", "rsa"]]


def test_sanity_passes_on_sensible_data_and_fails_on_a_mismatch():
    c, s = _synthetic()
    _, checks = rs.sanity(c, s)
    assert checks.ok.all()
    s2 = s.copy()
    s2.loc[0, "aa"] = "W" if s2.loc[0, "aa"] != "W" else "A"
    assert not rs.sanity(c, s2)[1].ok.all()


def test_planted_exposed_hydrophobic_effect_is_found():
    c, s = _synthetic(effect=-1.0)
    t = rs.annotate(rs.sanity(c, s)[0])
    hyd = rs.hydrophobic_table(t).set_index("aa")
    row = hyd.loc["all hydrophobic"]
    assert row.exposed_minus_buried < -0.5 and row.ci_high < 0
    assert rs.counts_ok(row.exposed_minus_buried, row.ci_low, row.ci_high)


def test_variance_gain_is_near_zero_without_structure_effects():
    c, s = _synthetic(effect=0.0)
    t = rs.annotate(rs.sanity(c, s)[0])
    var = rs.variance_table(t)
    assert abs(var.gain_over_aa_protein.iloc[-1]) < 0.01
