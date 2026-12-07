"""experiments.residue_variance: variance shares on constructed data."""

import numpy as np
import pandas as pd

from experiments import residue_variance as rv


def _table(aa_sd, prot_sd, noise_sd, seed=0):
    rng = np.random.default_rng(seed)
    aas = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    aa_eff = dict(zip(aas, rng.normal(0, aa_sd, 20)))
    rows = []
    for p in range(200):
        off = rng.normal(0, prot_sd)
        seq = rng.choice(aas, rng.integers(80, 200))
        rows += [(f"p{p}", a, aa_eff[a] + off + rng.normal(0, noise_sd)) for a in seq]
    return pd.DataFrame(rows, columns=["sha256", "aa", "c"])


def test_lookup_data_gives_a_high_amino_acid_share():
    comp = rv.components(_table(3, 0.1, 0.3)).set_index("component").share_of_variance
    assert comp["amino acid (one-way)"] > 0.9 and comp["residual: context"] < 0.05
    assert rv.verdict(comp.iloc[0], comp.iloc[1]).startswith("aa share > 0.60")


def test_offset_plus_context_data_reconciles():
    comp = rv.components(_table(0.3, 1.0, 1.0)).set_index("component").share_of_variance
    assert comp["amino acid (one-way)"] < 0.1 and 0.3 < comp["protein (one-way)"] < 0.7
    assert np.isclose(comp["aa + protein (additive)"] + comp["residual: context"], 1.0)
    assert rv.verdict(comp.iloc[0], comp.iloc[1]).startswith("aa share < 0.40")


def test_aa_spread_removes_the_protein_offset():
    s = rv.aa_spread(_table(0.0, 2.0, 0.1))
    assert (s.iqr > 1.5).all() and (s.iqr_within_protein < 0.3).all()
