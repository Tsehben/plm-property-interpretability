"""How selective are the selected features, really?

Global ablation removes every selected feature from every protein; conditional
removes only the features of a protein's own families. The two coincide exactly
when a feature selected for family X is silent in proteins outside X -- then
subtracting it from them costs nothing. How far that holds is measurable on the
cached per-protein statistics, with no model and no downloads.

leakage()   per (feature, family): how much of the feature's activation, and of
            the vector norm its removal would take, sits outside the family it
            was selected for.
compare()   the exact answer: pooled-vector norm actually removed under each
            design, per protein. No proxy -- just run both and subtract.

A feature that passed a held-out F1 > 0.7 test should leak little. If the F1
selection's leakage is high, the test is not doing what it claims, which is
worth knowing before any ablation result is interpreted.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def _members(families, name) -> np.ndarray:
    return np.array([name in f for f in families], bool)


def leakage(activation, w_dec, families, fmap: dict, rows=None) -> pd.DataFrame:
    """One row per (feature, family) pair in `fmap`.

    activation  (n, n_features); use the same statistic the ablation subtracts
                with -- stats.S -- so norms are the real removed norms.
    rows        optional boolean mask restricting to a split.
    """
    activation = np.asarray(activation, float)
    keep = np.ones(len(families), bool) if rows is None else np.asarray(rows, bool)
    decoder_norm = np.linalg.norm(w_dec, axis=1)
    out = []
    for name, feats in fmap.items():
        inside = _members(families, name) & keep
        outside = (~_members(families, name)) & keep
        if not inside.any() or not outside.any():
            continue
        for j in np.atleast_1d(feats):
            a_in, a_out = np.abs(activation[inside, j]), np.abs(activation[outside, j])
            out.append({
                "feature": int(j), "family": name,
                "n_in": int(inside.sum()),
                "act_in": float(a_in.mean()), "act_out": float(a_out.mean()),
                "leak_ratio": float(a_out.mean() / (a_in.mean() + 1e-12)),
                "fire_frac_in": float((a_in > 0).mean()),
                "fire_frac_out": float((a_out > 0).mean()),
                # norm this feature's removal would take, in and out of its family
                "norm_in": float(a_in.mean() * decoder_norm[j]),
                "norm_out": float(a_out.mean() * decoder_norm[j]),
                # share of the TOTAL norm its global removal takes that is spent
                # on proteins it was not selected for
                "waste": float(a_out.sum() * decoder_norm[j] /
                               (a_out.sum() * decoder_norm[j] + a_in.sum() * decoder_norm[j] + 1e-12)),
            })
    return pd.DataFrame(out)


def compare(base, activation, w_dec, families, fmap: dict, rows=None) -> pd.DataFrame:
    """Pooled-vector norm removed per protein, conditional vs global. Exact."""
    activation = np.asarray(activation, float)
    keep = np.flatnonzero(np.ones(len(families), bool) if rows is None else np.asarray(rows, bool))
    every = np.unique(np.concatenate([np.atleast_1d(f) for f in fmap.values()])) if fmap else np.array([], int)

    def removed(per_protein):
        sizes, norms = [], []
        for i in keep:
            feats = per_protein(i)
            delta = activation[i, feats] @ w_dec[feats] if len(feats) else np.zeros(base.shape[1])
            sizes.append(len(feats))
            norms.append(np.linalg.norm(delta) / (np.linalg.norm(base[i]) + 1e-12))
        return np.array(sizes), np.array(norms)

    own = lambda i: np.fromiter(sorted({int(j) for n in families[i] for j in np.atleast_1d(fmap.get(n, []))}), int)
    n_c, f_c = removed(own)
    n_g, f_g = removed(lambda i: every)
    return pd.DataFrame({"design": ["conditional", "global"],
                         "features_median": [np.median(n_c), np.median(n_g)],
                         "norm_removed_median": [np.median(f_c), np.median(f_g)],
                         "norm_removed_p90": [np.quantile(f_c, .9), np.quantile(f_g, .9)]})
