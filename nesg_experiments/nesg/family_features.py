"""Two ways of choosing the SAE features that carry a Pfam family.

Both return the same thing: a long table with one row per (feature, family)
pair that passed, which `family_map` turns into {family: feature indices}.
They differ in the question they ask.

f1_table        "Is this feature a detector for some family?"
                Follows Adams et al. (InterProt),
                interprot/make_viz_files/compute_family_specificity.py:
                per-feature max activation normalised by the feature's global
                max; candidate families taken from the top-activating
                protein(s); threshold swept over linspace(0.3, 0.9, 7), chosen
                on one random half, F1 reported on the other; keep F1 > 0.7.

                Two adaptations, both forced by annotating on ~2.4k proteins
                instead of Swiss-Prot, and both reported by `f1_table`:
                  anchor_top  families of the top-N activators, not the top 1.
                              N=1 reproduces InterProt exactly.
                  stratify    the 50/50 split is stratified. Unstratified,
                              a 20-member family can land zero positives in
                              the held-out half and F1 is undefined.

contrast_table  "Which features differ between this family and the rest?"
                Standardised mean difference per (feature, family), one-sided
                (only features MORE active inside the family: a feature that
                is already near zero there cannot be ablated), against a
                label-permutation null with Benjamini-Hochberg FDR.

Both take Lmax (n_proteins, n_features) -- the per-protein peak activation
already cached by features.layer_stats -- and `families`, a per-protein
sequence of Pfam name sets aligned with it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

THRESHOLDS = np.linspace(0.3, 0.9, 7)


def _members(families, name: str) -> np.ndarray:
    return np.array([name in f for f in families], bool)


def _prf(y: np.ndarray, pred: np.ndarray):
    tp = float((pred & (y == 1)).sum())
    if tp == 0:
        return 0.0, 0.0, 0.0
    precision = tp / float(pred.sum())
    recall = tp / float((y == 1).sum())
    return precision, recall, 2 * precision * recall / (precision + recall)


def f1_table(Lmax, families, anchor_top: int = 1, min_f1: float = 0.7,
             min_family: int = 3, seed: int = 42, stratify: bool = True,
             thresholds=THRESHOLDS) -> pd.DataFrame:
    """InterProt's family-specificity test, one row per passing (feature, family)."""
    Lmax = np.asarray(Lmax, float)
    n, n_features = Lmax.shape
    rows = []
    for j in range(n_features):
        peak = Lmax[:, j].max()
        if peak <= 0:
            continue
        acts = Lmax[:, j] / peak
        candidates = set()
        for i in np.argsort(-acts)[:anchor_top]:
            candidates |= set(families[i])
        for name in candidates:
            y = _members(families, name).astype(int)
            if y.sum() < min_family or n - y.sum() < min_family:
                continue
            tr, te = train_test_split(np.arange(n), test_size=0.5, random_state=seed,
                                      stratify=y if stratify else None)
            best_f1, best_t = 0.0, thresholds[0]
            for t in thresholds:
                _, _, f1 = _prf(y[tr], acts[tr] >= t)
                if f1 > best_f1:
                    best_f1, best_t = f1, t
            precision, recall, f1 = _prf(y[te], acts[te] >= best_t)
            if f1 > min_f1:
                rows.append({"feature": j, "family": name, "threshold": float(best_t),
                             "precision": precision, "recall": recall, "f1": f1,
                             "n_members": int(y.sum())})
    out = pd.DataFrame(rows, columns=["feature", "family", "threshold", "precision",
                                      "recall", "f1", "n_members"])
    out.attrs.update(method="f1", anchor_top=anchor_top, min_f1=min_f1,
                     min_family=min_family, seed=seed, stratify=stratify)
    return out


def contrast_table(Lmax, families, min_family: int = 5, n_perm: int = 100,
                   fdr: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """One-sided standardised mean difference per (feature, family), FDR-controlled.

    The null is estimated from `n_perm` label permutations per family, then
    summarised as a per-feature mean and SD and converted to a z-score. Raw
    permutation p-values cannot be used here: they bottom out at 1/(n_perm+1),
    which never clears a Benjamini-Hochberg threshold across 4,096 features
    unless n_perm runs to tens of thousands. The z-score null costs a hundred
    permutations and still resolves small p-values. It assumes the null mean
    difference is roughly normal, which is what a difference of two means over
    dozens of proteins is.
    """
    from scipy.stats import norm

    Lmax = np.asarray(Lmax, float)
    n, n_features = Lmax.shape
    rng = np.random.default_rng(seed)
    sd = Lmax.std(0) + 1e-9
    names = sorted({f for protein in families for f in protein})
    rows = []
    for name in names:
        inside = _members(families, name)
        n_in = int(inside.sum())
        if n_in < min_family or n - n_in < min_family:
            continue
        effect = (Lmax[inside].mean(0) - Lmax[~inside].mean(0)) / sd
        null = np.empty((n_perm, n_features))
        for b in range(n_perm):
            shuffled = rng.permutation(inside)
            null[b] = (Lmax[shuffled].mean(0) - Lmax[~shuffled].mean(0)) / sd
        z = (effect - null.mean(0)) / (null.std(0) + 1e-12)
        p = norm.sf(z)                                       # one-sided: higher inside
        order = np.argsort(p)                                # Benjamini-Hochberg
        passing = p[order] <= fdr * (np.arange(1, n_features + 1) / n_features)
        keep = order[: int(np.flatnonzero(passing).max()) + 1] if passing.any() else np.array([], int)
        for j in keep:
            rows.append({"feature": int(j), "family": name, "effect": float(effect[j]),
                         "z": float(z[j]), "p": float(p[j]), "n_members": n_in})
    out = pd.DataFrame(rows, columns=["feature", "family", "effect", "z", "p", "n_members"])
    out.attrs.update(method="contrast", min_family=min_family, n_perm=n_perm, fdr=fdr, seed=seed)
    return out


def family_map(table: pd.DataFrame, live=None, max_per_family: int | None = None,
               rank_by: str | None = None) -> dict:
    """{family: feature indices}. `live` is an optional boolean mask over features."""
    rank_by = rank_by or ("f1" if "f1" in table.columns else "effect")
    out = {}
    for name, group in table.groupby("family"):
        group = group.sort_values(rank_by, ascending=False)
        features = group.feature.to_numpy()
        if live is not None:
            features = features[live[features]]
        if max_per_family is not None:
            features = features[:max_per_family]
        if len(features):
            out[name] = features
    return out


def coverage(fmap: dict, families, cohort_mask=None) -> dict:
    """How much of the cohort this map can actually be applied to."""
    rows = np.arange(len(families)) if cohort_mask is None else np.flatnonzero(cohort_mask)
    counts = np.array([len(set().union(*[set(fmap.get(f, [])) for f in families[i]] or [set()]))
                       for i in rows])
    annotated = np.array([len(families[i]) > 0 for i in rows])
    return {"proteins": len(rows), "with_pfam": int(annotated.sum()),
            "ablatable": int((counts > 0).sum()),
            "ablatable_fraction": float((counts > 0).mean()),
            "families_covered": len(fmap),
            "features_per_protein_median": float(np.median(counts[counts > 0])) if (counts > 0).any() else 0.0,
            "features_per_protein_max": int(counts.max()) if len(counts) else 0}
