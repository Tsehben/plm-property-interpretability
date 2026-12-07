"""Scoring SAE features: one table per layer, one column per criterion.

`score_table` is the feature leaderboard. Every "top-N features for X" set
used by an experiment is read off it with `top_features`, so selection is
computed once and is never entangled with the intervention that uses it.

Criteria (all computed on the proteins passed in, normally the training split):

    within_family  soluble minus insoluble activation inside each Pfam family,
                   pooled over families. Family membership cannot explain it.
                   Sign: positive = more active in soluble proteins.
    family         how well the feature separates one family from the rest
                   (best AUROC over families). Uses no solubility labels.
    <property>     Spearman correlation between the feature and a biochemical
                   property. Sign: positive = more active at higher values.

Ties. Many activations are exactly zero. With ties="average" (default) tied
values share a rank, which is the standard definition. ties="ordinal" breaks
ties by row order, as the first ablation notebook did; its result then
depends on protein order and on the sorting routine.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def _ranks(a: np.ndarray, ties: str) -> np.ndarray:
    """Column-wise ranks starting at 1."""
    if ties == "average":
        return rankdata(a, axis=0, method="average")
    if ties == "ordinal":
        return np.argsort(np.argsort(a, axis=0), axis=0).astype(np.float64) + 1
    raise ValueError("ties must be 'average' or 'ordinal'")


def live_features(Lhit: np.ndarray, min_proteins: int = 10) -> np.ndarray:
    """Features that fire in at least `min_proteins` proteins (boolean mask)."""
    return (Lhit > 0).sum(0) >= min_proteins


def family_selectivity(Lhit: np.ndarray, families, min_family: int = 3, ties: str = "average"):
    """Best one-family-versus-rest AUROC of each feature.

    Returns (score, best_family). The AUROC is folded, max(a, 1 - a), so 0.5
    means no selectivity. Families with fewer than `min_family` members (or
    non-members) are skipped.
    """
    names = sorted({f for protein in families for f in protein})
    column = {f: i for i, f in enumerate(names)}
    member = np.zeros((len(families), len(names)), bool)
    for row, protein in enumerate(families):
        for f in protein:
            member[row, column[f]] = True
    n = len(families)
    ranks = _ranks(Lhit, ties)
    best = np.zeros(Lhit.shape[1])
    best_family = np.full(Lhit.shape[1], "", object)
    for g, name in enumerate(names):
        positive = member[:, g]
        n_pos = int(positive.sum())
        n_neg = n - n_pos
        if n_pos < min_family or n_neg < min_family:
            continue
        auc = (ranks[positive].sum(0) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        auc = np.maximum(auc, 1 - auc)
        better = auc > best
        best_family[better] = name
        best = np.maximum(best, auc)
    return best, best_family


def within_family_contrast(Lmax: np.ndarray, labels, families, min_each: int = 2):
    """Standardised soluble-minus-insoluble difference inside families.

    For each family with at least `min_each` proteins of each label:
    (mean soluble - mean insoluble) / family standard deviation, weighted by
    the size of the smaller label group. Returns (contrast, families_used).
    """
    labels = np.asarray(labels)
    by_family = defaultdict(list)
    for row, protein in enumerate(families):
        for f in protein:
            by_family[f].append(row)
    total = np.zeros(Lmax.shape[1])
    weight_sum, used = 0.0, 0
    for rows in by_family.values():
        rows = np.asarray(rows)
        positive, negative = rows[labels[rows] == 1], rows[labels[rows] == 0]
        if len(positive) < min_each or len(negative) < min_each:
            continue
        weight = min(len(positive), len(negative))
        total += weight * (Lmax[positive].mean(0) - Lmax[negative].mean(0)) / (Lmax[rows].std(0) + 1e-6)
        weight_sum += weight
        used += 1
    return total / max(weight_sum, 1e-9), used


def property_correlation(Lmax: np.ndarray, values, ties: str = "average") -> np.ndarray:
    """Spearman correlation of every feature with one property (NaNs dropped)."""
    values = np.asarray(values, float)
    keep = np.isfinite(values)

    def standardise(a):
        r = _ranks(a, ties)
        return (r - r.mean(0)) / (r.std(0) + 1e-9)

    return (standardise(Lmax[keep]) * standardise(values[keep, None])).mean(0)


def score_table(stats, cohort: pd.DataFrame, families, properties, split: str = "train",
                min_proteins: int = 10, ties: str = "average") -> pd.DataFrame:
    """Score every feature of one layer; one row per feature.

    stats       `features.FeatureStats`, rows aligned with `cohort`
    cohort      development table with columns split, label and the properties
    families    per-protein sets of Pfam names, aligned with `cohort`
    properties  property column names to correlate against
    split       the proteins used for selection (keep this "train")

    Columns: feature, live, fires_in, within_family, family, family_best and
    one per property. `live` and the two family criteria use only proteins
    with at least one Pfam family; property correlations use every protein in
    the split. `n_mixed_families` is stored in `table.attrs`.
    """
    assert list(stats.sha256) == list(cohort.sha256), "stats and cohort are not aligned"
    in_split = cohort.split.eq(split).to_numpy()
    annotated = in_split & np.array([len(f) > 0 for f in families])
    rows = np.flatnonzero(annotated)
    split_families = [families[i] for i in rows]

    contrast, used = within_family_contrast(stats.Lmax[rows], cohort.label.to_numpy()[rows], split_families)
    selectivity, best_family = family_selectivity(stats.Lhit[rows], split_families, ties=ties)
    table = pd.DataFrame({
        "feature": np.arange(stats.S.shape[1]),
        "live": live_features(stats.Lhit[rows], min_proteins),
        "fires_in": (stats.Lhit[rows] > 0).mean(0),
        "within_family": contrast,
        "family": selectivity,
        "family_best": best_family,
    })
    for name in properties:
        table[name] = property_correlation(stats.Lmax[in_split], cohort[name].to_numpy()[in_split], ties)
    table.attrs.update(layer=stats.layer, split=split, n_proteins=int(in_split.sum()),
                       n_annotated=int(annotated.sum()), n_mixed_families=used, ties=ties)
    return table


def top_features(table: pd.DataFrame, criterion: str, n: int):
    """The n live features with the largest |score|, and the sign of each score.

    Returns (features, signs, tied_at_cutoff). Ordering is deterministic: ties
    go to the lower feature index. `tied_at_cutoff` counts live features left
    out although they score exactly the same as the last one included; when it
    is large (it is for `family`, where many features reach AUROC 1.0) the
    selected set is partly arbitrary and should be read with that in mind.
    """
    score = table[criterion].to_numpy(float)
    magnitude = np.where(table.live.to_numpy(), np.abs(score), -np.inf)
    order = np.argsort(-magnitude, kind="stable")[:n]
    cutoff = magnitude[order[-1]]
    tied = int((magnitude == cutoff).sum() - (magnitude[order] == cutoff).sum())
    return order, np.sign(score[order]), tied
