"""Discrimination metrics.

Two conventions are easy to get wrong and are fixed here:

1. A within-family pair is counted once. A soluble and an insoluble protein can
   share more than one Pfam family; counting the pair once per shared family
   inflates the test pair count from 614 to 724 and shifts the AUROC.
2. Uncertainty resamples homology groups, not proteins, because proteins in
   one group are not independent.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(labels, scores) -> float:
    """AUROC; NaN when only one class is present."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, np.asarray(scores)))


def within_family_pairs(labels, families) -> np.ndarray:
    """Unique (soluble, insoluble) pairs that share at least one family.

    labels    (n,) 0/1
    families  length-n sequence of sets of family names
    Returns an (m, 2) integer array of row positions: column 0 soluble,
    column 1 insoluble. Sorted, so the result is deterministic.
    """
    labels = np.asarray(labels)
    members: dict[str, list[int]] = {}
    for row, protein_families in enumerate(families):
        for family in protein_families:
            members.setdefault(family, []).append(row)
    pairs = set()
    for rows in members.values():
        rows = np.asarray(rows)
        for positive in rows[labels[rows] == 1]:
            for negative in rows[labels[rows] == 0]:
                pairs.add((int(positive), int(negative)))
    return np.array(sorted(pairs), dtype=int).reshape(-1, 2)


def pair_auroc(scores, pairs) -> float:
    """Fraction of pairs in which the soluble protein scores higher (ties 0.5)."""
    if len(pairs) == 0:
        return float("nan")
    scores = np.asarray(scores)
    positive, negative = scores[pairs[:, 0]], scores[pairs[:, 1]]
    return float(((positive > negative) + 0.5 * (positive == negative)).mean())


def within_family_summary(labels, scores, pairs, population=None) -> dict:
    """The three AUROCs that have to be read together.

    overall   every protein in the population, every soluble/insoluble pair
    eligible  only proteins that appear in a within-family pair, every pair
    within    the same proteins, only pairs that share a family

    overall -> eligible is a change of proteins; eligible -> within is the
    effect of holding family constant. `population` is an optional boolean
    mask; pairs with either protein outside it are dropped.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    if population is None:
        population = np.ones(len(labels), bool)
    population = np.asarray(population, bool)
    kept = pairs[population[pairs[:, 0]] & population[pairs[:, 1]]]
    eligible = np.unique(kept)
    return {
        "overall": auroc(labels[population], scores[population]),
        "eligible": auroc(labels[eligible], scores[eligible]),
        "within": pair_auroc(scores, kept),
        "n_proteins": int(population.sum()),
        "n_eligible": int(len(eligible)),
        "n_pairs": int(len(kept)),
    }


def group_bootstrap(labels, scores, groups, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """AUROC with a percentile interval from resampling homology groups.

    Returns (point, low, high). Draws that lose a class are skipped.
    This is a general-purpose interval; it does not replay the random stream
    of the saved legacy tables.
    """
    labels, scores, groups = map(np.asarray, (labels, scores, groups))
    unique, inverse = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        weight = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[inverse]
        if weight[labels == 1].sum() and weight[labels == 0].sum():
            values.append(roc_auc_score(labels, scores, sample_weight=weight))
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return auroc(labels, scores), float(low), float(high)
