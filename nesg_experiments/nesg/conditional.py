"""Per-protein ablation: remove the features of the protein's OWN Pfam family.

`interventions.ablate` removes one global feature set from every protein. The
family question needs a different intervention: for protein p, remove the
features that carry p's own family and nothing else. The number removed then
varies by protein, so the random control must vary with it -- a fixed global
random set is not matched. `matched_null` draws per protein.

Three things come out, and the first decides whether the other two mean
anything:

    manipulation  Pfam decodability after the ablation. If family is still
                  decodable, family was not removed and no conclusion about
                  solubility follows.
                  Measure it with `family_readout` (probes fit on train,
                  scored on validation). `pfam_ap` fits and scores on the
                  same proteins and reads about 1.0 on any vectors.
    effect        solubility AUROC after ablation, against the matched null.
    dose          per family: features removed vs AUROC lost on that family's
                  proteins. Indirect predicts a positive slope, direct a flat
                  line. The slope is harder to explain away than the mean.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from nesg import metrics


def protein_features(fmap: dict, families) -> list:
    """Feature indices to remove for each protein: the union over its families."""
    out = []
    for names in families:
        chosen = set()
        for name in names:
            chosen.update(fmap.get(name, ()))
        out.append(np.fromiter(sorted(chosen), int, len(chosen)))
    return out


def apply(layer, per_protein: list) -> np.ndarray:
    """Base vectors with each protein's own feature set subtracted."""
    changed = layer.base.copy()
    for i, feats in enumerate(per_protein):
        if len(feats):
            changed[i] -= layer.stats.S[i, feats] @ layer.w_dec[feats]
    return changed


def auroc_on(layer, vectors, mask=None) -> float:
    mask = layer.validation if mask is None else mask
    return metrics.auroc(layer.labels[mask], layer.probe.decision_function(vectors)[mask])


def strata(layer, pool: np.ndarray, n_strata: int = 10) -> dict:
    """Group the feature pool into equal-count bins of mean contribution size.

    Needed because a count-matched null is not a fair control. Selection
    favours features that fire hard, so the family set carries much more of
    the pooled vector's magnitude than a uniformly random set of the same
    size; ablating it then costs AUROC for reasons that have nothing to do
    with family. Drawing each replacement from the same magnitude bin removes
    that advantage and leaves only the question you asked.
    """
    size = np.abs(layer.stats.S[:, pool]).mean(0)
    edges = np.quantile(size, np.linspace(0, 1, n_strata + 1)[1:-1])
    which = np.digitize(size, edges)
    return {b: pool[which == b] for b in np.unique(which)}


def draw_matched(per_protein: list, pool: np.ndarray, rng, bins: dict | None = None) -> list:
    """One random replacement set per protein, exactly as large as the protein's own set.

    bins=None   drawn from all of `pool`
    bins=...    each replaced feature is drawn from its own magnitude bin (`strata`)

    Always without replacement. Drawing with replacement and dropping the
    duplicates would leave the random set smaller than the set it stands in
    for, most of all for large sets that sit in one bin.
    """
    where = {} if bins is None else {int(j): b for b, members in bins.items() for j in members}
    empty = np.array([], int)
    drawn = []
    for feats in per_protein:
        if not len(feats):
            drawn.append(empty)
        elif bins is None:
            drawn.append(np.sort(rng.choice(pool, len(feats), replace=False)))
        else:
            wanted = Counter(where.get(int(j)) for j in feats)        # None: a feature outside the pool
            outside = wanted.pop(None, 0)
            picks = [rng.choice(bins[b], k, replace=False) for b, k in wanted.items()]
            picks = np.concatenate(picks) if picks else empty
            if outside:
                picks = np.concatenate([picks, rng.choice(np.setdiff1d(pool, picks), outside, replace=False)])
            drawn.append(np.sort(picks))
    return drawn


def draw_norm_matched(layer, per_protein: list, pool: np.ndarray, rng, tolerance: float = 0.05) -> list:
    """Per protein, random features that remove as much of THAT protein's vector as its own set does.

    Features are taken in random order from those in `pool` that are active in
    the protein (a silent feature removes nothing). A feature is added unless
    it would push the removed vector more than `tolerance` past the target
    (the length of what the protein's own set removes); drawing stops once the
    target is reached. Without the skip, one large always-on feature landing
    last overshoots the target by half on real data. The random set's size
    varies; only the amount removed is matched. If the active features run out
    first, the set falls short and the norm columns show it.
    """
    empty = np.array([], int)
    out = []
    for i, feats in enumerate(per_protein):
        if not len(feats):
            out.append(empty)
            continue
        target = np.linalg.norm(layer.stats.S[i, feats] @ layer.w_dec[feats])
        order = rng.permutation(pool)
        order = order[layer.stats.S[i, order] != 0]
        delta = np.zeros(layer.w_dec.shape[1])
        chosen = []
        for j in order:
            candidate = delta + layer.stats.S[i, j] * layer.w_dec[j]
            if np.linalg.norm(candidate) <= target * (1 + tolerance):
                delta = candidate
                chosen.append(j)
                if np.linalg.norm(delta) >= target:
                    break
        out.append(np.sort(np.asarray(chosen, int)))
    return out


def draw_norm_matched_global(layer, feats, pool: np.ndarray, rng, rows, tolerance: float = 0.05) -> np.ndarray:
    """One random feature set that removes, on average over `rows`, the same share of the vector as `feats`.

    For the global design, where every protein loses the same set. Features are
    taken in random order from `pool`: first the longest prefix that stays below
    the target (found by bisection), then one at a time, skipping any feature
    that would overshoot the target by more than `tolerance`, until the mean
    removed share (|removed| / |vector| over `rows`) reaches that of `feats`.
    """
    rows = np.flatnonzero(rows)
    S, size = layer.stats.S[rows], np.linalg.norm(layer.base[rows], axis=1)

    def share_of(delta):
        return float((np.linalg.norm(delta, axis=1) / size).mean())

    def removed(chosen):
        return S[:, chosen] @ layer.w_dec[chosen]

    target = share_of(removed(np.asarray(feats)))
    order = rng.permutation(pool)
    low, high = 0, len(order)
    while low < high:
        middle = (low + high + 1) // 2
        if share_of(removed(order[:middle])) < target:
            low = middle
        else:
            high = middle - 1
    chosen = list(order[:low])
    delta = removed(order[:low])
    current = share_of(delta)
    for j in order[low:]:
        if current >= target:
            break
        candidate = delta + S[:, j][:, None] * layer.w_dec[j][None, :]
        value = share_of(candidate)
        if value <= target * (1 + tolerance):
            delta, current = candidate, value
            chosen.append(j)
    return np.sort(np.asarray(chosen, int))


def matched_null(layer, per_protein: list, pool: np.ndarray, n_draws: int, rng,
                 bins: dict | None = None) -> np.ndarray:
    """AUROC after ablating matched random features, per protein.

    bins=None   match on COUNT only (each replacement drawn from all of `pool`)
    bins=...    match on count AND magnitude, using `strata(...)`
    """
    return np.asarray([auroc_on(layer, apply(layer, draw_matched(per_protein, pool, rng, bins)))
                       for _ in range(n_draws)])


def pfam_ap(vectors, families, mask, min_family: int = 10, seed: int = 0) -> float:
    """Macro average precision for Pfam, one-vs-rest, fit and scored on `mask`.

    In-sample, so it saturates: on the validation proteins it is 0.997 for the
    real layer-33 embeddings and 1.0 for random noise. Prefer `family_readout`.
    """
    rows = np.flatnonzero(mask)
    names = sorted({f for i in rows for f in families[i]})
    scores = []
    for name in names:
        y = np.array([name in families[i] for i in rows], int)
        if y.sum() < min_family or len(y) - y.sum() < min_family:
            continue
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(C=0.01, max_iter=2000, random_state=seed))
        model.fit(vectors[rows], y)
        scores.append(average_precision_score(y, model.decision_function(vectors[rows])))
    return float(np.mean(scores)) if scores else float("nan")


def family_readout(fit_vectors, score_vectors: dict, families, fit_mask, score_mask, names=None,
                   min_fit: int = 5, min_score: int = 3, C: float = 0.01, seed: int = 0) -> dict:
    """Held-out Pfam decodability: fit on one set of proteins, score on another.

    The manipulation check to use. `pfam_ap` fits and scores on the same
    proteins, and with 1,280 dimensions and a few hundred proteins that is
    close to 1.0 whatever the vectors contain (it is 1.0 on random noise), so
    it cannot fall when family is removed.

    fit_vectors    (n, d) vectors the one-versus-rest probes are fit on, rows `fit_mask`
    score_vectors  {name: (n, d) vectors}; every set is scored on rows `score_mask`
                   with the same probes. Pass the fit vectors themselves for the
                   baseline, ablated vectors for a frozen-probe readout.
    names          families to probe (default: all); a family needs `min_fit`
                   members among the fit rows and `min_score` among the score rows.
    Returns {"families": n, "chance": mean prevalence, name: macro average precision}.
    """
    fit_rows, score_rows = np.flatnonzero(fit_mask), np.flatnonzero(score_mask)
    if names is None:
        names = {f for i in fit_rows for f in families[i]}
    scores = {key: [] for key in score_vectors}
    prevalence = []
    for name in sorted(names):
        y_fit = np.array([name in families[i] for i in fit_rows], int)
        y_score = np.array([name in families[i] for i in score_rows], int)
        if y_fit.sum() < min_fit or y_score.sum() < min_score or y_score.sum() == len(y_score):
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=seed))
        model.fit(fit_vectors[fit_rows], y_fit)
        prevalence.append(y_score.mean())
        for key, vectors in score_vectors.items():
            scores[key].append(average_precision_score(y_score, model.decision_function(vectors[score_rows])))
    out = {"families": len(prevalence), "chance": float(np.mean(prevalence)) if prevalence else float("nan")}
    out.update({key: float(np.mean(values)) if values else float("nan") for key, values in scores.items()})
    return out


def run(layer, fmap: dict, families, pool: np.ndarray, n_draws: int = 100,
        rng=None, check_family: bool = True, label: str = "",
        match: str = "magnitude") -> dict:
    """One ablation: effect, matched null, and the manipulation check."""
    rng = rng or np.random.default_rng(0)
    per_protein = protein_features(fmap, families)
    counts = np.array([len(f) for f in per_protein])
    ablated = apply(layer, per_protein)

    observed = auroc_on(layer, ablated)
    bins = strata(layer, pool) if match == "magnitude" else None
    null = matched_null(layer, per_protein, pool, n_draws, rng, bins)
    row = {
        "selection": label, "match": match, "base_auroc": layer.base_auroc, "ablated_auroc": observed,
        "drop": layer.base_auroc - observed,
        "null_mean_auroc": float(null.mean()), "null_sd": float(null.std()),
        "drop_vs_null": float(null.mean() - observed),
        "z_vs_null": float((null.mean() - observed) / (null.std() + 1e-9)),
        "null_fraction_at_or_below": float((null <= observed).mean()),
        "families_covered": len(fmap), "n_features_total": int(sum(map(len, fmap.values()))),
        "proteins_ablated": int((counts > 0).sum()),
        "features_per_protein_median": float(np.median(counts[counts > 0])) if (counts > 0).any() else 0.0,
    }
    pairs = metrics.within_family_pairs(layer.labels, families)
    if len(pairs):
        keep = layer.validation[pairs[:, 0]] & layer.validation[pairs[:, 1]]
        pairs = pairs[keep]
    if len(pairs):
        # Immune to the magnitude confound: both members of a pair share the
        # family, so both lose exactly the same features. Any change here is
        # about solubility-relevant content, not about how much vector was
        # removed. If the overall number moves and this one does not, the
        # ablation damaged the representation rather than removing family.
        row["n_pairs"] = int(len(pairs))
        row["pair_auroc_base"] = metrics.pair_auroc(layer.probe.decision_function(layer.base), pairs)
        row["pair_auroc_ablated"] = metrics.pair_auroc(layer.probe.decision_function(ablated), pairs)
        row["pair_drop"] = row["pair_auroc_base"] - row["pair_auroc_ablated"]

    if check_family:
        row["pfam_ap_base"] = pfam_ap(layer.base, families, layer.validation)
        row["pfam_ap_ablated"] = pfam_ap(ablated, families, layer.validation)
        row["pfam_ap_drop"] = row["pfam_ap_base"] - row["pfam_ap_ablated"]
    return row


def dose_response(layer, fmap: dict, families, pool: np.ndarray, n_draws: int = 20,
                  rng=None, min_proteins: int = 8) -> pd.DataFrame:
    """Per family: how many features were removed, and what it cost that family."""
    rng = rng or np.random.default_rng(1)
    rows = []
    for name, feats in fmap.items():
        mask = layer.validation & np.array([name in f for f in families])
        y = layer.labels[mask]
        if mask.sum() < min_proteins or y.min() == y.max():
            continue
        per_protein = [feats if name in families[i] else np.array([], int)
                       for i in range(len(families))]
        before = auroc_on(layer, layer.base, mask)
        after = auroc_on(layer, apply(layer, per_protein), mask)
        null = np.array([auroc_on(layer, apply(layer, [
            rng.choice(pool, len(feats), replace=False) if name in families[i] else np.array([], int)
            for i in range(len(families))]), mask) for _ in range(n_draws)])
        rows.append({"family": name, "n_features": len(feats), "n_proteins": int(mask.sum()),
                     "auroc_before": before, "auroc_after": after,
                     "drop": before - after, "null_mean": float(null.mean()),
                     "drop_vs_null": float(null.mean() - after)})
    columns = ["family", "n_features", "n_proteins", "auroc_before", "auroc_after", "drop", "null_mean", "drop_vs_null"]
    return pd.DataFrame(rows, columns=columns).sort_values("n_features", ascending=False)
