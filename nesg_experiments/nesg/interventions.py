"""Ablating and steering SAE features, measured through the solubility probe.

Everything happens on mean-pooled vectors. Feature f contributes
`S[p, f] * w_dec[f]` to protein p's pooled reconstruction (see `features`), so

    ablate(F)        subtract the contributions of the features in F
    steer(F, signs)  add the signed contributions, rescaled so the change has
                     norm  eps * ||base||  for every protein: all feature sets
                     are compared at equal perturbation size, only the
                     direction differs

The probe is fit once on raw pooled embeddings of the training proteins and
then held fixed. Two readouts on validation proteins:

    ablation_drop  AUROC before minus AUROC after ablation (positive = the
                   probe was relying on those features)
    steer_shift    mean change of the probe logit over INSOLUBLE validation
                   proteins (positive = pushed toward "soluble")

Both are compared with a null of random live features, drawn `n_draws` times
at the same set size.

base="reconstruction" intervenes on the SAE reconstruction (as the first
notebook did). base="raw" applies the same change to the raw embedding, which
avoids mixing the effect with the SAE's own reconstruction error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics, probes, selection


@dataclass
class Layer:
    """Everything needed to intervene at one layer."""

    stats: object            # features.FeatureStats
    w_dec: np.ndarray        # (features, 1280)
    base: np.ndarray         # (n, 1280) vectors the intervention is applied to
    probe: object            # fitted sklearn pipeline
    labels: np.ndarray
    validation: np.ndarray   # boolean mask
    raw_auroc: float         # probe on raw pooled embeddings, validation
    base_auroc: float        # probe on `base`, validation
    base_scores: np.ndarray


def prepare(stats, sae, cohort: pd.DataFrame, C: float = 0.003, base: str = "reconstruction",
            max_iter: int = 4000) -> Layer:
    """Fit the probe on training proteins and set up the base vectors."""
    assert list(stats.sha256) == list(cohort.sha256), "stats and cohort are not aligned"
    labels = cohort.label.to_numpy(int)
    train, validation = cohort.split.eq("train").to_numpy(), cohort.split.eq("validation").to_numpy()
    probe = probes.fit_probe(stats.pooled[train], labels[train], C=C, max_iter=max_iter, seed=None)
    raw_auroc = metrics.auroc(labels[validation], probe.decision_function(stats.pooled[validation]))
    if base == "reconstruction":
        vectors = stats.reconstruction(sae)
    elif base == "raw":
        vectors = stats.pooled
    else:
        raise ValueError("base must be 'reconstruction' or 'raw'")
    scores = probe.decision_function(vectors)
    return Layer(stats, sae.w_dec.cpu().numpy(), vectors, probe, labels, validation,
                 raw_auroc, metrics.auroc(labels[validation], scores[validation]), scores)


def ablate(layer: Layer, features) -> float:
    """Validation AUROC lost when `features` are removed (positive = drop)."""
    changed = layer.base - layer.stats.S[:, features] @ layer.w_dec[features]
    scores = layer.probe.decision_function(changed)
    return layer.base_auroc - metrics.auroc(layer.labels[layer.validation], scores[layer.validation])


def steer(layer: Layer, features, signs, eps: float = 0.10) -> float:
    """Mean probe-logit change on insoluble validation proteins."""
    direction = (layer.stats.S[:, features] * np.asarray(signs)[None, :]) @ layer.w_dec[features]
    scale = eps * np.linalg.norm(layer.base, axis=1, keepdims=True) / (np.linalg.norm(direction, axis=1, keepdims=True) + 1e-9)
    scores = layer.probe.decision_function(layer.base + direction * scale)
    insoluble = layer.validation & (layer.labels == 0)
    return float((scores - layer.base_scores)[insoluble].mean())


def random_null(layer: Layer, pool, n_features: int, n_draws: int, rng, eps: float = 0.10, signs=None):
    """Ablation drops and steering shifts for `n_draws` random feature sets.

    pool   indices of live features to draw from (without replacement)
    signs  per-feature steering signs for the whole feature space; None means
           every random feature is amplified (+1).
    Returns two arrays of length n_draws.
    """
    drops, shifts = [], []
    for _ in range(n_draws):
        chosen = rng.choice(pool, n_features, replace=False)
        drops.append(ablate(layer, chosen))
        shifts.append(steer(layer, chosen, np.ones(n_features) if signs is None else signs[chosen], eps))
    return np.array(drops), np.array(shifts)


def _against_null(value: float, null: np.ndarray) -> dict:
    """z-score and the fraction of null draws at or below the observed value."""
    return {"null_mean": float(null.mean()), "null_sd": float(null.std()),
            "z": float((value - null.mean()) / (null.std() + 1e-9)),
            "null_fraction_below": float((null <= value).mean())}


def compare(layer: Layer, table: pd.DataFrame, criteria, n_features: int = 200, n_draws: int = 200,
            rng=None, eps: float = 0.10, family_sign: str = "positive") -> pd.DataFrame:
    """Ablate and steer the top features of each criterion against one shared null.

    table        `selection.score_table` for this layer
    criteria     column names of `table` to test
    family_sign  how to sign the `family` features when steering: "positive"
                 amplifies them; "contrast" pushes each in its own
                 within-family soluble direction.
    One row per criterion. `*_null_fraction_below` is the share of random sets
    with a value at or below the observed one (1.0 = above every draw).
    """
    rng = rng or np.random.default_rng(0)
    pool = np.flatnonzero(table.live.to_numpy())
    null_drops, null_shifts = random_null(layer, pool, n_features, n_draws, rng, eps)
    rows = []
    for criterion in criteria:
        chosen, signs, tied = selection.top_features(table, criterion, n_features)
        if criterion == "family":
            signs = (np.ones(len(chosen)) if family_sign == "positive"
                     else np.sign(table.within_family.to_numpy()[chosen]))
        drop, shift = ablate(layer, chosen), steer(layer, chosen, signs, eps)
        rows.append({
            "layer": layer.stats.layer, "selection": criterion, "n_features": n_features,
            "raw_auroc": layer.raw_auroc, "base_auroc": layer.base_auroc,
            "ablation_drop": drop, **{f"ablation_{k}": v for k, v in _against_null(drop, null_drops).items()},
            "steer_shift": shift, **{f"steer_{k}": v for k, v in _against_null(shift, null_shifts).items()},
            "tied_at_cutoff": tied,
        })
    return pd.DataFrame(rows)
