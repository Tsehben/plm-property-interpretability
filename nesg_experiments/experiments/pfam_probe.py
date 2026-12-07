"""Is Pfam family as easy to read out at layer 16 as elsewhere? Family probes by layer.

    python -m experiments.pfam_probe        (from nesg_experiments/; CPU, about a minute)

The solubility probe dips around layer 16. If that were a general weakness of
reading mean-pooled middle-layer embeddings with a linear probe, family
membership should dip there too. This script probes Pfam membership with the
same recipe as the solubility probe and overlays the two.

Recipe (identical to the frozen pipeline's solubility and family probes):
mean-pooled ESM-2 embedding of one layer -> StandardScaler -> L2 logistic
regression, C chosen from the pipeline's grid on the five frozen training-only
homology folds. One one-versus-rest probe per family and layer, fit on train.

Which families. The pipeline's own list: a family is probed if it has at least
five positive and five negative homology groups in train and both classes in
every CV partition (21 families, raw memberships = every GA-passing hit). It is
scored on a split if at least one protein of that split belongs to it. The
reported number is the macro average over scored families, so every family
counts equally.

Two metrics. AUROC is directly comparable with the solubility curve, but
family AUROC sits near its ceiling, so average precision is reported as well:
with a handful of members among hundreds of proteins it only stays high when
the members are ranked at the very top. Chance for average precision is the
family's prevalence (a few percent), not 0.5.

Checks and scope.
  * The validation numbers are asserted against the table the pipeline saved
    for the same families (`pfam_membership_probe_summary.tsv`).
  * Test proteins share no homology group with train, so the test curve
    measures recognising a family from non-homologous members.
  * Test solubility labels are not read (the solubility curve comes from the
    saved table). The use of test family annotations is logged in
    TEST_ACCESS_LOG.jsonl.
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from nesg import data, paths, plotting, probes, runs

LAYERS = paths.LAYERS
MIN_GROUPS = 5   # positive and negative homology groups a family needs in train


def _available_cpus() -> int:
    """CPUs this process may use (a SLURM job sees its allocation, not the whole node)."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()


def eligible_families(dev: pd.DataFrame, memberships: pd.DataFrame) -> list[str]:
    """Families with enough training support to fit and cross-validate a probe."""
    train = dev[dev.split == "train"]
    members = memberships.merge(train[["sha256", "homology_group", "cv_fold"]], on="sha256")
    chosen = []
    for family, rows in members.groupby("pfam"):
        positive_groups = rows.homology_group.nunique()
        negative_groups = train.loc[~train.sha256.isin(rows.sha256), "homology_group"].nunique()
        in_fold = rows.groupby("cv_fold").sha256.nunique().reindex(range(5), fill_value=0)
        both_classes = (in_fold > 0).all() and (in_fold.sum() - in_fold > 0).all()
        if positive_groups >= MIN_GROUPS and negative_groups >= MIN_GROUPS and both_classes:
            chosen.append(family)
    return sorted(chosen)


def _probe_one(family, layer, X_train, y_train, folds, evaluation):
    """Fit one family probe at one layer; score every evaluation split that has a member."""
    with threadpool_limits(1):   # the outer loop is parallel; keep each fit single-threaded
        probe, C, cv_auroc = probes.fit_probe_cv(X_train, y_train, folds)
        row = {"family": family, "layer": layer, "C": C, "cv_auroc": cv_auroc,
               "train_members": int(y_train.sum())}
        for split, (X, y) in evaluation.items():
            row[f"{split}_members"] = int(y.sum())
            if 0 < y.sum() < len(y):
                scores = probe.decision_function(X)
                row[f"{split}_auroc"] = roc_auc_score(y, scores)
                row[f"{split}_average_precision"] = average_precision_score(y, scores)
    return row


def probe_families(dev, dev_members, families, evaluation_sets, jobs) -> pd.DataFrame:
    """One row per (family, layer): chosen C and the scores on each evaluation split.

    evaluation_sets  {split name: (Embeddings, list of sha256, memberships)}
    """
    train = dev[dev.split == "train"]
    development = data.load_embeddings("development")
    tasks = []
    for layer in LAYERS:
        X_train = development.rows(train.sha256, layer)
        X_eval = {split: emb.rows(ids, layer) for split, (emb, ids, _) in evaluation_sets.items()}
        for family in families:
            in_family = set(dev_members.loc[dev_members.pfam == family, "sha256"])
            y_train = train.sha256.isin(in_family).to_numpy(int)
            evaluation = {}
            for split, (_, ids, members) in evaluation_sets.items():
                positives = set(members.loc[members.pfam == family, "sha256"])
                evaluation[split] = (X_eval[split], np.array([s in positives for s in ids], int))
            tasks.append(delayed(_probe_one)(family, layer, X_train, y_train, train.cv_fold.to_numpy(), evaluation))
    return pd.DataFrame(Parallel(n_jobs=jobs)(tasks))


def macro(per_family: pd.DataFrame, split: str, min_members: int = 1) -> pd.DataFrame:
    """Macro average over the families scored on `split`, one row per layer."""
    scored = per_family[per_family[f"{split}_members"] >= min_members].dropna(subset=[f"{split}_auroc"])
    out = scored.groupby("layer").agg(families=("family", "nunique"),
                                      auroc=(f"{split}_auroc", "mean"),
                                      average_precision=(f"{split}_average_precision", "mean"))
    return out.reindex(list(LAYERS))


def assert_matches_pipeline(validation: pd.DataFrame) -> None:
    """The validation macro scores must reproduce the table the frozen pipeline saved."""
    saved = pd.read_csv(paths.DEV_PFAM_PROBE, sep="\t")
    saved = saved.pivot(index="layer", columns="metric", values="validation").loc[list(LAYERS)]
    d_auroc = (validation.auroc - saved.auroc).abs().max()
    d_ap = (validation.average_precision - saved.average_precision).abs().max()
    print(f"check against the pipeline's saved validation table: largest difference "
          f"AUROC {d_auroc:.1e}, average precision {d_ap:.1e}")
    # Average precision moves by about 0.01 when one family's C flips on a near-tie in
    # cross-validated AUROC, which can happen between library versions; AUROC barely moves.
    assert d_auroc < 2e-3 and d_ap < 2e-2, "family probes do not reproduce the pipeline's saved validation table"


def figure(summary: pd.DataFrame, n_test: int, n_validation: int, out) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    x = plotting.layer_axis(ax, LAYERS)
    ax.plot(x, summary.solubility_test_auroc, "o-", color=plotting.BLUE, label="Solubility, all test proteins (n=710)")
    ax.plot(x, summary.pfam_test_auroc, "s-", color=plotting.ORANGE,
            label=f"Pfam family, test (macro over {n_test} families)")
    ax.plot(x, summary.pfam_validation_auroc, "s--", color=plotting.ORANGE, alpha=0.55, lw=1.6,
            label=f"Pfam family, validation ({n_validation} families)")
    plotting.chance_line(ax)
    ax.set(title="Solubility and Pfam-family probe performance by layer", ylabel="AUROC", ylim=(0.45, 1.01))
    ax.legend(loc="center", bbox_to_anchor=(0.5, 0.25), fontsize=8.5)   # the empty band between 0.5 and the curves

    ax = axes[1]
    x = plotting.layer_axis(ax, LAYERS)
    ax.plot(x, summary.pfam_test_average_precision, "s-", color=plotting.ORANGE, label="Pfam family, test")
    ax.plot(x, summary.pfam_validation_average_precision, "s--", color=plotting.ORANGE, alpha=0.55, lw=1.6,
            label="Pfam family, validation")
    ax.set(title="Pfam-family probes on a stricter metric", ylabel="Average precision (macro over families)", ylim=(0, 1.0))
    ax.legend(loc="lower right", fontsize=8.5)
    fig.text(0.01, -0.05, "Same recipe for every probe: mean-pooled ESM-2 embedding, StandardScaler, L2 logistic regression, "
             "C chosen on the frozen training folds; fit on train.\nFamily AUROC is near its ceiling, so the right panel "
             "shows average precision, whose chance level is the family's prevalence (a few percent).",
             fontsize=8, color="#555555")
    fig.tight_layout()
    plotting.save(fig, out, "pfam_vs_solubility_by_layer")
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--jobs", type=int, default=_available_cpus(), help="parallel probe fits")
    args = parser.parse_args(argv)
    plotting.use_style()
    out = runs.results_folder("pfam_probe")

    dev = data.load_development()
    dev_members = data.load_pfam("raw")
    families = eligible_families(dev, dev_members)
    catalog = pd.read_csv(paths.FAMILY_CATALOG, sep="\t")
    assert families == sorted(catalog.loc[catalog.eligible, "pfam"]), "family list differs from the pipeline's catalog"

    test_members = data.load_test_pfam("raw", "pfam_probe: score family probes on test family annotations (no solubility labels)")
    test_embeddings = data.load_embeddings("test")
    validation_ids = list(dev.loc[dev.split == "validation", "sha256"])
    sets = {"validation": (data.load_embeddings("development"), validation_ids, dev_members),
            "test": (test_embeddings, list(test_embeddings.sha256), test_members)}
    print(f"{len(families)} families (the pipeline's list); fitting {len(families) * len(LAYERS)} probes on {args.jobs} workers")
    per_family = probe_families(dev, dev_members, families, sets, args.jobs)
    per_family.to_csv(out / "per_family.tsv", sep="\t", index=False)

    test, validation, test3 = macro(per_family, "test"), macro(per_family, "validation"), macro(per_family, "test", 3)
    assert_matches_pipeline(validation)
    solubility = pd.read_csv(paths.TEST_SOL_AUROC, sep="\t").set_index("layer").test_auroc
    summary = pd.DataFrame({
        "layer": LAYERS,
        "solubility_test_auroc": solubility.loc[list(LAYERS)].to_numpy(),
        "pfam_test_auroc": test.auroc.to_numpy(),
        "pfam_test_average_precision": test.average_precision.to_numpy(),
        "pfam_validation_auroc": validation.auroc.to_numpy(),
        "pfam_validation_average_precision": validation.average_precision.to_numpy(),
        # sensitivity: only families with at least three members in the test set
        "pfam_test_auroc_min3": test3.auroc.to_numpy(),
        "pfam_test_average_precision_min3": test3.average_precision.to_numpy(),
    })
    summary.to_csv(out / "summary.tsv", sep="\t", index=False)
    n_test, n_validation = int(test.families.iloc[0]), int(validation.families.iloc[0])
    figure(summary, n_test, n_validation, out)

    one_layer = per_family[per_family.layer == LAYERS[-1]]
    print(f"scored on test: {n_test} families, {int(one_layer.test_members.sum())} memberships "
          f"({int(test3.families.iloc[0])} families with at least 3 members); "
          f"on validation: {n_validation} families, {int(one_layer.validation_members.sum())} memberships\n")
    print(summary.round(3).to_string(index=False))
    print("\nregularisation chosen (families per C, by layer):")
    print(per_family.pivot_table(index="layer", columns="C", values="family", aggfunc="count", fill_value=0).to_string())

    runs.record(out, {"experiment": "pfam_probe", "pfam": "raw", "min_train_groups": MIN_GROUPS,
                      "C_grid": probes.C_GRID, "families": families})
    print("\nwritten to", paths.rel(out))
    print(*sorted(p.name for p in out.iterdir()), sep="\n")


if __name__ == "__main__":
    main()
