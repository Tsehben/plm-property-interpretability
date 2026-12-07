"""The four held-out-test probing figures, regenerated from frozen artifacts.

    python -m experiments.core_figures        (from nesg_experiments/; CPU, under a minute)

Every recomputed number is asserted against the tables saved by the original
notebook (NESG_Unified_Development_and_Test_Family_Novelty.ipynb), so the
script fails loudly if the library and the saved results ever diverge.

    figure                               produced here                    checked against
    1 solubility AUROC by layer          recomputed from saved scores;    test_solubility_by_family_novelty.tsv,
                                         probes also refit from the       test_solubility_scores.tsv
                                         cached embeddings
    2 property-probe MAE                 replotted from the saved table   (not recomputed)
    3 within-family AUROC                recomputed from saved scores     test_within_pfam_by_family_novelty.tsv
                                         and resolved Pfam families
    4 holding each concept constant      replotted from the saved table   (not recomputed)

Test labels are read only to reproduce existing results; the access is logged
in TEST_ACCESS_LOG.jsonl.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nesg import data, metrics, paths, plotting, probes, runs

LAYERS = paths.LAYERS
CALIPER = 0.2  # training standard deviations; the primary caliper of the saved analysis


def figure1(test, unseen, out):
    """Solubility AUROC by layer, all test proteins vs unseen Pfam families."""
    table = pd.DataFrame({
        "layer": LAYERS,
        "all_test": [metrics.auroc(test.label, test[f"layer_{L}"]) for L in LAYERS],
        "unseen_families": [metrics.auroc(test.label[unseen], test[f"layer_{L}"][unseen]) for L in LAYERS],
    })
    saved = pd.read_csv(paths.TEST_SOL_NOVELTY, sep="\t")
    assert np.allclose(table.all_test, saved.all_test_auroc, atol=1e-9)
    assert np.allclose(table.unseen_families, saved.unseen_family_auroc, atol=1e-9)

    fig, ax = plt.subplots(figsize=(9, 4.7))
    x = plotting.layer_axis(ax, LAYERS)
    ax.plot(x, table.all_test, "o-", color=plotting.BLUE, label=f"All test proteins (n={len(test)})")
    ax.plot(x, table.unseen_families, "s--", color=plotting.ORANGE,
            label=f"Unseen Pfam families only (n={int(unseen.sum())})")
    plotting.chance_line(ax)
    ax.set(title="Solubility probe performance on test", ylabel="Test AUROC", ylim=(0.45, 1.0))
    ax.legend()
    plotting.save(fig, out, "01_test_solubility_auroc")
    plt.close(fig)
    table.to_csv(out / "01_test_solubility_auroc.tsv", sep="\t", index=False)
    return table


def refit_check(test, out):
    """Refit each probe from the cached embeddings and compare with the saved scores."""
    dev = data.load_development()
    train = dev[dev.split == "train"]
    C = pd.read_csv(paths.TEST_SOL_AUROC, sep="\t").set_index("layer").C
    emb_dev, emb_test = data.load_embeddings("development"), data.load_embeddings("test")
    rows = []
    for L in LAYERS:
        probe = probes.fit_probe(emb_dev.rows(train.sha256, L), train.label, C=C[L])
        scores = probe.decision_function(emb_test.rows(test.sha256, L))
        rows.append({"layer": L, "C": C[L],
                     "max_score_difference": np.abs(scores - test[f"layer_{L}"]).max(),
                     "refit_auroc": metrics.auroc(test.label, scores)})
    table = pd.DataFrame(rows)
    assert table.max_score_difference.max() < 1e-3, "refit probes do not reproduce the saved test scores"
    table.to_csv(out / "01_refit_check.tsv", sep="\t", index=False)
    return table


def figure3(test, unseen, out):
    """Within-family AUROC: overall, eligible subset, and within shared-family pairs."""
    pairs = metrics.within_family_pairs(test.label, test.resolved_pfams)
    populations = {"All test proteins": np.ones(len(test), bool), "Unseen-family test subset": unseen}
    table = pd.DataFrame([
        {"population": name, "layer": L,
         **metrics.within_family_summary(test.label, test[f"layer_{L}"], pairs, mask)}
        for name, mask in populations.items() for L in LAYERS
    ])
    saved = pd.read_csv(paths.TEST_WITHIN, sep="\t")
    assert (table.population == saved.population).all() and (table.layer == saved.layer).all()
    assert np.allclose(table.overall, saved.overall_auroc, atol=1e-9)
    assert np.allclose(table.eligible, saved.matched_auroc, atol=1e-9)
    assert np.allclose(table.within, saved.within_auroc, atol=1e-9)

    families = test.resolved_pfams.explode().dropna()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    for ax, (name, mask) in zip(axes, populations.items()):
        part = table[table.population == name]
        x = plotting.layer_axis(ax, LAYERS)
        ax.plot(x, part.overall, "o--", color=plotting.GREY, label="Overall AUROC")
        ax.plot(x, part.eligible, "s:", color=plotting.ORANGE, label="Pfam-eligible subset")
        ax.plot(x, part.within, "o-", color=plotting.BLUE, label="Within-family AUROC")
        plotting.chance_line(ax)
        inside = pd.Series(mask, index=test.index)[families.index].to_numpy()
        n_mixed = int(test.label[families.index][inside].groupby(families[inside].to_numpy()).nunique().eq(2).sum())
        row = part.iloc[0]
        ax.set(title=f"{name} (n={row.n_proteins})", ylim=(0.35, 1.0))
        ax.text(0.5, -0.22, f"{n_mixed} mixed-label families · {row.n_eligible} eligible proteins · "
                f"{row.n_pairs} unique pairs", transform=ax.transAxes, ha="center", fontsize=9.5)
    axes[0].set_ylabel("Test AUROC")
    axes[0].legend(loc="upper left", ncol=3, bbox_to_anchor=(0.45, 1.2))
    fig.suptitle("Within-family solubility discrimination on test", fontsize=14, y=1.08)
    plotting.save(fig, out, "03_test_within_pfam_auroc")
    plt.close(fig)
    table.to_csv(out / "03_test_within_pfam_auroc.tsv", sep="\t", index=False)
    return table


def figure2(out):
    """Property-probe MAE, replotted from the saved table."""
    mae = pd.read_csv(paths.TEST_PROPERTY_MAE, sep="\t")
    titles = {"hydrophobicity": "Kyte-Doolittle hydropathy", "charge_proxy": "Charge proxy",
              "log_length": "Log sequence length", "aggregation_Na4vSS": "AGGRESCAN Na4vSS",
              "apr_fraction": "APR residue fraction"}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.3))
    for ax, (target, title) in zip(axes.flat, titles.items()):
        part = mae[mae.target == target].sort_values("layer")
        x = plotting.layer_axis(ax, LAYERS)
        ax.plot(x, part.test_mae, "o-", color=plotting.BLUE, label=f"All test (n={part.test_n.iloc[0]})")
        ax.plot(x, part.unseen_family_mae, "s--", color=plotting.ORANGE,
                label=f"Unseen families (n={part.n_unseen_family.iloc[0]})")
        ax.set(title=title, ylabel="Test MAE")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle("Biochemical property probes on test (lower MAE is better)", fontsize=14)
    fig.tight_layout()
    plotting.save(fig, out, "02_test_property_mae")
    plt.close(fig)


def figure4(out):
    """Three-curve panels per concept at the primary caliper, replotted from the saved table."""
    conditional = pd.read_csv(paths.TEST_CONDITIONAL, sep="\t")
    support = pd.read_csv(paths.TEST_CONDITIONAL_SUPPORT, sep="\t")
    conditional = conditional[conditional.caliper_sd == CALIPER]
    support = support[support.caliper_sd == CALIPER]
    concepts = ["hydrophobicity", "aggregation_Na4vSS", "charge_proxy", "log_length"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 7.6), sharey=True)
    for r, population in enumerate(["All test proteins", "Unseen families only"]):
        for c, concept in enumerate(concepts):
            ax = axes[r, c]
            part = conditional[(conditional.population == population) & (conditional.concept == concept)].sort_values("layer")
            n = support[(support.population == population) & (support.concept == concept)].iloc[0]
            x = plotting.layer_axis(ax, LAYERS)
            ax.plot(x, part.overall_auroc, "o--", ms=4, color=plotting.GREY, label="All proteins")
            ax.plot(x, part.matched_auroc, "s:", ms=4, color=plotting.ORANGE, label="Eligible subset, all pairs")
            ax.plot(x, part.conditional_auroc, "o-", ms=4, color=plotting.BLUE, label="Within matched pairs")
            plotting.chance_line(ax)
            ax.set(ylim=(0.45, 0.9), xlabel=f"{int(n.n_pairs):,} pairs · {int(n.n_eligible)} proteins")
            if r == 0:
                ax.set_title(paths.PROPERTY_LABELS[concept], fontweight="bold")
        axes[r, 0].set_ylabel(f"{population}\nAUROC")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.96))
    fig.suptitle("Solubility discrimination before and after holding each concept constant "
                 f"(caliper {CALIPER} training SD)", fontsize=13, fontweight="bold", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plotting.save(fig, out, "04_conditional_auroc_by_concept")
    plt.close(fig)


def main() -> None:
    plotting.use_style()
    out = runs.results_folder("core_figures")
    test = data.load_test_cohort("core_figures: recompute and replot the saved test-set figures")
    unseen = test.pfam_status.eq("unseen_only").to_numpy()
    print(f"{len(test)} test proteins, {int(test.label.sum())} soluble; "
          f"{int(unseen.sum())} from Pfam families absent from development\n")

    table1 = figure1(test, unseen, out)
    print("Figure 1: matches the saved table")
    print(table1.round(4).to_string(index=False), "\n")

    refit = refit_check(test, out)
    print(f"Refit check: probes rebuilt from cached embeddings reproduce the saved test scores "
          f"(largest difference {refit.max_score_difference.max():.1e})\n")

    table3 = figure3(test, unseen, out)
    print("Figure 3: matches the saved table")
    print(table3[table3.layer == 33].round(4).to_string(index=False), "\n")

    figure2(out)
    figure4(out)
    print("Figures 2 and 4: replotted from the saved tables")

    runs.record(out, {"experiment": "core_figures", "caliper_sd": CALIPER, "refit_seed": 1031})
    print("\nwritten to", paths.rel(out))
    print(*sorted(p.name for p in out.iterdir()), sep="\n")


if __name__ == "__main__":
    main()
