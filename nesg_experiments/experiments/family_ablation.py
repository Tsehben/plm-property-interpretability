"""Does the solubility probe rely on the SAE features that carry a protein's own Pfam family?

    python -m experiments.family_ablation --layers 33          (from nesg_experiments/)
    python -m experiments.family_ablation --layers all

For every protein, the SAE features selected for that protein's own Pfam
families are removed from its pooled vector, and the frozen solubility probe is
read again. Features are chosen on the TRAINING split in two ways
(`nesg/family_features.py`), and the effect is read on VALIDATION proteins
(`nesg/conditional.py`). Maps exist for train and validation only, so there is
no test number.

    f1        InterProt's family-specificity test: is the feature a detector
              for the family?
    contrast  is the feature more active inside the family than outside?

Needs the per-protein SAE statistics of each layer. They are cached by
`experiments.sae_ablation`; if a layer is not cached yet this script builds it
(Hugging Face token, 10 to 15 minutes per layer). With the cache it needs no
network and a few minutes per layer on CPU.

Rule for the f1 selection, fixed before any result (do not change it after
seeing one): select with anchor_top=1. If fewer than half of the validation
proteins can then be ablated, widen to anchor_top=10. Both coverages are saved;
the ablation outcome plays no part. `coverage_ceiling` is the share of
validation proteins that have a family with enough training members to be
selected at all: no selection made on train can cover more than that.

What this is not. Nothing is re-run through ESM-2: the intervention is
arithmetic on mean-pooled vectors (`conditional.apply`).

How to read `ablation.tsv`, in this order:

 1. `control_pairs` (in `selection.tsv`). The same selection on shuffled
    family labels. It should be near zero; if it is not, part of the selection
    is chance and nothing below can be attributed to family.
 2. `family_ap_*`: was family removed? One-versus-rest family probes fit on
    train, scored on validation (macro average precision, chance =
    `family_ap_chance`).
        base     on the untouched vectors
        frozen   the same probes on ablated validation vectors
        refit    probes fit on ablated train, scored on ablated validation:
                 is family still linearly recoverable?
                 Above `base` means the subtraction itself marks family
                 members (it took out more than the vectors contained).
        *_random the same two after ONE matched random ablation, as a reference
    If `refit` stays near `base`, family was not removed and no conclusion
    about solubility follows.
 3. `pair_*_same_removal`: within-family soluble/insoluble pairs whose two
    members lost exactly the same features. Only here is the comparison free
    of how much vector was removed. `pair_auroc_*` without the suffix is over
    all validation pairs, including pairs in which the members lost different
    sets (they belong to different additional families) or nothing.
 4. `drop_vs_null`, `z_vs_null`: overall validation AUROC against per-protein
    matched random ablations. A matched null is not a fair control (selected
    features fire harder than random ones in the proteins they were selected
    for), so if this moves while the same-removal pair AUROC holds, the
    representation was damaged; family was not shown to matter.
"""

from __future__ import annotations

import argparse
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nesg import (conditional, data, family_features, features, interventions, maps, metrics, paths,
                  plotting, runs, sae, selection)

SELECTIONS = ("f1", "contrast")
LABELS = {"f1": "F1 selection\n(family detectors)", "contrast": "Contrast selection\n(more active in family)"}
ANCHOR_TOPS = (1, 10)     # the rule: try 1, widen to 10 only if coverage is below the floor
COVERAGE_FLOOR = 0.5      # share of validation proteins that must be ablatable
EMPTY = frozenset()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layers", default="33", help="comma-separated ESM-2 layers, or 'all' (default: 33)")
    p.add_argument("--normalisation", default="reference", choices=["reference", "biased"],
                   help="SAE input normalisation (must match the cached statistics you want to reuse)")
    p.add_argument("--pfam", default="raw", choices=["raw", "resolved"], help="Pfam memberships")
    p.add_argument("--probe-c", type=float, default=0.003, help="solubility probe regularisation")
    p.add_argument("--base", default="reconstruction", choices=["reconstruction", "raw"],
                   help="what is intervened on: the SAE reconstruction or the raw embedding")
    p.add_argument("--match", default="magnitude", choices=["magnitude", "count"],
                   help="how random features are matched to the removed ones")
    p.add_argument("--n-draws", type=int, default=100, help="matched random ablations in the null")
    p.add_argument("--dose-draws", type=int, default=20, help="random ablations per family in the dose table")
    p.add_argument("--min-f1", type=float, default=0.7, help="f1 selection: held-out F1 a feature must exceed")
    p.add_argument("--fdr", type=float, default=0.05, help="contrast selection: false discovery rate")
    p.add_argument("--n-perm", type=int, default=100, help="contrast selection: label permutations")
    p.add_argument("--max-per-family", type=int, default=None,
                   help="keep at most this many features per family, best first (default: all that pass)")
    p.add_argument("--seed", type=int, default=1031)
    p.add_argument("--workers", type=int, default=6, help="parallel map downloads if a layer is not cached")
    p.add_argument("--map-revision", default=paths.HF_DATASET_REVISION,
                   help="commit of the private dataset to read maps from (default: the pinned one)")
    args = p.parse_args(argv)
    wanted = paths.LAYERS if args.layers == "all" else tuple(int(x) for x in args.layers.split(","))
    unknown = set(wanted) - set(paths.LAYERS)
    if unknown:
        p.error(f"no InterProt SAE for layers {sorted(unknown)}; available: {paths.LAYERS}")
    args.layers = tuple(L for L in paths.LAYERS if L in wanted)   # always ascending
    return args


def coverage_ceiling(families, train, validation, min_family: int) -> float:
    """Share of validation proteins with a family that has `min_family` training members."""
    in_train = Counter(f for i in np.flatnonzero(train) for f in families[i])
    return float(np.mean([any(in_train[f] >= min_family for f in families[i]) for i in np.flatnonzero(validation)]))


def select(args, stats, families, train, validation, rng):
    """Both selections for one layer, made on train.

    Returns ({selection: {family: features}}, {selection: table}, the live features
    random draws come from, summary rows). The summary has one row per selection
    tried; `used` marks the one that is ablated.
    """
    rows = np.flatnonzero(train)
    annotated = rows[[len(families[i]) > 0 for i in rows]]
    live = selection.live_features(stats.Lhit[annotated])          # the pool sae_ablation draws from
    Lmax, train_families = stats.Lmax[rows], [families[i] for i in rows]
    shuffled = [train_families[i] for i in rng.permutation(len(rows))]   # family sizes kept, link to proteins broken

    def summarise(name, table, control, **settings):
        fmap = family_features.family_map(table, live=live, max_per_family=args.max_per_family)
        covered = family_features.coverage(fmap, families, validation)
        chosen = set().union(*map(set, fmap.values())) if fmap else set()
        return fmap, {"layer": stats.layer, "selection": name, **settings, "pairs": len(table),
                      "control_pairs": len(control), "features": len(chosen),
                      **{f"validation_{k}": v for k, v in covered.items()}}

    fmaps, tables, summary = {}, {}, []
    for anchor in ANCHOR_TOPS:                                       # the pre-registered rule
        table = family_features.f1_table(Lmax, train_families, anchor_top=anchor, min_f1=args.min_f1)
        control = family_features.f1_table(Lmax, shuffled, anchor_top=anchor, min_f1=args.min_f1)
        fmaps["f1"], row = summarise("f1", table, control, anchor_top=anchor)
        tables["f1"] = table
        row["coverage_ceiling"] = coverage_ceiling(families, train, validation, table.attrs["min_family"])
        summary.append(row)
        if row["validation_ablatable_fraction"] >= COVERAGE_FLOOR:
            break
    for row in summary:
        row["used"] = row is summary[-1]

    table = family_features.contrast_table(Lmax, train_families, n_perm=args.n_perm, fdr=args.fdr, seed=args.seed)
    control = family_features.contrast_table(Lmax, shuffled, n_perm=args.n_perm, fdr=args.fdr, seed=args.seed)
    fmaps["contrast"], row = summarise("contrast", table, control, anchor_top=np.nan)
    tables["contrast"] = table
    row.update(coverage_ceiling=coverage_ceiling(families, train, validation, table.attrs["min_family"]), used=True)
    summary.append(row)
    return fmaps, tables, np.flatnonzero(live), summary


def evaluate(layer, name, fmap, families, pool, args, rng) -> dict:
    """One selection at one layer: `conditional.run` plus the two checks it lacks."""
    train, validation = ~layer.validation, layer.validation
    # Only validation proteins are read out, so only they need the null's random draws.
    validation_families = [f if validation[i] else EMPTY for i, f in enumerate(families)]
    row = conditional.run(layer, fmap, validation_families, pool, n_draws=args.n_draws, rng=rng,
                          check_family=False, label=name, match=args.match)

    # Pairs in which both members lost exactly the same, non-empty feature set.
    removed = conditional.protein_features(fmap, families)          # every protein: the refit check needs train too
    ablated = conditional.apply(layer, removed)
    pairs = metrics.within_family_pairs(layer.labels, validation_families)
    same = np.array([len(removed[a]) > 0 and np.array_equal(removed[a], removed[b]) for a, b in pairs], bool)
    before, after = layer.probe.decision_function(layer.base), layer.probe.decision_function(ablated)
    row.update(n_pairs_same_removal=int(same.sum()),
               pair_auroc_base_same_removal=metrics.pair_auroc(before, pairs[same]),
               pair_auroc_ablated_same_removal=metrics.pair_auroc(after, pairs[same]))
    row["pair_drop_same_removal"] = row["pair_auroc_base_same_removal"] - row["pair_auroc_ablated_same_removal"]

    # Was family removed? Held-out family probes, with one matched random ablation for reference.
    bins = conditional.strata(layer, pool) if args.match == "magnitude" else None
    random = conditional.apply(layer, conditional.draw_matched(removed, pool, rng, bins))
    kept = conditional.family_readout(layer.base, {"base": layer.base, "frozen": ablated, "frozen_random": random},
                                      families, train, validation, names=fmap)
    refit = conditional.family_readout(ablated, {"refit": ablated}, families, train, validation, names=fmap)
    refit_random = conditional.family_readout(random, {"refit_random": random}, families, train, validation, names=fmap)
    row.update(family_ap_families=kept["families"], family_ap_chance=kept["chance"],
               **{f"family_ap_{k}": v for k, v in {**kept, **refit, **refit_random}.items()
                  if k not in ("families", "chance")})
    # raw_auroc: the probe on the untouched embedding. base_auroc (from `run`) is the same probe on the
    # vectors the ablation starts from, so base - raw is the SAE round trip, not the intervention.
    return {"layer": layer.stats.layer, "raw_auroc": layer.raw_auroc, **row}


def figure(results: pd.DataFrame, layer: int, args, out) -> None:
    """Three panels in reading order: was family removed, within-family pairs, overall AUROC."""
    rows = results[results.layer == layer].set_index("selection")
    names = [s for s in SELECTIONS if s in rows.index]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    x = np.arange(len(names))

    def bars(ax, columns, colors, labels, ticks=None, raise_by=None, width=0.8):
        """Grouped bars, one group per selection; `raise_by` lifts a column's value labels (above an error bar)."""
        step = width / len(columns)
        for k, (column, color, label) in enumerate(zip(columns, colors, labels)):
            values = rows.loc[names, column].to_numpy(float)
            lift = np.zeros(len(names)) if raise_by is None or column not in raise_by else raise_by[column]
            ax.bar(x - width / 2 + step * (k + 0.5), values, step * 0.92, color=color, label=label)
            for xi, v, up in zip(x - width / 2 + step * (k + 0.5), values, lift):
                if np.isfinite(v):
                    ax.text(xi, v + up + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(ticks or [LABELS[n] for n in names])
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2))   # below the tick labels

    ax = axes[0]
    bars(ax, ["family_ap_base", "family_ap_frozen", "family_ap_refit", "family_ap_refit_random"],
         [plotting.GREY, plotting.ORANGE, plotting.BLUE, plotting.LIGHT],
         ["before", "after, same probes", "after, probes refit", "random ablation, probes refit"])
    ax.set(title="1. Was family removed?", ylabel="Family average precision (train to validation)", ylim=(0, 1.08))

    ax = axes[1]
    bars(ax, ["pair_auroc_base_same_removal", "pair_auroc_ablated_same_removal"],
         [plotting.GREY, plotting.BLUE], ["before", "own-family features removed"],
         ticks=[f"{LABELS[n]}\n{int(rows.loc[n, 'n_pairs_same_removal'])} pairs" for n in names])
    plotting.chance_line(ax)
    ax.set(title="2. Within-family pairs that lost identical features", ylabel="Pair AUROC", ylim=(0.4, 1.0))

    ax = axes[2]
    null_sd = rows.loc[names, "null_sd"].to_numpy(float)
    bars(ax, ["base_auroc", "ablated_auroc", "null_mean_auroc"], [plotting.GREY, plotting.BLUE, plotting.LIGHT],
         ["before", "own-family features removed", f"random features matched on {args.match} (bar: 2 SD)"],
         raise_by={"null_mean_auroc": 2 * null_sd})
    ax.errorbar(x - 0.4 + 0.8 / 3 * 2.5, rows.loc[names, "null_mean_auroc"].to_numpy(float), yerr=2 * null_sd,
                fmt="none", ecolor="#555555", capsize=3, lw=1)
    low = np.nanmin(rows.loc[names, ["base_auroc", "ablated_auroc", "null_mean_auroc"]].to_numpy(float))
    ax.set(title="3. All validation proteins", ylabel="Solubility probe AUROC", ylim=(min(0.5, low - 0.05), 1.0))

    fig.tight_layout()
    fig.text(0.01, -0.06,
             f"ESM-2 650M, layer {layer}; InterProt SAE features chosen on train, read out on validation; "
             f"intervention on the {args.base} base, pooled vectors only (ESM-2 is not re-run).\n"
             f"Null: {args.n_draws} per-protein random ablations. "
             "Read the panels left to right: panel 3 means nothing unless panel 1 shows family was removed.",
             fontsize=8, color="#555555")
    plotting.save(fig, out, f"family_ablation_layer{layer:02d}")
    plt.close(fig)


def main(argv=None) -> None:
    args = parse_args(argv)
    plotting.use_style()
    out = runs.results_folder("family_ablation")

    dev = data.load_development()
    families = data.families_of(data.load_pfam(args.pfam), dev.sha256)
    train, validation = dev.split.eq("train").to_numpy(), dev.split.eq("validation").to_numpy()
    has_family = np.array([len(f) > 0 for f in families])
    print(f"{len(dev)} proteins: {int(train.sum())} train, {int(validation.sum())} validation "
          f"({int((validation & has_family).sum())} with a Pfam family, {args.pfam} memberships)\n")

    store = maps.MapStore(revision=args.map_revision)
    selections, results, doses = [], [], []
    for L in args.layers:
        model = sae.load(L)
        stats = features.layer_stats(L, dev.sha256, store=store, sae=model, convention=args.normalisation,
                                     workers=args.workers)
        layer = interventions.prepare(stats, model, dev, C=args.probe_c, base=args.base)
        fmaps, tables, pool, summary = select(args, stats, families, train, validation,
                                              np.random.default_rng([args.seed, L, 0]))
        selections += summary
        for name in SELECTIONS:
            tables[name].assign(layer=L).to_csv(out / f"selected_{name}_layer{L:02d}.tsv", sep="\t", index=False)
            row = next(r for r in summary if r["selection"] == name and r["used"])
            if row["validation_ablatable"] == 0:
                print(f"layer {L}, {name}: no validation protein can be ablated; skipped")
                continue
            rng = np.random.default_rng([args.seed, L, 1 + SELECTIONS.index(name)])
            results.append(evaluate(layer, name, fmaps[name], families, pool, args, rng))
            validation_families = [f if validation[i] else EMPTY for i, f in enumerate(families)]
            dose = conditional.dose_response(layer, fmaps[name], validation_families, pool, n_draws=args.dose_draws, rng=rng)
            doses.append(dose.assign(layer=L, selection=name))
        print(f"layer {L}: done", flush=True)

    selections = pd.DataFrame(selections)
    selections.to_csv(out / "selection.tsv", sep="\t", index=False)
    results = pd.DataFrame(results)
    results.to_csv(out / "ablation.tsv", sep="\t", index=False)
    doses = pd.concat(doses, ignore_index=True) if doses else pd.DataFrame()
    doses.to_csv(out / "dose_response.tsv", sep="\t", index=False)

    last = args.layers[-1]
    print(f"\n== Selection on train (layer {last}); coverage of the {int(validation.sum())} validation proteins")
    shown = selections[selections.layer == last]
    print(shown[["selection", "anchor_top", "used", "pairs", "control_pairs", "features", "validation_families_covered",
                 "validation_ablatable", "validation_ablatable_fraction", "coverage_ceiling"]].round(3).to_string(index=False))
    f1_rows = shown[shown.selection == "f1"]
    used = f1_rows[f1_rows.used].iloc[0]
    print(f"f1 rule: anchor_top=1 covers {f1_rows.iloc[0].validation_ablatable_fraction:.1%} of validation proteins "
          f"(floor {COVERAGE_FLOOR:.0%}) -> anchor_top={int(used.anchor_top)} is used.")
    if used.coverage_ceiling < COVERAGE_FLOOR:
        print(f"NOTE: at most {used.coverage_ceiling:.1%} of validation proteins have a family with enough training "
              f"members, so the {COVERAGE_FLOOR:.0%} floor cannot be reached and the rule always widens.")
    for _, r in shown[shown.used].iterrows():
        if r.control_pairs > 0.1 * max(r.pairs, 1):
            print(f"WARNING: {r.selection}: {int(r.control_pairs)} pairs pass on shuffled family labels against "
                  f"{int(r.pairs)} on the real ones; much of this selection is chance.")

    if len(results):
        for L in args.layers:
            if (results.layer == L).any():
                figure(results, L, args, out)
        shown = results[results.layer == last].set_index("selection")
        print(f"\n== Ablation at layer {last} (probe AUROC on validation: raw {layer.raw_auroc:.3f}, "
              f"on the {args.base} base {layer.base_auroc:.3f})")
        print("1. was family removed? held-out family average precision")
        print(shown[["family_ap_families", "family_ap_chance", "family_ap_base", "family_ap_frozen", "family_ap_refit",
                     "family_ap_frozen_random", "family_ap_refit_random"]].round(3).to_string())
        print("\n2. within-family pairs (same_removal = both members lost identical features)")
        print(shown[["n_pairs_same_removal", "pair_auroc_base_same_removal", "pair_auroc_ablated_same_removal",
                     "pair_drop_same_removal", "n_pairs", "pair_auroc_base", "pair_auroc_ablated"]].round(3).to_string())
        print(f"\n3. all validation proteins, against {args.n_draws} random ablations matched on {args.match}")
        print(shown[["proteins_ablated", "features_per_protein_median", "base_auroc", "ablated_auroc", "null_mean_auroc",
                     "drop_vs_null", "z_vs_null", "null_fraction_at_or_below"]].round(3).to_string())
        dose = doses[doses.layer == last] if len(doses) else doses
        print(f"\n4. per family: features removed against AUROC lost ({len(dose)} families with enough validation proteins)")
        if len(dose):
            print(dose.drop(columns="layer").round(3).to_string(index=False))

    runs.record(out, {"experiment": "family_ablation", **vars(args), "anchor_tops": ANCHOR_TOPS,
                      "coverage_floor": COVERAGE_FLOOR, "selection_split": "train", "readout_split": "validation"})
    print("\nwritten to", paths.rel(out))
    print(*sorted(p.name for p in out.iterdir()), sep="\n")


if __name__ == "__main__":
    main()
