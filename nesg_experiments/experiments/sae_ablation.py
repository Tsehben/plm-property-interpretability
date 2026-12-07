"""SAE feature ablation and steering against a random-feature null.

    python -m experiments.sae_ablation --layers 33          (from nesg_experiments/)
    python -m experiments.sae_ablation --layers all

Question: which InterProt SAE features does the solubility probe rely on?
Features are chosen on the TRAINING split by seven criteria, then removed
(ablation) or amplified (steering) in the VALIDATION proteins, and the effect
on the frozen probe is compared with random features.

    within_family   differ between soluble and insoluble proteins inside a Pfam family
    family          separate one family from the rest (no solubility labels used)
    five properties correlate with AGGRESCAN, APR fraction, hydrophobicity, charge, length

Needs a Hugging Face token in the environment (see `nesg/auth.py`). The first
run of a layer streams about 3,000 activation maps (10 to 15 minutes); after
that the layer is cached and the script takes seconds. No test proteins are
involved: maps exist for train and validation only.

Part A repeats the configuration of the original notebook
(SAE_ablation_standalone_hf.ipynb) and compares with the numbers it printed,
kept in `data/sae_ablation_legacy_reference.tsv`, the only surviving record of
that run. What can and cannot match:

  * Probe AUROC, raw and after SAE reconstruction, and the within-family
    ablation drop and steering shift are deterministic and should agree.
    (With --normalisation reference the input scaling differs from the
    original by a factor of 0.9996; use --normalisation biased for the
    original's exact convention.)
  * Property and family selections depend on how ties among zero activations
    are ordered by the sorting routine, so they can differ slightly between
    machines and library versions.
  * z-scores depend on 20 random draws. The original stream is replayed only
    when all nine layers are run in order.

Part B is the version to build on:

  * feature-set size swept over --n-features (the original used 200; an
    earlier slide caption said 25). Choose --primary-n before looking: there
    is no test set to confirm on.
  * a null of --n-draws random sets (the original used 20), a fresh seeded
    stream per layer and size. `*_null_fraction_below` is the share of random
    sets at or below the observed value (1.0 = above every draw).
  * tied activations share a rank, so results do not depend on protein order.
  * steering signs: within-family features are pushed in their soluble
    direction, property features toward higher property values, family
    features are amplified; the null amplifies random features.
  * `tied_at_cutoff` counts features left out despite scoring exactly the same
    as the last one selected. It is large for the family criterion (many
    features reach a family AUROC of 1.0), so that row is the least well-defined.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nesg import data, features, interventions, maps, paths, plotting, runs, sae, selection

CRITERIA = ["within_family", "aggregation_Na4vSS", "apr_fraction", "hydrophobicity",
            "charge_proxy", "log_length", "family"]
PROPERTY_CRITERIA = [c for c in CRITERIA if c in paths.PROPERTIES]
LABELS = {"within_family": "Within-family solubility", "family": "Pfam family", **paths.PROPERTY_LABELS}

# Part A: how far a value may be from the original notebook's printed number.
TOLERANCE = {"raw_auroc": 0.002, "recon_auroc": 0.002, "ablation_drop": 0.003, "steer_shift": 0.03,
             "ablation_z": 1.0, "steer_z": 1.0}
DETERMINISTIC = {("all", "raw_auroc"), ("all", "recon_auroc"),
                 ("within_family", "ablation_drop"), ("within_family", "steer_shift")}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layers", default="33", help="comma-separated ESM-2 layers, or 'all' (default: 33)")
    p.add_argument("--normalisation", default="reference", choices=["reference", "biased"],
                   help="SAE input normalisation: InterProt's code, or the original notebook's")
    p.add_argument("--pfam", default="raw", choices=["raw", "resolved"],
                   help="Pfam memberships (the original run used raw)")
    p.add_argument("--probe-c", type=float, default=0.003, help="probe regularisation (the original notebook's value)")
    p.add_argument("--eps", type=float, default=0.10, help="steering size as a fraction of the embedding norm")
    p.add_argument("--base", default="reconstruction", choices=["reconstruction", "raw"],
                   help="what Part B intervenes on: the SAE reconstruction or the raw embedding")
    p.add_argument("--n-features", default="25,50,100,200", help="feature-set sizes for Part B")
    p.add_argument("--primary-n", type=int, default=200, help="the size the headline figure uses")
    p.add_argument("--n-draws", type=int, default=200, help="random feature sets in the null")
    p.add_argument("--seed", type=int, default=1031)
    p.add_argument("--workers", type=int, default=6, help="parallel map downloads (Hugging Face rate-limits above ~6)")
    p.add_argument("--map-revision", default=paths.HF_DATASET_REVISION,
                   help="commit of the private dataset to read maps from (default: the pinned one)")
    args = p.parse_args(argv)
    wanted = paths.LAYERS if args.layers == "all" else tuple(int(x) for x in args.layers.split(","))
    unknown = set(wanted) - set(paths.LAYERS)
    if unknown:
        p.error(f"no InterProt SAE for layers {sorted(unknown)}; available: {paths.LAYERS}")
    args.layers = tuple(L for L in paths.LAYERS if L in wanted)   # always ascending
    args.n_features = tuple(int(x) for x in args.n_features.split(","))
    if args.primary_n not in args.n_features:
        p.error("--primary-n must be one of --n-features")
    return args


def part_a(args, dev, families, stats, saes) -> pd.DataFrame:
    """The original configuration: 200 features, 20 draws, order-broken ties, one shared stream."""
    rng = np.random.default_rng(args.seed)
    results = []
    for L in args.layers:
        table = selection.score_table(stats[L], dev, families, PROPERTY_CRITERIA, ties="ordinal")
        layer = interventions.prepare(stats[L], saes[L], dev, C=args.probe_c, base="reconstruction")
        results.append(interventions.compare(layer, table, CRITERIA, n_features=200, n_draws=20,
                                             rng=rng, eps=args.eps, family_sign="positive"))
        print(f"  layer {L}: {table.attrs['n_mixed_families']} mixed-label training families, "
              f"{int(table.live.sum())} live features")
    return pd.concat(results, ignore_index=True)


def compare_with_original(result: pd.DataFrame, layers) -> pd.DataFrame:
    """Line Part A up against the numbers printed by the original notebook."""
    reference = pd.read_csv(paths.SAE_LEGACY_REFERENCE, sep="\t")
    now = result.rename(columns={"base_auroc": "recon_auroc"})
    rows = []
    for L in layers:
        first = now[now.layer == L].iloc[0]
        rows += [{"layer": L, "selection": "all", "quantity": q, "now": first[q]} for q in ("raw_auroc", "recon_auroc")]
        for _, r in now[now.layer == L].iterrows():
            rows += [{"layer": L, "selection": r.selection, "quantity": q, "now": r[q]}
                     for q in ("ablation_drop", "steer_shift", "ablation_z", "steer_z")]
    check = pd.DataFrame(rows).merge(reference[["layer", "selection", "quantity", "value"]],
                                     on=["layer", "selection", "quantity"]).rename(columns={"value": "original"})
    check["difference"] = check.now - check.original
    check["within_tolerance"] = check.difference.abs() <= check.quantity.map(TOLERANCE)
    check["kind"] = ["deterministic" if (s, q) in DETERMINISTIC else "random draws" if q.endswith("_z") else "tie-dependent"
                     for s, q in zip(check.selection, check.quantity)]
    return check


def part_b(args, dev, families, stats, saes, out):
    """The clean version: size sweep, large null, standard ties. Returns (results, score tables)."""
    score_tables, results = {}, []
    for L in args.layers:
        score_tables[L] = selection.score_table(stats[L], dev, families, PROPERTY_CRITERIA, ties="average")
        score_tables[L].to_csv(out / f"feature_scores_layer{L:02d}.tsv", sep="\t", index=False)
        layer = interventions.prepare(stats[L], saes[L], dev, C=args.probe_c, base=args.base)
        for n in args.n_features:
            results.append(interventions.compare(layer, score_tables[L], CRITERIA, n_features=n, n_draws=args.n_draws,
                                                 rng=np.random.default_rng([args.seed, L, n]), eps=args.eps))
    return pd.concat(results, ignore_index=True), score_tables


def figure(headline: pd.DataFrame, args, layer: int, out) -> None:
    """Two panels of z-scores against the random-feature null, one bar per criterion."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    panels = [("ablation_z", "Ablation", "Remove the features\n(+ = probe loses more AUROC than random ablation)"),
              ("steer_z", "Steering", "Amplify the features\n(- = pushes the probe toward insoluble)")]
    positions = np.arange(len(CRITERIA))[::-1]
    colors = [plotting.BLUE if c == "within_family" else plotting.LIGHT if c == "family" else plotting.ORANGE
              for c in CRITERIA]
    for ax, (column, title, subtitle) in zip(axes, panels):
        values = headline[column].to_numpy()
        ax.axvspan(-2, 2, color="#eceff3", zorder=0)
        ax.barh(positions, values, color=colors, height=0.62)
        ax.axvline(0, color="#555555", lw=1)
        for y, v in zip(positions, values):
            ax.text(v + (0.15 if v >= 0 else -0.15), y, f"{v:+.1f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=9)
        limit = max(6.5, np.abs(values).max() + 1.5)
        ax.set(xlim=(-limit, limit), xlabel="SD from the matched random-feature null")
        ax.set_title(title, loc="left", fontweight="bold", pad=36)
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color="#555555")
        ax.grid(False)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([LABELS[c] for c in CRITERIA])
    fig.text(0.01, -0.06,
             f"ESM-2 650M, layer {layer}. InterProt SAE (4,096 features, top-k 128); probe AUROC raw "
             f"{headline.raw_auroc.iloc[0]:.3f}, on the {args.base} base {headline.base_auroc.iloc[0]:.3f}.\n"
             f"Top {args.primary_n} features per selection, chosen on train. Null: {args.n_draws} draws of "
             f"{args.primary_n} random live features; shaded band = 2 SD. Readout on validation proteins "
             "(steering: insoluble only).", fontsize=8, color="#555555")
    plotting.save(fig, out, f"ablation_steering_layer{layer:02d}")
    plt.close(fig)


def main(argv=None) -> None:
    args = parse_args(argv)
    plotting.use_style()
    out = runs.results_folder("sae_ablation")
    last = args.layers[-1]

    dev = data.load_development()
    families = data.families_of(data.load_pfam(args.pfam), dev.sha256)
    has_family = np.array([len(f) > 0 for f in families])
    train = dev.split.eq("train").to_numpy()
    print(f"{len(dev)} proteins: {int(train.sum())} train, {int((~train).sum())} validation")
    print(f"{int(has_family.sum())} have a Pfam family; {int((has_family & train).sum())} of those are in train")
    print(f"{int((~train & (dev.label == 0)).sum())} insoluble validation proteins carry the steering readout\n")

    store = maps.MapStore(revision=args.map_revision)
    saes = {L: sae.load(L) for L in args.layers}
    stats = {L: features.layer_stats(L, dev.sha256, store=store, sae=saes[L], convention=args.normalisation,
                                     workers=args.workers) for L in args.layers}

    print("\n== Part A: the original configuration")
    check = compare_with_original(part_a(args, dev, families, stats, saes), args.layers)
    check.to_csv(out / "part_a_comparison.tsv", sep="\t", index=False)
    print(check.groupby("kind").within_tolerance.agg(matched="sum", compared="size").to_string(), "\n")
    strict = check[check.kind == "deterministic"]
    if strict.within_tolerance.all():
        print("REPRODUCED: every deterministic quantity matches the original notebook.")
    else:
        print("NOT REPRODUCED: deterministic quantities differ from the original notebook. Rows that differ:")
        print(strict[~strict.within_tolerance].round(4).to_string(index=False))
    print()
    print(check[check.layer == last].round(3).to_string(index=False))

    print("\n== Part B: the clean version")
    results, score_tables = part_b(args, dev, families, stats, saes, out)
    results.to_csv(out / "ablation_steering.tsv", sep="\t", index=False)
    for L in args.layers:
        headline = results[(results.layer == L) & (results.n_features == args.primary_n)].set_index("selection").loc[CRITERIA]
        figure(headline, args, L, out)
    print(f"layer {last}, {args.primary_n} features per selection, {args.n_draws} random sets")
    print(f"probe AUROC on validation: raw {headline.raw_auroc.iloc[0]:.3f}, "
          f"on the {args.base} base {headline.base_auroc.iloc[0]:.3f}\n")
    print(headline[["ablation_drop", "ablation_z", "ablation_null_fraction_below",
                    "steer_shift", "steer_z", "steer_null_fraction_below", "tied_at_cutoff"]].round(3).to_string())

    print(f"\nTop within-family features at layer {last} "
          f"(https://interprot.com/#/sae-viz/SAE4096-L{last}/<feature>):")
    top = score_tables[last]
    top = top[top.live]
    top = top.reindex(top.within_family.abs().sort_values(ascending=False).index).head(15)
    print(top[["feature", "within_family", "family", "family_best", "fires_in"] + PROPERTY_CRITERIA].round(3).to_string(index=False))

    print("\nz-scores by feature-set size:")
    sizes = results[results.layer == last]
    for column in ("ablation_z", "steer_z"):
        print(column)
        print(sizes.pivot(index="selection", columns="n_features", values=column).loc[CRITERIA].round(1).to_string(), "\n")

    runs.record(out, {"experiment": "sae_ablation", **vars(args),
                      "selection_split": "train", "readout_split": "validation"})
    print("written to", paths.rel(out))
    print(*sorted(p.name for p in out.iterdir()), sep="\n")


if __name__ == "__main__":
    main()
