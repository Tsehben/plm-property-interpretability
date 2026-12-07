"""How many family features must go before family is gone? A dose sweep of family-feature ablation.

    python -m experiments.family_dose --layers 24                      (from nesg_experiments/)
    python -m experiments.family_dose --layers 4,8,12 --n chosen:24    the N the layer-24 sweep chose
    python -m experiments.family_dose --summarise                      removability by layer, one figure

`family_ablation` tested two doses at layer 33: a median of 2 features per
protein (F1 selection: nothing changed) and up to 3,711 (contrast selection:
the representation was destroyed). This script fills the gap. Features are
ranked per family on TRAIN, the top N per family are removed, and N is swept.
Readout on VALIDATION proteins. No test proteins: maps exist for train and
validation only.

Rankings (--ranking; each writes to its own folder):
    f1        features that pass InterProt's family-specificity test
              (held-out F1 > --min-f1), ranked by that F1. The sweep stops
              growing once N exceeds the number of passing features per family.
    f1-all    the same test with no F1 threshold: every candidate (feature,
              family) pair with held-out F1 above zero, ranked by F1.
    contrast  every feature more active inside the family than outside
              (`family_features.contrast_table`), ranked by effect size.
f1 and f1-all use family_ablation's anchor rule (anchor_top=1, widened to 10
if validation coverage is below half).

Two ablations at every N:
    conditional  each protein loses its OWN families' top-N features (the
                 question being asked).
    global       every protein loses the union of all families' top-N
                 features. This is the manipulation check that can be trusted
                 at large N: subtracting family-specific sets per protein
                 stamps each protein with its family, so the conditional
                 residual can become MORE family-decodable (at layer 33 the
                 refit family AP rose from 0.509 to 0.830). A global
                 subtraction is the same for everyone and cannot do that.
Each has a magnitude-matched random control of the same size (per protein for
conditional, one set for global; `global_random_overlap` is the share of the
global set the random set happens to contain).

Columns, in the order to read them:
 1. norm_removed*         mean of |removed| / |vector| over validation proteins
                          that lost something (conditional) or all validation
                          proteins (global); ablation and random control.
 2. *family_ap_refit*     family average precision with probes fit on ABLATED
                          train and scored on ABLATED validation
                          (`conditional.family_readout`); family_ap_base is the
                          untouched vectors, family_ap_chance the prevalence.
 3. pair_auroc_*          within-family pairs whose two members lost identical
                          features (for global: every validation pair).
 4. *ablated_auroc, *null* solubility AUROC against magnitude-matched random
                          ablations (--n-draws). Means nothing unless column
                          2 shows family was removed.

Every random control comes three ways: norm-matched (columns ending _norm:
random features until the same share of the vector is removed, per protein
for conditional, on average over validation proteins for global),
magnitude-matched (no suffix: each random feature as large on average as the
one it replaces) and count-matched (_count: the same number of features).
At layer 24 the magnitude-matched global set removed 2 to 4 times more of the
vector than the family set, which is why norm matching was added and is tried
first.

Choice of the N to report, fixed in this code before any output was seen, and
never using solubility:
    the largest N at which every random control still keeps at least
    --control-floor of the base family AP (refit), and the global random set
    overlaps the global family set by at most --max-overlap; reported as
    readable only if the conditional ablation removes at least --norm-floor of
    the pooled-vector norm there. If no N passes with the magnitude-matched
    controls (family features filling the top magnitude bins make the random
    set mostly the family set), the same rule is applied to the count-matched
    controls and the fallback is stated. The choice, the control and the reason
    go into run.json.
"""

from __future__ import annotations

import argparse
import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import family_ablation
from nesg import (conditional, data, family_features, features, interventions, maps, metrics, paths, plotting,
                  runs, sae, selection)

DOSES = "2,10,25,50,100,200,500,1000"
RANKINGS = ("f1", "f1-all", "contrast")
# What a dose curve built on each ranking is a claim about. They answer different questions.
CLAIMS = {
    "f1": "InterProt family detectors: features passing their published test (held-out F1 > 0.7)",
    "f1-all": "the most family-associated features by held-out F1, no threshold (not family detectors)",
    "contrast": "the features most elevated inside the family, by effect size (not family detectors)",
}
# control name -> column suffix, in the order the N rule tries them. "norm" removes the same share of
# the vector as the family set; "magnitude" matches each feature's average size; "count" only the number.
CONTROLS = {"norm": "_norm", "magnitude": "", "count": "_count"}
EMPTY = frozenset()


# ---------------------------------------------------------------- arguments
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layers", default="24", help="comma-separated ESM-2 layers, or 'all' (default: 24)")
    p.add_argument("--n", default=DOSES,
                   help=f"features per family to remove, comma-separated (default {DOSES}), or 'chosen:LL' "
                        "for the N that the sweep at layer LL chose")
    p.add_argument("--ranking", default="f1", choices=RANKINGS, help="how features are ranked per family")
    p.add_argument("--summarise", action="store_true", help="combine finished layers into removability by layer")
    p.add_argument("--norm-floor", type=float, default=0.10,
                   help="N rule: share of pooled-vector norm the conditional ablation must remove to be readable")
    p.add_argument("--control-floor", type=float, default=0.90,
                   help="N rule: share of base family AP every random control must keep")
    p.add_argument("--max-overlap", type=float, default=0.50,
                   help="N rule: largest share of the global family set the global random set may contain")
    p.add_argument("--pfam", default="raw", choices=["raw", "resolved"])
    p.add_argument("--normalisation", default="reference", choices=["reference", "biased"])
    p.add_argument("--probe-c", type=float, default=0.003, help="solubility probe regularisation")
    p.add_argument("--base", default="reconstruction", choices=["reconstruction", "raw"])
    p.add_argument("--n-draws", type=int, default=100, help="random ablations in each solubility null")
    p.add_argument("--min-f1", type=float, default=0.7, help="f1 ranking: held-out F1 a feature must exceed")
    p.add_argument("--fdr", type=float, default=0.05, help="contrast ranking: false discovery rate")
    p.add_argument("--n-perm", type=int, default=100, help="contrast ranking: label permutations")
    p.add_argument("--seed", type=int, default=1031)
    p.add_argument("--workers", type=int, default=4, help="parallel map downloads if a layer is not cached")
    p.add_argument("--map-revision", default=paths.HF_DATASET_REVISION)
    args = p.parse_args(argv)
    wanted = paths.LAYERS if args.layers == "all" else tuple(int(x) for x in args.layers.split(","))
    unknown = set(wanted) - set(paths.LAYERS)
    if unknown:
        p.error(f"no InterProt SAE for layers {sorted(unknown)}; available: {paths.LAYERS}")
    args.layers = tuple(L for L in paths.LAYERS if L in wanted)
    args.n_source, args.control = "command line", next(iter(CONTROLS))
    if args.n.startswith("chosen:"):
        source = int(args.n.split(":", 1)[1])
        record = folder(args, source) / "run.json"
        if not record.exists():
            p.error(f"no finished sweep at layer {source} for ranking {args.ranking} ({paths.rel(record)})")
        settings = json.loads(record.read_text())["settings"]
        chosen = settings["chosen_n"]
        if chosen is None:
            p.error(f"the sweep at layer {source} found no N that satisfies the rule; see its run.json")
        args.n, args.n_source = (int(chosen),), f"chosen by the sweep at layer {source}"
        args.control = settings["report_control"]
    else:
        args.n = tuple(sorted({int(x) for x in args.n.split(",")}))
    return args


def folder(args, layer=None):
    root = paths.RESULTS / "family_dose" / args.ranking
    return root if layer is None else root / f"layer{layer:02d}"


# ---------------------------------------------------------------- selection
def rank_features(args, stats, families, train, validation, rng):
    """Per-family ranked features, chosen on train. Returns (table, live mask, selection rows)."""
    rows = np.flatnonzero(train)
    annotated = rows[[len(families[i]) > 0 for i in rows]]
    live = selection.live_features(stats.Lhit[annotated])
    Lmax, train_families = stats.Lmax[rows], [families[i] for i in rows]
    shuffled = [train_families[i] for i in rng.permutation(len(rows))]

    if args.ranking == "contrast":
        def make(fams, _anchor):
            return family_features.contrast_table(Lmax, fams, n_perm=args.n_perm, fdr=args.fdr, seed=args.seed)
        anchors = (np.nan,)
    else:
        min_f1 = args.min_f1 if args.ranking == "f1" else 0.0

        def make(fams, anchor):
            return family_features.f1_table(Lmax, fams, anchor_top=int(anchor), min_f1=min_f1)
        anchors = family_ablation.ANCHOR_TOPS

    info = []
    for anchor in anchors:
        table, control = make(train_families, anchor), make(shuffled, anchor)
        fmap = family_features.family_map(table, live=live)
        per_family = np.array([len(v) for v in fmap.values()]) if fmap else np.zeros(1, int)
        covered = family_features.coverage(fmap, families, validation)
        info.append({"layer": stats.layer, "ranking": args.ranking, "anchor_top": anchor, "pairs": len(table),
                     "control_pairs": len(control), "families": len(fmap),
                     "features_per_family_median": float(np.median(per_family)),
                     "features_per_family_max": int(per_family.max()),
                     **{f"validation_{k}": v for k, v in covered.items()}})
        if covered["ablatable_fraction"] >= family_ablation.COVERAGE_FLOOR:
            break
    for row in info:
        row["used"] = row is info[-1]
    return table, live, info


# ---------------------------------------------------------------- one dose
def evaluate(layer, fmap, families, pool, bins, base_ap, args, rng) -> dict:
    """Both ablations, their random controls and the four readouts at one N."""
    train, validation = ~layer.validation, layer.validation
    names = list(fmap)
    validation_families = [f if validation[i] else EMPTY for i, f in enumerate(families)]
    size = np.linalg.norm(layer.base, axis=1)

    def removed_share(changed, mask):
        return float((np.linalg.norm(layer.base - changed, axis=1) / size)[mask].mean())

    def remove_everywhere(feats, rows=slice(None)):
        return layer.base[rows] - layer.stats.S[rows][:, feats] @ layer.w_dec[feats]

    def refit_ap(vectors):
        return conditional.family_readout(vectors, {"x": vectors}, families, train, validation, names=names)["x"]

    # conditional: each protein loses its own families' features
    own = conditional.protein_features(fmap, families)
    counts = np.array([len(f) for f in own])
    hit = validation & (counts > 0)
    ablated = conditional.apply(layer, own)
    random = conditional.apply(layer, conditional.draw_matched(own, pool, rng, bins))
    # global: everyone loses the union
    union = np.unique(np.concatenate(list(fmap.values())))
    union_random = conditional.draw_matched([union], pool, rng, bins)[0]
    g_ablated, g_random = remove_everywhere(union), remove_everywhere(union_random)
    # count-matched controls: same sizes, drawn from the whole pool regardless of magnitude
    random_c = conditional.apply(layer, conditional.draw_matched(own, pool, rng, None))
    union_random_c = conditional.draw_matched([union], pool, rng, None)[0]
    g_random_c = remove_everywhere(union_random_c)
    # norm-matched controls: random features until the same share of the vector is gone
    own_random_n = conditional.draw_norm_matched(layer, own, pool, rng)
    random_n = conditional.apply(layer, own_random_n)
    union_random_n = conditional.draw_norm_matched_global(layer, union, pool, rng, validation)
    g_random_n = remove_everywhere(union_random_n)
    random_n_counts = np.array([len(f) for f in own_random_n])

    row = {"families": len(fmap), "features_per_family_max": int(max(map(len, fmap.values()))),
           "global_features": len(union), "validation_proteins_ablated": int(hit.sum()),
           "features_per_protein_median": float(np.median(counts[hit])) if hit.any() else 0.0}
    # 1. norm removed
    row.update(norm_removed=removed_share(ablated, hit), norm_removed_random=removed_share(random, hit),
               global_norm_removed=removed_share(g_ablated, validation),
               global_norm_removed_random=removed_share(g_random, validation),
               global_random_overlap=len(np.intersect1d(union, union_random)) / len(union),
               norm_removed_random_count=removed_share(random_c, hit),
               global_norm_removed_random_count=removed_share(g_random_c, validation),
               global_random_overlap_count=len(np.intersect1d(union, union_random_c)) / len(union),
               norm_removed_random_norm=removed_share(random_n, hit),
               global_norm_removed_random_norm=removed_share(g_random_n, validation),
               global_random_overlap_norm=len(np.intersect1d(union, union_random_n)) / len(union),
               features_per_protein_median_random_norm=float(np.median(random_n_counts[hit])) if hit.any() else 0.0,
               global_features_random_norm=len(union_random_n))
    # 2. family AP, probes refit on ablated train, scored on ablated validation
    row.update(family_ap_families=base_ap["families"], family_ap_chance=base_ap["chance"],
               family_ap_base=base_ap["base"], family_ap_refit=refit_ap(ablated),
               family_ap_refit_random=refit_ap(random), global_family_ap_refit=refit_ap(g_ablated),
               global_family_ap_refit_random=refit_ap(g_random),
               family_ap_refit_random_count=refit_ap(random_c), global_family_ap_refit_random_count=refit_ap(g_random_c),
               family_ap_refit_random_norm=refit_ap(random_n), global_family_ap_refit_random_norm=refit_ap(g_random_n))
    # 3. within-family pairs that lost identical features
    pairs = metrics.within_family_pairs(layer.labels, validation_families)
    same = np.array([len(own[a]) > 0 and np.array_equal(own[a], own[b]) for a, b in pairs], bool).reshape(-1)
    before = layer.probe.decision_function(layer.base)
    row.update(n_pairs_same_removal=int(same.sum()),
               pair_auroc_base_same_removal=metrics.pair_auroc(before, pairs[same]),
               pair_auroc_ablated_same_removal=metrics.pair_auroc(layer.probe.decision_function(ablated), pairs[same]),
               global_n_pairs=len(pairs), global_pair_auroc_base=metrics.pair_auroc(before, pairs),
               global_pair_auroc_ablated=metrics.pair_auroc(layer.probe.decision_function(g_ablated), pairs))
    # 4. solubility against matched random ablations
    run = conditional.run(layer, fmap, validation_families, pool, n_draws=args.n_draws, rng=rng,
                          check_family=False, match="magnitude")
    validation_own = [f if validation[i] else np.array([], int) for i, f in enumerate(own)]
    run_c = conditional.run(layer, fmap, validation_families, pool, n_draws=args.n_draws, rng=rng,
                            check_family=False, match="count")
    labels = layer.labels[validation]
    rows = np.flatnonzero(validation)

    def global_null(match_bins):
        return np.array([metrics.auroc(labels, layer.probe.decision_function(remove_everywhere(
            conditional.draw_matched([union], pool, rng, match_bins)[0], rows))) for _ in range(args.n_draws)])
    null, null_c = global_null(bins), global_null(None)
    null_gn = np.array([metrics.auroc(labels, layer.probe.decision_function(remove_everywhere(
        conditional.draw_norm_matched_global(layer, union, pool, rng, validation), rows))) for _ in range(args.n_draws)])
    null_n = np.array([conditional.auroc_on(layer, conditional.apply(
        layer, conditional.draw_norm_matched(layer, validation_own, pool, rng))) for _ in range(args.n_draws)])
    g_auroc = metrics.auroc(labels, layer.probe.decision_function(g_ablated[rows]))
    row.update(raw_auroc=layer.raw_auroc, base_auroc=layer.base_auroc, ablated_auroc=run["ablated_auroc"],
               null_mean_auroc=run["null_mean_auroc"], null_sd=run["null_sd"], z_vs_null=run["z_vs_null"],
               global_ablated_auroc=g_auroc, global_null_mean_auroc=float(null.mean()),
               global_null_sd=float(null.std()), global_z_vs_null=float((null.mean() - g_auroc) / (null.std() + 1e-9)),
               null_mean_auroc_count=run_c["null_mean_auroc"], null_sd_count=run_c["null_sd"],
               z_vs_null_count=run_c["z_vs_null"], global_null_mean_auroc_count=float(null_c.mean()),
               global_null_sd_count=float(null_c.std()),
               global_z_vs_null_count=float((null_c.mean() - g_auroc) / (null_c.std() + 1e-9)),
               null_mean_auroc_norm=float(null_n.mean()), null_sd_norm=float(null_n.std()),
               z_vs_null_norm=float((null_n.mean() - run["ablated_auroc"]) / (null_n.std() + 1e-9)),
               global_null_mean_auroc_norm=float(null_gn.mean()), global_null_sd_norm=float(null_gn.std()),
               global_z_vs_null_norm=float((null_gn.mean() - g_auroc) / (null_gn.std() + 1e-9)))
    return row


# ---------------------------------------------------------------- the N rule
def choose_n(dose: pd.DataFrame, args):
    """The N to report: from norm removed and the random controls only, never solubility.

    Tried with the norm-matched controls first (equal amount removed), then
    magnitude-matched, then count-matched; a fallback is stated. Returns
    (N, readable, control, reason).
    """
    done = dose[dose.evaluated]
    keeps = args.control_floor * done.family_ap_base
    rule = (f"largest N whose random controls (conditional and global) keep >= {args.control_floor:.0%} of the base "
            f"family AP and whose global random set overlaps the family set by <= {args.max_overlap:.0%}; readable "
            f"if the conditional ablation removes >= {args.norm_floor:.0%} of the pooled-vector norm")
    for control, sfx in CONTROLS.items():
        ok = ((done[f"family_ap_refit_random{sfx}"] >= keeps) & (done[f"global_family_ap_refit_random{sfx}"] >= keeps)
              & (done[f"global_random_overlap{sfx}"] <= args.max_overlap))
        if ok.any():
            best = done[ok].iloc[-1]
            readable = bool(best.norm_removed >= args.norm_floor)
            first = next(iter(CONTROLS))
            note = "" if control == first else f"; no N passed with {first}-matched controls, so this falls back to {control}-matched"
            return int(best.n), readable, control, (
                f"{rule}, {control}-matched controls: N={int(best.n)}, removing {best.norm_removed:.1%} of the norm "
                f"({'readable' if readable else 'below the floor, not readable'}){note}")
    return None, False, None, rule + ": no N satisfies the controls under any matching"


# ---------------------------------------------------------------- figures
def dose_figure(dose: pd.DataFrame, layer: int, chosen, args, out) -> None:
    d = dose[dose.evaluated]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
    x = d.n.to_numpy()
    styles = {"conditional": dict(color=plotting.BLUE, marker="o"), "conditional random": dict(color=plotting.BLUE, ls="--", alpha=0.5, marker="o"),
              "global": dict(color=plotting.ORANGE, marker="s"), "global random": dict(color=plotting.ORANGE, ls="--", alpha=0.5, marker="s"),
              "conditional random, count": dict(color=plotting.BLUE, ls=":", alpha=0.5), "global random, count": dict(color=plotting.ORANGE, ls=":", alpha=0.5),
              "conditional random, norm": dict(color=plotting.BLUE, ls="-.", marker="^"), "global random, norm": dict(color=plotting.ORANGE, ls="-.", marker="^")}

    def lines(ax, columns):
        for label, column in columns:
            ax.plot(x, d[column], label=label, **styles[label])
        ax.set_xscale("log")
        ax.set_xticks(x)                                  # only the doses evaluated, written out in full
        ax.set_xticklabels([str(int(v)) for v in x])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("features removed per family (N, at most)")
        if chosen is not None:
            ax.axvline(chosen, color="#888888", lw=1, ls=":")

    lines(axes[0], [("conditional", "norm_removed"), ("conditional random", "norm_removed_random"),
                    ("global", "global_norm_removed"), ("global random", "global_norm_removed_random"),
                    ("conditional random, count", "norm_removed_random_count"),
                    ("global random, count", "global_norm_removed_random_count"),
                    ("conditional random, norm", "norm_removed_random_norm"),
                    ("global random, norm", "global_norm_removed_random_norm")])
    axes[0].axhline(args.norm_floor, color="#bbbbbb", lw=1)
    axes[0].set(title="1. Share of pooled-vector norm removed", ylim=(0, 1))
    axes[0].legend(fontsize=7)
    lines(axes[1], [("conditional", "family_ap_refit"), ("conditional random", "family_ap_refit_random"),
                    ("global", "global_family_ap_refit"), ("global random", "global_family_ap_refit_random"),
                    ("conditional random, count", "family_ap_refit_random_count"),
                    ("global random, count", "global_family_ap_refit_random_count"),
                    ("conditional random, norm", "family_ap_refit_random_norm"),
                    ("global random, norm", "global_family_ap_refit_random_norm")])
    axes[1].axhline(d.family_ap_base.iloc[0], color=plotting.GREY, lw=1, label="untouched")
    axes[1].axhline(d.family_ap_chance.iloc[0], color="#bbbbbb", lw=1, ls=":", label="chance")
    axes[1].set(title="2. Family AP, probes refit on ablated train", ylim=(0, 1.02))
    lines(axes[2], [("conditional", "pair_auroc_ablated_same_removal"), ("global", "global_pair_auroc_ablated")])
    axes[2].axhline(d.global_pair_auroc_base.iloc[0], color=plotting.GREY, lw=1)
    plotting.chance_line(axes[2])
    axes[2].set(title="3. Within-family pair AUROC (identical removal)", ylim=(0.4, 1.0))
    lines(axes[3], [("conditional", "ablated_auroc"), ("conditional random, norm", "null_mean_auroc_norm"),
                    ("global", "global_ablated_auroc"), ("global random, norm", "global_null_mean_auroc_norm")])
    axes[3].axhline(d.base_auroc.iloc[0], color=plotting.GREY, lw=1)
    plotting.chance_line(axes[3])
    axes[3].set(title="4. Solubility AUROC (random: norm-matched null mean)", ylim=(0.4, 1.0))
    fig.tight_layout()
    fig.text(0.01, -0.08, f"ESM-2 layer {layer}. Features removed: {CLAIMS[args.ranking]}. Chosen on train, read out "
             f"on validation, {args.base} base.\nRandom controls: dash-dot = norm-matched (same amount removed), dashed = magnitude-matched, dotted = count-matched. "
             f"Vertical line: the reported N ({chosen}). Panel 4 means nothing unless panel 2 shows family was removed "
             "(global is the trustworthy check).", fontsize=8, color="#555555")
    plotting.save(fig, out, f"dose_layer{layer:02d}")
    plt.close(fig)


# ---------------------------------------------------------------- summary
def summarise(args) -> None:
    root = folder(args)
    rows = []
    for record in sorted(root.glob("layer*/run.json")):
        settings = json.loads(record.read_text())["settings"]
        n = settings["report_n"]
        dose = pd.read_csv(record.parent / "dose.tsv", sep="\t")
        if n is None or not (dose.n == n).any():
            continue
        r = dose[dose.n == n].iloc[0]
        if not r.evaluated:
            r = dose[dose.evaluated & (dose.n <= n)].iloc[-1]
        span = r.family_ap_base - r.family_ap_chance
        sfx = CONTROLS[settings["report_control"] or next(iter(CONTROLS))]
        rows.append({"layer": int(settings["layer"]), "n": n, "n_source": settings["n_source"],
                     "readable": settings["readable"], "norm_removed": r.norm_removed,
                     "global_norm_removed": r.global_norm_removed, "global_random_overlap": r.global_random_overlap,
                     "family_ap_base": r.family_ap_base, "global_family_ap_refit": r.global_family_ap_refit,
                     "global_family_ap_refit_random": r.global_family_ap_refit_random,
                     "control": settings["report_control"], "claim": CLAIMS[args.ranking],
                     "global_removability": (r[f"global_family_ap_refit_random{sfx}"] - r.global_family_ap_refit) / span,
                     "conditional_removability": (r[f"family_ap_refit_random{sfx}"] - r.family_ap_refit) / span,
                     **{f"global_removability_{c}": (r[f"global_family_ap_refit_random{x}"] - r.global_family_ap_refit) / span
                        for c, x in CONTROLS.items()},
                     **{f"global_random_overlap_{c}": r[f"global_random_overlap{x}"] for c, x in CONTROLS.items()}})
    if not rows:
        raise SystemExit(f"no finished layers under {paths.rel(root)}")
    table = pd.DataFrame(rows).sort_values("layer")
    probe = pd.read_csv(paths.RESULTS / "pfam_probe" / "summary.tsv", sep="\t").set_index("layer")
    table["decodability_test_auroc"] = probe.pfam_test_auroc.reindex(table.layer).to_numpy()
    table.to_csv(root / "by_layer.tsv", sep="\t", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = plotting.layer_axis(ax, list(table.layer))
    ax.plot(x, table.decodability_test_auroc, "o-", color=plotting.GREY,
            label="family decodability (pfam_probe: test AUROC, raw embedding)")
    ax.plot(x, table.global_removability, "s-", color=plotting.ORANGE,
            label=f"family removability (global ablation, beyond random; {', '.join(sorted(set(table.control)))}-matched)")
    ax.axhline(0, color="#888888", lw=1, ls=":")
    ax.set(ylim=(min(-0.1, table.global_removability.min() - 0.05), 1.05), ylabel="AUROC  /  share removed",
           title=f"Removing {args.ranking} features: {CLAIMS[args.ranking]}")
    ax.legend(fontsize=8, loc="lower left")
    fig.text(0.01, -0.08, "Removability = (refit family AP after a matched random ablation - after the family "
             "ablation) / (untouched family AP - chance), at each layer's reported N.", fontsize=8, color="#555555")
    plotting.save(fig, root, "removability_by_layer")
    plt.close(fig)
    print(table.round(3).to_string(index=False))
    runs.record(root, {"experiment": "family_dose summary", "ranking": args.ranking, "claim": CLAIMS[args.ranking],
                       "layers": list(table.layer)})
    print("\nwritten to", paths.rel(root))


# ---------------------------------------------------------------- main
def main(argv=None) -> None:
    args = parse_args(argv)
    plotting.use_style()
    if args.summarise:
        summarise(args)
        return

    dev = data.load_development()
    families = data.families_of(data.load_pfam(args.pfam), dev.sha256)
    train, validation = dev.split.eq("train").to_numpy(), dev.split.eq("validation").to_numpy()
    store = maps.MapStore(revision=args.map_revision)
    for L in args.layers:
        out = folder(args, L)
        out.mkdir(parents=True, exist_ok=True)
        model = sae.load(L)
        stats = features.layer_stats(L, dev.sha256, store=store, sae=model, convention=args.normalisation,
                                     workers=args.workers)
        layer = interventions.prepare(stats, model, dev, C=args.probe_c, base=args.base)
        table, live, info = rank_features(args, stats, families, train, validation, np.random.default_rng([args.seed, L, 0]))
        pd.DataFrame(info).to_csv(out / "selection.tsv", sep="\t", index=False)
        full = family_features.family_map(table, live=live)
        used = info[-1]
        print(f"\n== layer {L}, ranking '{args.ranking}' = {CLAIMS[args.ranking]}")
        print(f"   {used['families']} families, features per family "
              f"median {used['features_per_family_median']:.0f}, max {used['features_per_family_max']}; "
              f"{used['pairs']} pairs pass, {used['control_pairs']} on shuffled labels", flush=True)
        if not full:
            print(f"layer {L}: no family has a selected feature; skipped")
            continue

        pool = np.flatnonzero(live)
        bins = conditional.strata(layer, pool)
        names = list(full)
        base_ap = conditional.family_readout(layer.base, {"base": layer.base}, families, ~layer.validation,
                                             layer.validation, names=names)
        rows, previous = [], None
        for N in args.n:
            fmap = family_features.family_map(table, live=live, max_per_family=N)
            signature = {k: tuple(v) for k, v in fmap.items()}
            if signature == previous:
                rows.append({"layer": L, "n": N, "evaluated": False, "same_set_as_n": rows[-1]["same_set_as_n"]})
                print(f"  N={N}: same features as N={rows[-1]['same_set_as_n']} (the ranking yields at most "
                      f"{used['features_per_family_max']} per family)", flush=True)
                continue
            previous = signature
            row = evaluate(layer, fmap, families, pool, bins, base_ap, args, np.random.default_rng([args.seed, L, N]))
            rows.append({"layer": L, "n": N, "evaluated": True, "same_set_as_n": N, **row})
            print(f"  N={N}: done", flush=True)
        dose = pd.DataFrame(rows)

        if args.n_source == "command line" and len(args.n) > 1:
            chosen, readable, control, reason = choose_n(dose, args)
            report_n = chosen
        else:
            chosen, report_n, control = None, args.n[0], args.control
            r = dose.iloc[0]
            readable = bool(r.get("norm_removed", 0) >= args.norm_floor)
            reason = f"N={report_n} {args.n_source}, {control}-matched controls; not chosen at this layer"
        dose.to_csv(out / "dose.tsv", sep="\t", index=False)
        dose_figure(dose, L, report_n, args, out)

        shown = dose[dose.evaluated].set_index("n")
        print(f"\nlayer {L}: probe AUROC raw {layer.raw_auroc:.3f}, on the {args.base} base {layer.base_auroc:.3f}; "
              f"{int(shown.validation_proteins_ablated.iloc[0])} validation proteins ablated")
        print("1. norm removed")
        print(shown[["features_per_protein_median", "features_per_protein_median_random_norm", "norm_removed",
                     "norm_removed_random_norm", "norm_removed_random", "norm_removed_random_count"]].round(3).to_string())
        print(shown[["global_features", "global_features_random_norm", "global_norm_removed",
                     "global_norm_removed_random_norm", "global_norm_removed_random", "global_norm_removed_random_count",
                     "global_random_overlap_norm", "global_random_overlap", "global_random_overlap_count"]].round(3).to_string())
        print(f"2. family AP, refit (untouched {shown.family_ap_base.iloc[0]:.3f}, chance "
              f"{shown.family_ap_chance.iloc[0]:.3f}, {int(shown.family_ap_families.iloc[0])} families)")
        print(shown[["family_ap_refit", "family_ap_refit_random_norm", "family_ap_refit_random",
                     "family_ap_refit_random_count", "global_family_ap_refit", "global_family_ap_refit_random_norm",
                     "global_family_ap_refit_random", "global_family_ap_refit_random_count"]].round(3).to_string())
        print("3. within-family pair AUROC")
        print(shown[["n_pairs_same_removal", "pair_auroc_base_same_removal", "pair_auroc_ablated_same_removal",
                     "global_n_pairs", "global_pair_auroc_base", "global_pair_auroc_ablated"]].round(3).to_string())
        print("4. solubility AUROC against matched random ablations")
        print(shown[["base_auroc", "ablated_auroc", "null_mean_auroc_norm", "z_vs_null_norm", "null_mean_auroc",
                     "z_vs_null", "null_mean_auroc_count", "z_vs_null_count"]].round(3).to_string())
        print(shown[["global_ablated_auroc", "global_null_mean_auroc_norm", "global_z_vs_null_norm",
                     "global_null_mean_auroc", "global_z_vs_null", "global_null_mean_auroc_count",
                     "global_z_vs_null_count"]].round(3).to_string())
        print(f"\nreported N: {reason}")

        runs.record(out, {"experiment": "family_dose", **{k: v for k, v in vars(args).items() if k != "layers"},
                          "layer": L, "anchor_rule": family_ablation.ANCHOR_TOPS,
                          "coverage_floor": family_ablation.COVERAGE_FLOOR, "claim": CLAIMS[args.ranking],
                          "chosen_n": chosen, "report_n": report_n, "report_control": control,
                          "readable": readable, "n_reason": reason, "selection_split": "train",
                          "readout_split": "validation"})
        print("written to", paths.rel(out), flush=True)


if __name__ == "__main__":
    main()
