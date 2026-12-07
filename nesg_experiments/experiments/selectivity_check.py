"""How selective are the features family_ablation selected? Leakage outside the family, and norm removed.

    python -m experiments.selectivity_check --layers 33        (from nesg_experiments/)

Rebuilds the two selections exactly as experiments.family_ablation does (same
arguments, same seeds; checked against its saved selection.tsv when present),
then runs nesg/selectivity.py on the validation proteins:

    leakage   per (feature, family): activation outside the family relative to
              inside (leak_ratio), the share of non-members it fires in
              (fire_frac_out), and the share of its global removal spent on
              non-members (waste).
    compare   pooled-vector norm removed per protein, conditional (own
              families' features) vs global (every selected feature). The
              medians run over ALL validation proteins, most of which lose
              nothing under conditional; the `*_ablated` rows repeat them over
              the proteins conditional actually touches.

Needs only the layer's cached SAE statistics: no downloads once cached, CPU,
a few minutes (the contrast selection takes most of it).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments import family_ablation
from nesg import data, features, interventions, maps, paths, runs, sae
from nesg import selectivity as sel

COLUMNS = ["leak_ratio", "fire_frac_out", "waste"]


def summary(lk: pd.DataFrame) -> pd.DataFrame:
    """Median and interquartile range of the three leakage columns."""
    q = lk[COLUMNS].quantile([0.25, 0.5, 0.75]).T
    return pd.DataFrame({"pairs": len(lk), "q25": q[0.25], "median": q[0.5], "q75": q[0.75]})


def main(argv=None) -> None:
    args = family_ablation.parse_args(argv)
    out = runs.results_folder("selectivity")
    dev = data.load_development()
    families = data.families_of(data.load_pfam(args.pfam), dev.sha256)
    train, val = dev.split.eq("train").to_numpy(), dev.split.eq("validation").to_numpy()
    store = maps.MapStore(revision=args.map_revision)

    for L in args.layers:
        model = sae.load(L)
        stats = features.layer_stats(L, dev.sha256, store=store, sae=model, convention=args.normalisation,
                                     workers=args.workers)
        layer = interventions.prepare(stats, model, dev, C=args.probe_c, base=args.base)
        fmaps, _, _, chosen = family_ablation.select(args, stats, families, train, val,
                                                     np.random.default_rng([args.seed, L, 0]))
        saved = paths.RESULTS / "family_ablation" / "selection.tsv"
        if saved.exists():
            before = pd.read_csv(saved, sep="\t")
            before = before[before.layer == L].set_index(["selection", "anchor_top"])
            now = pd.DataFrame(chosen).set_index(["selection", "anchor_top"])
            common = before.index.intersection(now.index)
            same = len(common) and (before.loc[common, ["pairs", "features"]] == now.loc[common, ["pairs", "features"]]).all().all()
            print(f"layer {L}: selections {'match' if same else 'DO NOT match'} family_ablation's saved selection.tsv")

        for name, fmap in fmaps.items():
            lk = sel.leakage(stats.S, layer.w_dec, families, fmap, rows=val)
            cp = sel.compare(layer.base, stats.S, layer.w_dec, families, fmap, rows=val)
            touched = val & np.array([any(f in fmap for f in fs) for fs in families])
            cp_hit = sel.compare(layer.base, stats.S, layer.w_dec, families, fmap, rows=touched)
            cp_hit["design"] = cp_hit.design + "_ablated"
            cp = pd.concat([cp, cp_hit], ignore_index=True).assign(proteins=[val.sum()] * 2 + [touched.sum()] * 2)
            lk.assign(layer=L).to_csv(out / f"leakage_{name}_layer{L:02d}.tsv", sep="\t", index=False)
            cp.assign(layer=L, selection=name).to_csv(out / f"compare_{name}_layer{L:02d}.tsv", sep="\t", index=False)
            print(f"\n== layer {L}, {name}: {len(fmap)} families, {lk.feature.nunique() if len(lk) else 0} features "
                  f"scored on {int(val.sum())} validation proteins")
            print(summary(lk).round(4).to_string())
            print(cp.round(4).to_string(index=False))

    runs.record(out, {"experiment": "selectivity_check", **vars(args), "rows": "validation"})
    print("\nwritten to", paths.rel(out))


if __name__ == "__main__":
    main()
