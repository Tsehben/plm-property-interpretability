"""Build the per-protein SAE statistics cache for one or more layers, and nothing else.

    python -m experiments.build_stats --layers 24        (from nesg_experiments/)

Every SAE experiment reads these caches; building one streams about 3,000
activation maps (7 to 15 minutes per layer, needs the Hugging Face token). A
layer already cached is skipped. Writes no results, so one job per layer can
run at the same time.
"""

from __future__ import annotations

import argparse

from nesg import data, features, maps, paths, sae


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layers", required=True, help="comma-separated ESM-2 layers, or 'all'")
    p.add_argument("--normalisation", default="reference", choices=["reference", "biased"])
    p.add_argument("--workers", type=int, default=4,
                   help="parallel map downloads per job (Hugging Face rate-limits; jobs run side by side)")
    p.add_argument("--map-revision", default=paths.HF_DATASET_REVISION)
    args = p.parse_args(argv)
    layers = paths.LAYERS if args.layers == "all" else tuple(int(x) for x in args.layers.split(","))
    unknown = set(layers) - set(paths.LAYERS)
    if unknown:
        p.error(f"no InterProt SAE for layers {sorted(unknown)}; available: {paths.LAYERS}")
    sha256 = data.load_development().sha256
    store = maps.MapStore(revision=args.map_revision)
    for L in layers:
        stats = features.layer_stats(L, sha256, store=store, sae=sae.load(L), convention=args.normalisation,
                                     workers=args.workers)
        print(f"layer {L}: {stats.S.shape[0]} proteins x {stats.S.shape[1]} features -> "
              f"{paths.rel(features.cache_file(L, args.normalisation))}", flush=True)


if __name__ == "__main__":
    main()
