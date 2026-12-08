# Handover 2: layer-by-layer figures for localisation (EX vs CY)

Branch `NESG-analysis`, folder `nesg_experiments/`. Companion to `HANDOVER_LOCALISATION.md`.

This rebuilds the solubility track's layer figures for your task, so the two can sit
side by side on the slides:

| figure | solubility version | localisation version |
|---|---|---|
| 1 | probe AUROC by layer, all test vs unseen families | the same, on your eval split |
| 2 | property-probe MAE by layer (KD, charge, length, AGGRESCAN, APR) | MAE for your N-terminal tier from `nterminal.py`: `h_max`, `h_len`, `n_charge`, `c_small`, plus log length |
| 3 | overall / Pfam-eligible / within-family AUROC by layer, all vs unseen families | the same definitions (`nesg.metrics.within_family_summary`) |

It needs **pooled embeddings only, no per-residue maps.** You already have these for your
33-layer sweep. It runs on a laptop in a few minutes.

## Inputs

**`--table`**: the same TSV as handover 1: `id, sequence, label (1 = EX), split (train = P1+P2, eval = P4), group, family`. No P0.
- **Optional `unseen` column (0/1):** add it to use your own novelty labels (seen/unseen vs P1+P2+P3).
- **Without it:** an eval protein counts as unseen if it has families and none of them appear among the training proteins.

**`--embeddings`**: an `.npz` with three arrays:
- `ids`: shape (n,);
- `layers`: e.g. `1..33`;
- `embeddings`: shape (n, n_layers, 1280), the mean-pooled vectors your probes use.

## Command

```bash
python -m experiments.localisation_layers --table deeploc_ex_cy.tsv --embeddings pooled_all_layers.npz --out results/localisation_layers
```

Add `--layers 4,8,12,16,20,24,28,32,33` to match the solubility figures' x-axis exactly.

## What it does at each layer

- **Probe:** StandardScaler + L2 logistic. C is chosen by 5-fold grouped CV on train over the frozen grid, as in your report.
- **Property probes:** ridge on the standardised vector, alpha by grouped CV. Reports MAE and R² on eval, all and unseen-family.
- **Within-family:** overall AUROC, Pfam-eligible subset AUROC, and within-family pair AUROC.

## Outputs

- `01_auroc_by_layer.{tsv,png}`
- `02_property_mae.{tsv,png}`
- `03_within_family_auroc.{tsv,png}`
- `run.json`

## Caveats to keep on the slide

- **This is the development split (P4), not a held-out test set.** The figure titles say "eval".
- **Pfam labels differ:** your Pfam IDs are UniProt cross-references without clan resolution. Within-family counts will differ from the solubility figure for that reason too.
- **The ceiling:** with AUROC near 0.99, figures 1 and 3 can be flat at the top. Figure 2 doesn't depend on the probe's accuracy, so it's the most informative of the three here. It shows where in the network the N-terminal signal becomes readable.
