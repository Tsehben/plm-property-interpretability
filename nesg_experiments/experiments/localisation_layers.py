"""Layer sweep for ANY binary task: the NESG core figures 1-3, rebuilt for localisation (EX vs CY).

    python -m experiments.localisation_layers --table proteins.tsv --embeddings pooled.npz --out results/localisation_layers

Reads no NESG data. Inputs
    --table       TSV, one row per protein: id, sequence, label (0/1; 1 = EX), split
                  ("train" or "eval"), group (homology cluster), family (Pfam IDs,
                  ";"-separated, may be empty), optional unseen (0/1)
    --embeddings  .npz with ids (n,), layers (k,), embeddings (n, k, 1280): mean-pooled
                  ESM-2 vectors, one per layer, in any protein order

Per layer, on eval proteins, for "all eval" and the "unseen-family" subset:
    figure 1  probe AUROC (StandardScaler + L2 logistic, C by 5-fold grouped CV on
              train, the frozen grid)
    figure 2  property-probe MAE (ridge on the standardised vector, alpha by grouped
              CV), for the N-terminal tier of experiments/nterminal.py (h_max, h_len,
              n_charge, c_small) and log length
    figure 3  overall AUROC, Pfam-eligible subset, within-family pair AUROC
              (nesg.metrics.within_family_summary, the exact NESG definitions)
unseen: given by the table's `unseen` column if present, otherwise an eval protein
with at least one family, none of which occurs among training proteins.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments import localisation_residue as lr
from experiments import nterminal
from experiments import probe_directions as pdir
from nesg import metrics, plotting, probes

PROPERTIES = {"h_max": "N-terminal h_max (max KD, 9-window)", "h_len": "N-terminal h_len (hydrophobic run)",
              "n_charge": "N-terminal charge (first 5)", "c_small": "small residues after the h-region",
              "log_length": "Log sequence length"}


def load(table_path, emb_path):
    t = pd.read_csv(table_path, sep="\t", dtype={"id": str}, keep_default_na=False)
    t["label"] = t.label.astype(int)
    with np.load(emb_path) as z:
        ids, layers, E = z["ids"].astype(str), z["layers"].astype(int), z["embeddings"]
    pos = {s: i for i, s in enumerate(ids)}
    missing = [s for s in t.id if s not in pos]
    if missing:
        raise KeyError(f"{len(missing)} proteins lack embeddings, e.g. {missing[0]}")
    E = E[[pos[s] for s in t.id]].astype(np.float64)
    fams = [frozenset(f for f in str(s).split(";") if f) for s in t.get("family", [""] * len(t))]
    train, ev = t.split.eq("train").to_numpy(), t.split.eq("eval").to_numpy()
    if "unseen" in t:
        unseen = t.unseen.astype(int).astype(bool).to_numpy()
    else:
        seen = set().union(*[f for f, tr in zip(fams, train) if tr])
        unseen = np.array([bool(f) and not (f & seen) for f in fams])
    return t, layers, E, fams, train, ev, unseen & ev


def properties(t):
    rows = [nterminal.nterminal_features(s) for s in t.sequence]
    out = {k: np.array([r[k] for r in rows], float) for k in ("h_max", "h_len", "n_charge", "c_small")}
    out["log_length"] = np.log(t.sequence.str.len().to_numpy(float))
    return out


def layer_axis(ax, layers):
    ax.set_xticks(range(len(layers)), [str(L) for L in layers], fontsize=8)
    ax.set_xlabel("ESM-2 layer")
    return np.arange(len(layers))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--table", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layers", default="all", help="comma-separated, or all layers in the file")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    plotting.use_style()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t, layers, E, fams, train, ev, unseen = load(args.table, args.embeddings)
    use = list(layers) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    col = {L: int(np.flatnonzero(layers == L)[0]) for L in use}
    y = t.label.to_numpy()
    folds = lr.group_folds(t.group.to_numpy()[train], seed=args.seed)
    props = properties(t)
    pairs = metrics.within_family_pairs(y, fams)
    pops = {"All eval proteins": ev, "Unseen-family eval subset": unseen}
    print(f"{len(t)} proteins: {train.sum()} train, {ev.sum()} eval ({unseen.sum()} unseen-family); "
          f"{len(pairs)} within-family label-discordant pairs overall; layers {use}", flush=True)

    auc_rows, mae_rows, within_rows = [], [], []
    for L in use:
        X = E[:, col[L]]
        Z = (X - X[train].mean(0)) / (X[train].std(0) + 1e-8)
        probe, C, cv = probes.fit_probe_cv(Z[train], y[train], folds)
        s = np.full(len(t), np.nan)
        s[ev] = probe.decision_function(Z[ev])
        auc_rows.append({"layer": L, "C": C, "cv_auroc": cv, "all_eval": metrics.auroc(y[ev], s[ev]),
                         "unseen_families": metrics.auroc(y[unseen], s[unseen])})
        for name, mask in pops.items():
            within_rows.append({"population": name, "layer": L,
                                **metrics.within_family_summary(y, np.nan_to_num(s), pairs, mask)})
        for k, v in props.items():
            ok = np.isfinite(v)
            tr, va, un = train & ok, ev & ok, unseen & ok
            alpha, _ = pdir.ridge_cv(Z[tr], v[tr], lr.group_folds(t.group.to_numpy()[tr], seed=args.seed))
            A = pdir.ridge_operator(Z[tr], alpha)
            w = A @ (v[tr] - v[tr].mean())
            pred = (Z - Z[tr].mean(0)) @ w + v[tr].mean()
            mae_rows.append({"layer": L, "target": k, "alpha": alpha, "eval_mae": float(np.abs(pred[va] - v[va]).mean()),
                             "unseen_family_mae": float(np.abs(pred[un] - v[un]).mean()) if un.any() else np.nan,
                             "eval_r2": float(1 - ((pred[va] - v[va]) ** 2).sum() / ((v[va] - v[va].mean()) ** 2).sum()),
                             "eval_n": int(va.sum()), "unseen_n": int(un.sum())})
        print(f"  layer {L}: C {C:g}, eval AUROC {auc_rows[-1]['all_eval']:.4f}", flush=True)
    auc, mae, within = map(pd.DataFrame, (auc_rows, mae_rows, within_rows))
    auc.to_csv(out / "01_auroc_by_layer.tsv", sep="\t", index=False)
    mae.to_csv(out / "02_property_mae.tsv", sep="\t", index=False)
    within.to_csv(out / "03_within_family_auroc.tsv", sep="\t", index=False)

    # figure 1
    fig, ax = plt.subplots(figsize=(9, 4.7))
    x = layer_axis(ax, use)
    ax.plot(x, auc.all_eval, "o-", color=plotting.BLUE, label=f"All eval proteins (n={int(ev.sum())})")
    ax.plot(x, auc.unseen_families, "s--", color=plotting.ORANGE, label=f"Unseen Pfam families only (n={int(unseen.sum())})")
    ax.axhline(0.5, color="#999", lw=0.8, ls=":")
    ax.set(title="Probe performance by layer (eval split)", ylabel="Eval AUROC", ylim=(0.45, 1.0))
    ax.legend()
    plotting.save(fig, out, "01_auroc_by_layer")
    plt.close(fig)

    # figure 2
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.3))
    for ax, (k, title) in zip(axes.flat, PROPERTIES.items()):
        part = mae[mae.target == k].sort_values("layer")
        x = layer_axis(ax, use)
        ax.plot(x, part.eval_mae, "o-", color=plotting.BLUE, label=f"All eval (n={part.eval_n.iloc[0]})")
        ax.plot(x, part.unseen_family_mae, "s--", color=plotting.ORANGE, label=f"Unseen families (n={part.unseen_n.iloc[0]})")
        ax.set(title=title, ylabel="Eval MAE")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle("N-terminal property probes on the eval split (lower MAE is better)", fontsize=14)
    fig.tight_layout()
    plotting.save(fig, out, "02_property_mae")
    plt.close(fig)

    # figure 3
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
    for ax, (name, mask) in zip(axes, pops.items()):
        part = within[within.population == name]
        x = layer_axis(ax, use)
        ax.plot(x, part.overall, "o--", color=plotting.GREY, label="Overall AUROC")
        ax.plot(x, part.eligible, "s:", color=plotting.ORANGE, label="Pfam-eligible subset")
        ax.plot(x, part.within, "o-", color=plotting.BLUE, label="Within-family AUROC")
        ax.axhline(0.5, color="#999", lw=0.8, ls=":")
        fam_rows = [(f, lab) for f_set, lab, m in zip(fams, y, mask) if m for f in f_set]
        n_mixed = int(pd.DataFrame(fam_rows, columns=["f", "l"]).groupby("f").l.nunique().eq(2).sum()) if fam_rows else 0
        row = part.iloc[0]
        ax.set(title=f"{name} (n={row.n_proteins})", ylim=(0.35, 1.0))
        ax.text(0.5, -0.22, f"{n_mixed} mixed-label families · {row.n_eligible} eligible proteins · {row.n_pairs} unique pairs",
                transform=ax.transAxes, ha="center", fontsize=9.5)
    axes[0].set_ylabel("Eval AUROC")
    axes[0].legend(loc="upper left", ncol=3, bbox_to_anchor=(0.45, 1.2))
    fig.suptitle("Within-family discrimination by layer (eval split)", fontsize=14, y=1.08)
    plotting.save(fig, out, "03_within_family_auroc")
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("\n1. AUROC by layer"); print(auc.round(4).to_string(index=False))
    print("\n2. property MAE / R^2 by layer")
    print(mae.pivot(index="layer", columns="target", values="eval_r2").round(3).to_string())
    print("\n3. within-family"); print(within.round(4).to_string(index=False))
    (out / "run.json").write_text(json.dumps({"experiment": "localisation_layers", **vars(args), "layers": [int(L) for L in use],
                                              "n_train": int(train.sum()), "n_eval": int(ev.sum()),
                                              "n_unseen": int(unseen.sum()), "n_pairs": int(len(pairs))}, indent=2))
    print("written to", out)


if __name__ == "__main__":
    main()
