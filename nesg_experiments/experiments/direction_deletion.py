"""Can deleting a few directions take solubility out of ESM's embedding, and are they the property directions?

    python -m experiments.direction_deletion            (from nesg_experiments/; CPU, a few minutes)

Mean-pooled ESM-2 embeddings, standardised on the training proteins (the space
of experiments.probe_directions). Directions come from training proteins;
everything is read out on validation proteins. No test proteins.

Two families of directions, each the SVD of a stack of unit candidate directions:

    solubility  candidates: for every Pfam family with at least --min-each
                soluble and insoluble training members, mean(soluble) -
                mean(insoluble) inside that family (family cannot explain it);
                plus the overall difference of means and the solubility probe.
    property    the five property probes (ridge, CV alpha): hydrophobicity,
                AGGRESCAN, APR fraction, signed charge, log length.

Deleting k directions = projecting every embedding onto the space orthogonal
to them. Control: k random orthonormal directions (--n-random draws).

Two readouts of solubility AUROC after each deletion:
    existing probe   the probe trained before deletion, applied to the edited
                     embeddings: does the current readout go through these directions?
    retrained probe  a probe refit on the edited training embeddings (C re-chosen
                     on the frozen folds): is the information gone, or readable elsewhere?
Plus within-family pair AUROC (retrained) and property R^2 after deletion
(ridge refit at the original alpha), and how much the top solubility
directions overlap the property directions (cosines of principal angles).

Bars: nothing / top-k solubility / top-k property / k random, k = --k (2).
Sweep: k = 1..--max-k for solubility and random directions, 1..5 for property.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments import pfam_probe
from experiments import probe_directions as pdir
from experiments.property_erasure import orthonormal_rows, project_out, random_orthonormal
from nesg import data, metrics, paths, plotting, probes, runs

PROPERTIES = pdir.PROPERTIES
CONDITIONS = ["nothing", "solubility", "property", "random"]
LABELS = {"nothing": "nothing deleted", "solubility": "top-{k} solubility directions",
          "property": "top-{k} property directions", "random": "{k} random directions (control)"}
COLORS = {"nothing": "#4a4f57", "solubility": plotting.ORANGE, "property": "#2a9d8f", "random": "#bfc4ca"}


# ------------------------------------------------------------------ directions
def solubility_candidates(Z, y, families, min_each=2):
    """Unit candidate solubility directions: within-family differences of means, overall difference.

    Z, y, families: training rows only. Returns (candidates, number of families used).
    """
    members = {}
    for i, fs in enumerate(families):
        for f in fs:
            members.setdefault(f, []).append(i)
    out = []
    for rows in members.values():
        rows = np.asarray(rows)
        pos, neg = rows[y[rows] == 1], rows[y[rows] == 0]
        if len(pos) >= min_each and len(neg) >= min_each:
            out.append(pdir.unit(Z[pos].mean(0) - Z[neg].mean(0)))
    used = len(out)
    out.append(pdir.unit(Z[y == 1].mean(0) - Z[y == 0].mean(0)))
    return np.stack(out), used


def overlap(A, B):
    """Cosines of the principal angles between the row spaces of orthonormal A and B (largest first)."""
    return np.linalg.svd(A @ B.T, compute_uv=False)


# ------------------------------------------------------------------ readouts
def readout(fit, V, pairs, alphas=None):
    """Existing and retrained solubility AUROC (and optionally property R^2) after deleting rows of V."""
    Et, Ev = project_out(fit["Z_train"], V), project_out(fit["Z_val"], V)
    row = {"existing_auroc": float(roc_auc_score(fit["y_val"], Ev @ fit["w_sol"]))}
    with threadpool_limits(1):
        _, C, _ = probes.fit_probe_cv(Et, fit["y_train"], fit["folds"])
        w = pdir.logistic(Et, fit["y_train"], C)
    scores = Ev @ w
    row.update(retrained_auroc=float(roc_auc_score(fit["y_val"], scores)), retrained_C=C,
               retrained_pair_auroc=metrics.pair_auroc(scores, pairs))
    if alphas:
        for k, name in enumerate(PROPERTIES):
            ok_t, ok_v = fit["finite"], np.isfinite(fit["values_val"][:, k])
            yv = fit["values_train"][ok_t, k]
            wp = pdir.ridge_operator(Et[ok_t], alphas[name]) @ (yv - yv.mean())
            pred = (Ev[ok_v] - Et[ok_t].mean(0)) @ wp + yv.mean()
            truth = fit["values_val"][ok_v, k]
            row[f"r2_{name}"] = float(1 - ((truth - pred) ** 2).sum() / ((truth - truth.mean()) ** 2).sum())
    return row


def run_layer(dev, families, layer, args):
    fit = pdir.fit_layer(dev, None, [], layer, args.jobs)
    train, val = dev.split.eq("train").to_numpy(), dev.split.eq("validation").to_numpy()
    fam_train = [f for f, t in zip(families, train) if t]
    fam_val = [f for f, v in zip(families, val) if v]
    pairs = metrics.within_family_pairs(fit["y_val"], fam_val)
    alphas = {p: fit["props"][p]["alpha"] for p in PROPERTIES}

    candidates, n_families = solubility_candidates(fit["Z_train"], fit["y_train"], fam_train, args.min_each)
    candidates = np.vstack([candidates, pdir.unit(fit["w_sol"])])
    V_sol, s_sol = orthonormal_rows(candidates)
    V_prop, s_prop = orthonormal_rows(np.stack([pdir.unit(fit["props"][p]["w"]) for p in PROPERTIES]))
    rng = np.random.default_rng([args.seed, layer])
    d = fit["Z_train"].shape[1]

    tasks = [("bars", "nothing", 0, 0, np.zeros((0, d)), True),
             ("bars", "solubility", args.k, 0, V_sol[:args.k], True),
             ("bars", "property", args.k, 0, V_prop[:args.k], True)]
    tasks += [("bars", "random", args.k, i, random_orthonormal(d, args.k, rng), i == 0) for i in range(args.n_random)]
    for k in range(1, args.max_k + 1):
        tasks.append(("sweep", "solubility", k, 0, V_sol[:k], k in (1, 2, 3, 5, 10, args.max_k)))
        if k in args.sweep_random_ks:
            tasks += [("sweep", "random", k, i, random_orthonormal(d, k, rng), False) for i in range(args.n_sweep_random)]
    for k in range(1, len(PROPERTIES) + 1):
        tasks.append(("sweep", "property", k, 0, V_prop[:k], True))

    def one(part, condition, k, draw, V, with_properties):
        return {"layer": layer, "part": part, "condition": condition, "k": k, "draw": draw,
                **readout(fit, V, pairs, alphas if with_properties else None)}
    rows = Parallel(n_jobs=args.jobs)(delayed(one)(*t) for t in tasks)

    angles = overlap(V_sol[:args.k], V_prop)
    share = s_sol ** 2 / (s_sol ** 2).sum()
    info = {"layer": layer, "families_used": n_families, "candidates": len(candidates),
            "solubility_share_1": float(share[0]), "solubility_share_2": float(share[1]),
            "solubility_share_top10": float(share[:10].sum()),
            **{f"overlap_cos_{i + 1}": float(a) for i, a in enumerate(angles)},
            "probe_in_sol_top_k": float(np.linalg.norm(V_sol[:args.k] @ pdir.unit(fit["w_sol"]))),
            "probe_in_property_span": float(np.linalg.norm(V_prop @ pdir.unit(fit["w_sol"]))),
            **{f"loading_dir{j + 1}_{p}": float(V_prop[j] @ pdir.unit(fit["props"][p]["w"]))
               for j in range(2) for p in PROPERTIES}}
    return pd.DataFrame(rows), info


# ------------------------------------------------------------------ figures
def bar_figure(bars, info, layer, k, out):
    b = bars[bars.layer == layer]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    groups = [("existing_auroc", "Existing probe\n(trained before deletion)"),
              ("retrained_auroc", "Retrained probe\n(refit after deletion)")]
    width = 0.2
    for g, (column, _) in enumerate(groups):
        for c, condition in enumerate(CONDITIONS):
            values = b[b.condition == condition][column]
            x = g + (c - 1.5) * width
            v = values.mean()
            ax.bar(x, v, width * 0.92, color=COLORS[condition], label=LABELS[condition].format(k=k) if g == 0 else None)
            if condition == "random":
                ax.errorbar(x, v, yerr=[[v - values.quantile(0.025)], [values.quantile(0.975) - v]],
                            fmt="none", ecolor="#555555", capsize=3, lw=1)
            ax.text(x, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=9,
                    fontweight="bold" if condition in ("solubility", "property") else "normal")
    plotting.chance_line(ax)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[1] for g in groups])
    ax.set(ylim=(0.4, 0.92), ylabel="Solubility AUROC (validation)",
           title=f"Which directions carry solubility? ESM-2 layer {layer}, delete {k} directions")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.17), title="What we delete from every embedding")
    i = info.set_index("layer").loc[layer]
    fig.text(0.01, -0.2, f"Solubility directions: SVD of {int(i.candidates)} candidates ({int(i.families_used)} within-family "
             f"soluble-minus-insoluble differences, the overall difference, the probe). Property directions: SVD of the five "
             f"property probes.\nTop-{k} solubility vs property directions: principal-angle cosines "
             f"{i.overlap_cos_1:.2f}, {i.overlap_cos_2:.2f}. Random: mean and 95% of the draws.", fontsize=7.5, color="#555555")
    fig.tight_layout()
    plotting.save(fig, out, f"bars_layer{layer:02d}")
    plt.close(fig)


def sweep_figure(sweep, layer, out):
    s = sweep[sweep.layer == layer]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    for ax, column, title in [(axes[0], "existing_auroc", "Existing probe"), (axes[1], "retrained_auroc", "Retrained probe")]:
        r = s[s.condition == "random"].groupby("k")[column]
        ks = np.array(sorted(r.groups))
        ax.fill_between(ks, r.quantile(0.025).loc[ks], r.quantile(0.975).loc[ks], color=COLORS["random"], alpha=0.6,
                        label="random, 95%")
        for condition in ("solubility", "property"):
            q = s[s.condition == condition].sort_values("k")
            ax.plot(q.k, q[column], "o-", color=COLORS[condition], label=f"top-k {condition} directions")
        plotting.chance_line(ax)
        ax.set(title=f"{title}, layer {layer}", xlabel="directions deleted (k)", ylim=(0.4, 0.9))
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Solubility AUROC (validation)")
    fig.tight_layout()
    plotting.save(fig, out, f"sweep_layer{layer:02d}")
    plt.close(fig)


def layers_figure(bars, layers, k, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
    for ax, column, title in [(axes[0], "existing_auroc", "Existing probe"), (axes[1], "retrained_auroc", "Retrained probe")]:
        x = plotting.layer_axis(ax, layers)
        for condition in CONDITIONS:
            m = bars[bars.condition == condition].groupby("layer")[column].mean().reindex(layers)
            ax.plot(x, m, "o-", color=COLORS[condition], label=LABELS[condition].format(k=k))
        plotting.chance_line(ax)
        ax.set(title=f"{title}: solubility AUROC after deleting {k} directions", ylim=(0.4, 0.9))
    axes[0].set_ylabel("Solubility AUROC (validation)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    plotting.save(fig, out, "bars_by_layer")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layers", default="all")
    p.add_argument("--k", type=int, default=2, help="directions deleted for the bar plot")
    p.add_argument("--max-k", type=int, default=20, help="largest k in the solubility sweep")
    p.add_argument("--n-random", type=int, default=30, help="random draws for the bars")
    p.add_argument("--n-sweep-random", type=int, default=10, help="random draws per k in the sweep")
    p.add_argument("--sweep-random-ks", default="1,2,3,5,10,20", help="k values at which the sweep draws random directions")
    p.add_argument("--min-each", type=int, default=2, help="soluble and insoluble training members a family needs")
    p.add_argument("--seed", type=int, default=1031)
    p.add_argument("--jobs", type=int, default=pfam_probe._available_cpus())
    args = p.parse_args(argv)
    args.sweep_random_ks = {int(x) for x in args.sweep_random_ks.split(",")}
    layers = list(paths.LAYERS) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    plotting.use_style()
    out = runs.results_folder("direction_deletion")

    dev = data.load_development()
    families = data.families_of(data.load_pfam("raw"), dev.sha256)
    tables, infos = [], []
    for L in layers:
        t, info = run_layer(dev, families, L, args)
        tables.append(t)
        infos.append(info)
        print(f"layer {L}: done", flush=True)
    table, info = pd.concat(tables, ignore_index=True), pd.DataFrame(infos)
    bars, sweep = table[table.part == "bars"], table[table.part == "sweep"]
    bars.to_csv(out / "bars.tsv", sep="\t", index=False)
    sweep.to_csv(out / "sweep.tsv", sep="\t", index=False)
    info.to_csv(out / "directions.tsv", sep="\t", index=False)
    for L in layers:
        bar_figure(bars, info, L, args.k, out)
        sweep_figure(sweep, L, out)
    layers_figure(bars, layers, args.k, out)

    pd.set_option("display.width", 250)
    summary = bars.groupby(["layer", "condition"])[["existing_auroc", "retrained_auroc", "retrained_pair_auroc"]].mean()
    rnd = bars[bars.condition == "random"].groupby("layer")
    print(f"\n1. solubility AUROC after deleting {args.k} directions (random: mean of {args.n_random})")
    print(summary.unstack("condition").round(3).to_string())
    for column in ("existing_auroc", "retrained_auroc"):
        q = rnd[column]
        print(f"   random 95%, {column}:", {L: (round(a, 3), round(b, 3)) for L, a, b in
                                            zip(q.quantile(0.025).index, q.quantile(0.025), q.quantile(0.975))})
    r2 = [f"r2_{q}" for q in PROPERTIES]
    print("\n2. property R² after deletion (draw 0)")
    print(bars[bars.draw == 0][["layer", "condition"] + r2].round(3).to_string(index=False))
    print("\n3. directions: candidates, SVD concentration, overlap with property directions")
    print(info[["layer", "families_used", "candidates", "solubility_share_1", "solubility_share_2", "solubility_share_top10",
                "overlap_cos_1", "overlap_cos_2", "probe_in_sol_top_k", "probe_in_property_span"]].round(3).to_string(index=False))
    print("\n   property direction loadings (cosine of each property probe with SVD direction 1 and 2)")
    print(info[["layer"] + [c for c in info.columns if c.startswith("loading_")]].round(2).to_string(index=False))
    sw = sweep.groupby(["layer", "condition", "k"]).retrained_auroc.mean().unstack("k")
    print("\n4. sweep: retrained AUROC by k (random: mean)")
    print(sw[[c for c in sorted({1, 2, 3, 5, 10, args.max_k}) if c in sw.columns]].round(3).to_string())
    runs.record(out, {"experiment": "direction_deletion", **vars(args), "layers": layers,
                      "fit_split": "train", "readout_split": "validation"})
    print("\nwritten to", paths.rel(out))


if __name__ == "__main__":
    main()
