"""Does the solubility probe need the property directions? Erase them, refit, compare with random erasures.

    python -m experiments.property_erasure            (from nesg_experiments/; CPU, a few minutes)

Follows experiments.probe_directions, on the same standardised mean-pooled
embeddings (train fits everything; validation reads out; no test proteins).

Two ways to erase, each with its own control:

    probe_dirs  the five property probes (ridge, CV alpha), each scaled to unit
                length and stacked; their singular directions in order of
                strength. Remove the top k (k = 1..5) by orthogonal projection.
                Control: k random orthonormal directions (--n-random draws).
    leace       LEACE (Belrose et al. 2023): the least-squares edit after which
                NO linear predictor, at any regularisation, can recover the
                properties from the training embeddings better than a constant.
                Two concept sets: the hydrophobicity / AGGRESCAN / APR group
                (rank 3) and all five properties (rank 5).
                Control: LEACE on the same properties shuffled across proteins
                (same rank, no property information).

Why both. Projecting out a probe direction removes that direction, not the
property: a refit probe can often read the property again from what is left
(as family survived the SAE ablation). LEACE removes all linearly available
information about the property, so it is the stronger test; probe_dirs is the
version the plan asked for.

Read in this order (every probe is REFIT on the erased training embeddings):
 1. property R^2 after erasure (ridge at the original CV alpha): was the
    property actually removed?
 2. solubility validation AUROC against the control's distribution
    (C re-chosen on the frozen folds after every erasure).
 3. within-family pair AUROC on validation (raw Pfam memberships): pairs
    that share a family, so family cannot explain them.
Point 2 means little where point 1 shows the property is still readable.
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
from nesg import data, metrics, paths, plotting, probes, runs

PROPERTIES = pdir.PROPERTIES
GROUPS = {"hydrophobic group (3)": ["hydrophobicity", "aggregation_Na4vSS", "apr_fraction"],
          "all five (5)": PROPERTIES}


# ------------------------------------------------------------------ erasers
def orthonormal_rows(W):
    """Right singular vectors of W, strongest first (rows, orthonormal)."""
    _, s, Vt = np.linalg.svd(W, full_matrices=False)
    return Vt, s


def project_out(Z, V):
    """Remove the span of the orthonormal rows of V from every row of Z."""
    return Z - (Z @ V.T) @ V if len(V) else Z


def random_orthonormal(d, k, rng):
    Q, _ = np.linalg.qr(rng.normal(size=(d, k)))
    return Q.T


def leace_fit(X, Y, eps=1e-3):
    """LEACE eraser for targets Y (n x m) on rows X (n x d). Returns a function x -> erased x.

    Whiten with the regularised covariance, project out the whitened
    cross-covariance directions, un-whiten (Belrose et al. 2023, Theorem 4.3).
    """
    mu = X.mean(0)
    Xc, Yc = X - mu, Y - Y.mean(0)
    sigma = Xc.T @ Xc / len(X)
    vals, vecs = np.linalg.eigh(sigma)
    vals = np.clip(vals, 0, None) + eps * vals.max()
    W = (vecs / np.sqrt(vals)) @ vecs.T              # Sigma^-1/2
    W_inv = (vecs * np.sqrt(vals)) @ vecs.T          # Sigma^1/2
    U, _ = np.linalg.qr(W @ (Xc.T @ Yc / len(X)))   # orthonormal basis of the whitened cross-covariance
    P = U @ U.T
    M = W_inv @ P @ W
    return lambda Z: Z - (Z - mu) @ M.T


# ------------------------------------------------------------------ readouts
def readouts(Zt, Zv, fit, alphas, pairs, with_properties=True):
    """Refit solubility (CV C) and, optionally, each property (fixed alpha) on erased data."""
    with threadpool_limits(1):
        _, C, _ = probes.fit_probe_cv(Zt, fit["y_train"], fit["folds"])
        w = pdir.logistic(Zt, fit["y_train"], C)
    scores = Zv @ w
    row = {"C": C, "solubility_auroc": float(roc_auc_score(fit["y_val"], scores)),
           "pair_auroc": metrics.pair_auroc(scores, pairs)}
    if with_properties:
        for k, name in enumerate(PROPERTIES):
            ok_t, ok_v = fit["finite"], np.isfinite(fit["values_val"][:, k])
            y = fit["values_train"][ok_t, k]
            wp = pdir.ridge_operator(Zt[ok_t], alphas[name]) @ (y - y.mean())
            pred = (Zv[ok_v] - Zt[ok_t].mean(0)) @ wp + y.mean()
            truth = fit["values_val"][ok_v, k]
            row[f"r2_{name}"] = float(1 - ((truth - pred) ** 2).sum() / ((truth - truth.mean()) ** 2).sum())
    return row


def run_layer(dev, families_val, layer, args):
    fit = pdir.fit_layer(dev, None, [], layer, args.jobs)
    Zt, Zv = fit["Z_train"], fit["Z_val"]
    alphas = {p: fit["props"][p]["alpha"] for p in PROPERTIES}
    pairs = metrics.within_family_pairs(fit["y_val"], families_val)
    V, s = orthonormal_rows(np.stack([pdir.unit(fit["props"][p]["w"]) for p in PROPERTIES]))
    values = fit["values_train"]
    rng = np.random.default_rng([args.seed, layer])
    rows = [{"layer": layer, "method": "none", "erased": "nothing", "k": 0, "draw": 0,
             **readouts(Zt, Zv, fit, alphas, pairs)}]

    tasks = []
    for k in range(1, len(PROPERTIES) + 1):
        tasks.append(({"method": "probe_dirs", "erased": f"top {k} property directions", "k": k, "draw": 0},
                      ("project", V[:k]), True))
        for d in range(args.n_random):
            tasks.append(({"method": "probe_dirs_random", "erased": f"{k} random directions", "k": k, "draw": d},
                          ("project", random_orthonormal(Zt.shape[1], k, rng)), d == 0))
    finite = fit["finite"]
    for label, names in GROUPS.items():
        cols = [PROPERTIES.index(n) for n in names]
        Y = values[finite][:, cols]
        tasks.append(({"method": "leace", "erased": label, "k": len(cols), "draw": 0},
                      ("leace", Y), True))
        for d in range(args.n_shuffled):
            tasks.append(({"method": "leace_shuffled", "erased": label, "k": len(cols), "draw": d},
                          ("leace", Y[rng.permutation(len(Y))]), d == 0))

    def one(meta, how, with_properties):
        kind, arg = how
        if kind == "project":
            Et, Ev = project_out(Zt, arg), project_out(Zv, arg)
        else:
            erase = leace_fit(Zt[finite], arg)
            Et, Ev = erase(Zt), erase(Zv)
        return {"layer": layer, **meta, **readouts(Et, Ev, fit, alphas, pairs, with_properties)}

    rows += Parallel(n_jobs=args.jobs)(delayed(one)(*t) for t in tasks)
    table = pd.DataFrame(rows)
    table.attrs["sigma"] = s
    return table


# ------------------------------------------------------------------ summary
def summarise(table):
    """One row per (layer, erasure): real value, control mean and 95% range, and the drop beyond the control."""
    base = table[table.method == "none"].set_index("layer")
    out = []
    for (layer, method, erased, k), g in table[table.method.isin(["probe_dirs", "leace"])].groupby(
            ["layer", "method", "erased", "k"]):
        control = table[(table.layer == layer) & (table.k == k) &
                        (table.method == ("probe_dirs_random" if method == "probe_dirs" else "leace_shuffled")) &
                        ((table.erased == erased) if method == "leace" else True)]
        r = g.iloc[0]
        row = {"layer": layer, "method": method, "erased": erased, "k": k,
               "solubility_auroc_before": base.loc[layer, "solubility_auroc"],
               "solubility_auroc": r.solubility_auroc,
               "control_mean": control.solubility_auroc.mean(),
               "control_low": control.solubility_auroc.quantile(0.025),
               "control_high": control.solubility_auroc.quantile(0.975),
               "drop": base.loc[layer, "solubility_auroc"] - r.solubility_auroc,
               "drop_beyond_control": control.solubility_auroc.mean() - r.solubility_auroc,
               "below_every_control": bool(r.solubility_auroc < control.solubility_auroc.min()),
               "pair_auroc_before": base.loc[layer, "pair_auroc"], "pair_auroc": r.pair_auroc,
               "pair_control_mean": control.pair_auroc.mean()}
        for p in PROPERTIES:
            row[f"r2_{p}_before"] = base.loc[layer, f"r2_{p}"]
            row[f"r2_{p}"] = r[f"r2_{p}"]
        out.append(row)
    return pd.DataFrame(out)


def figures(table, summary, out):
    layers = sorted(table.layer.unique())
    colors = dict(zip(PROPERTIES, [plotting.BLUE, plotting.ORANGE, "#2a9d8f", "#c0517a", plotting.GREY]))
    for L in layers:
        t, s = table[table.layer == L], summary[summary.layer == L]
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
        pd_ = s[s.method == "probe_dirs"].sort_values("k")
        for name in PROPERTIES:
            axes[0].plot([0, *pd_.k], [pd_[f"r2_{name}_before"].iloc[0], *pd_[f"r2_{name}"]], "o-",
                         color=colors[name], label=paths.PROPERTY_LABELS.get(name, name))
        axes[0].axhline(0, color="#888888", lw=1, ls=":")
        axes[0].set(title=f"1. Property R² after removing top-k property directions\n(probes refit; layer {L})",
                    xlabel="directions removed (k)", ylabel="validation R²", ylim=(-0.1, 1.02))
        axes[0].legend(fontsize=7.5)
        rnd = t[t.method == "probe_dirs_random"].groupby("k").solubility_auroc
        ks = sorted(rnd.groups)
        axes[1].fill_between(ks, rnd.quantile(0.025), rnd.quantile(0.975), color=plotting.LIGHT, alpha=0.6,
                             label="k random directions, 95%")
        axes[1].plot(ks, rnd.mean(), "--", color=plotting.GREY)
        axes[1].plot(pd_.k, pd_.solubility_auroc, "o-", color=plotting.BLUE, label="top-k property directions")
        axes[1].axhline(pd_.solubility_auroc_before.iloc[0], color=plotting.GREY, lw=1, label="nothing removed")
        axes[1].set(title="2. Solubility AUROC after removal (probe refit)", xlabel="directions removed (k)",
                    ylabel="validation AUROC")
        axes[1].legend(fontsize=7.5)
        le = s[s.method == "leace"]
        x = np.arange(len(le))
        axes[2].bar(x - 0.2, le.solubility_auroc, 0.38, color=plotting.ORANGE, label="LEACE on the properties")
        axes[2].bar(x + 0.2, le.control_mean, 0.38, color=plotting.LIGHT, label="LEACE on shuffled properties")
        axes[2].errorbar(x + 0.2, le.control_mean, yerr=[le.control_mean - le.control_low, le.control_high - le.control_mean],
                         fmt="none", ecolor="#555555", capsize=3)
        axes[2].axhline(le.solubility_auroc_before.iloc[0], color=plotting.GREY, lw=1)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(le.erased)
        lo = min(le.solubility_auroc.min(), le.control_low.min()) - 0.05
        axes[2].set(ylim=(max(0.45, lo), max(le.solubility_auroc_before.iloc[0], le.control_high.max()) + 0.03),
                    title="3. Solubility AUROC after LEACE erasure", ylabel="validation AUROC")
        axes[2].legend(fontsize=7.5, loc="lower right")
        fig.tight_layout()
        plotting.save(fig, out, f"erasure_layer{L:02d}")
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    x = plotting.layer_axis(axes[0], layers)
    for label, style in [("hydrophobic group (3)", "o-"), ("all five (5)", "s-")]:
        le = summary[(summary.method == "leace") & (summary.erased == label)].set_index("layer").loc[layers]
        axes[0].plot(x, le.drop_beyond_control, style, color=plotting.ORANGE, label=f"LEACE, {label}")
    for k, style in [(3, "o--"), (5, "s--")]:
        pd_ = summary[(summary.method == "probe_dirs") & (summary.k == k)].set_index("layer").loc[layers]
        axes[0].plot(x, pd_.drop_beyond_control, style, color=plotting.BLUE, label=f"top {k} property directions")
    axes[0].axhline(0, color="#555555", lw=1)
    axes[0].set(title="Solubility AUROC lost beyond the matched control", ylabel="control mean − erased AUROC")
    axes[0].legend(fontsize=7.5)
    x = plotting.layer_axis(axes[1], layers)
    base = table[table.method == "none"].set_index("layer").loc[layers]
    axes[1].plot(x, base.solubility_auroc, "o-", color=plotting.GREY, label="nothing erased")
    le = summary[(summary.method == "leace") & (summary.erased == "all five (5)")].set_index("layer").loc[layers]
    axes[1].plot(x, le.solubility_auroc, "s-", color=plotting.ORANGE, label="LEACE, all five properties")
    axes[1].fill_between(x, le.control_low, le.control_high, color=plotting.LIGHT, alpha=0.6, label="LEACE on shuffled, 95%")
    axes[1].set(title="Solubility AUROC (validation, probe refit)", ylabel="AUROC")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    plotting.save(fig, out, "erasure_by_layer")
    plt.close(fig)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layers", default="all")
    p.add_argument("--n-random", type=int, default=20, help="random-direction erasures per k")
    p.add_argument("--n-shuffled", type=int, default=20, help="shuffled-property LEACE erasures per concept set")
    p.add_argument("--seed", type=int, default=1031)
    p.add_argument("--jobs", type=int, default=pfam_probe._available_cpus())
    args = p.parse_args(argv)
    layers = paths.LAYERS if args.layers == "all" else tuple(int(x) for x in args.layers.split(","))
    plotting.use_style()
    out = runs.results_folder("property_erasure")

    dev = data.load_development()
    val = dev.split.eq("validation").to_numpy()
    families_val = [f for f, v in zip(data.families_of(data.load_pfam("raw"), dev.sha256), val) if v]
    tables, spectra = [], []
    for L in layers:
        t = run_layer(dev, families_val, L, args)
        tables.append(t)
        spectra.append({"layer": L, **{f"sigma_{i + 1}": float(v) for i, v in enumerate(t.attrs["sigma"])}})
        print(f"layer {L}: done", flush=True)
    table = pd.concat(tables, ignore_index=True)
    summary = summarise(table)
    table.to_csv(out / "erasure_all.tsv", sep="\t", index=False)
    summary.to_csv(out / "erasure_summary.tsv", sep="\t", index=False)
    figures(table, summary, out)

    pd.set_option("display.width", 250)
    r2 = [f"r2_{q}" for q in PROPERTIES]
    print("\n1. property R² after erasure (validation; probes refit). 'none' = before")
    shown = table[table.method.isin(["none", "probe_dirs", "leace"]) & (table.draw == 0)]
    print(shown[["layer", "method", "erased"] + r2].round(3).to_string(index=False))
    print("\n2. solubility AUROC after erasure vs control (mean [95%])")
    print(summary.assign(control=[f"{m:.3f} [{lo:.3f},{hi:.3f}]" for m, lo, hi in
                                  zip(summary.control_mean, summary.control_low, summary.control_high)])
          [["layer", "method", "erased", "solubility_auroc_before", "solubility_auroc", "control",
            "drop_beyond_control", "below_every_control"]].round(3).to_string(index=False))
    print("\n3. within-family pair AUROC (validation)")
    print(summary[["layer", "method", "erased", "pair_auroc_before", "pair_auroc", "pair_control_mean"]].round(3).to_string(index=False))
    runs.record(out, {"experiment": "property_erasure", **vars(args), "layers": list(layers), "groups": GROUPS,
                      "fit_split": "train", "readout_split": "validation"})
    print("\nwritten to", paths.rel(out))


if __name__ == "__main__":
    main()
