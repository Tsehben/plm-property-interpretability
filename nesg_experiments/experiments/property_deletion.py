"""Delete the properties from ESM's embedding until they cannot be read, then ask what is left of solubility.

    python -m experiments.property_deletion            (from nesg_experiments/; CPU)

Same space as experiments.probe_directions and direction_deletion: mean-pooled
ESM-2 embeddings standardised on the training proteins; directions found on
training proteins; everything read out on validation proteins; no test.

Iterative deletion. Directions are found on four of the five training folds;
the fifth (homology-separated) checks the stopping rule. Each round: fit one
ridge probe per target (alpha fixed at the value cross-validation chose before
any deletion) on the edited embeddings of the four folds, orthonormalise the new
probe directions and project them out of every embedding. Stop when, for every
target, a probe trained on the four folds predicts the fifth with R^2 below
--stop-r2, or at --max-rounds (then reported as not fully deleted). Validation
proteins never decide when to stop, and solubility never does.

Conditions, each read out with the same probes:
    nothing          no deletion
    properties       the five properties deleted together
    properties_shuffled   control: the SAME procedure for the SAME number of
                     rounds, aimed at the five properties shuffled across
                     proteins (rows permuted jointly, so their correlations
                     are kept but the link to the proteins is gone). Same
                     number of directions, found the same way, so a similar
                     share of the embedding is removed; no property
                     information. --n-shuffled draws.
    charge           placebo: signed charge alone (a property ESM reads well
                     that barely relates to solubility here, r = -0.07),
                     deleted the same way, with its own shuffled control.
    solubility_top2  positive control: the top-2 solubility directions of
                     experiments.direction_deletion (shows deletion CAN hurt).

Readouts, in this order:
 1. property R^2 on validation after deletion (ridge refit): are they gone?
    And the share of the training embedding's variance removed.
 2. solubility AUROC on validation: the probe trained before deletion
    ("existing") and one refit on the edited embeddings ("retrained");
    retrained is the one that says whether the information is gone.
 3. within-family pair AUROC (retrained).
The answer is the retrained AUROC after deleting the properties, against the
spread of its shuffled control; the placebo says what deleting a real but
solubility-unrelated property costs.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments import direction_deletion as dd
from experiments import pfam_probe
from experiments import probe_directions as pdir
from experiments.property_erasure import orthonormal_rows, project_out
from nesg import data, metrics, paths, plotting, runs

PROPERTIES = pdir.PROPERTIES
COLORS = {"nothing": "#4a4f57", "properties": "#2a9d8f", "properties_shuffled": "#bfc4ca",
          "charge": "#c0517a", "charge_shuffled": "#e3cbd5", "solubility_top2": plotting.ORANGE}
LABELS = {"nothing": "nothing deleted", "properties": "all five properties deleted",
          "properties_shuffled": "control: same procedure on shuffled properties",
          "charge": "placebo: signed charge deleted", "charge_shuffled": "control for the placebo",
          "solubility_top2": "positive control: top-2 solubility directions"}


# ------------------------------------------------------------------ deletion
def cv_r2(Z, y, folds, alpha):
    scores = []
    for f in np.unique(folds):
        held = folds == f
        w = pdir.ridge_operator(Z[~held], alpha) @ (y[~held] - y[~held].mean())
        pred = (Z[held] - Z[~held].mean(0)) @ w + y[~held].mean()
        scores.append(1 - ((y[held] - pred) ** 2).sum() / ((y[held] - y[held].mean()) ** 2).sum())
    return float(np.mean(scores))


def heldout_r2(Z_fit, y_fit, Z_check, y_check, alpha):
    """R^2 on the check proteins of a ridge probe trained on the fit proteins."""
    w = pdir.ridge_operator(Z_fit, alpha) @ (y_fit - y_fit.mean())
    pred = (Z_check - Z_fit.mean(0)) @ w + y_fit.mean()
    return float(1 - ((y_check - pred) ** 2).sum() / ((y_check - y_check.mean()) ** 2).sum())


def iterative_delete(Z, Y, alphas, check=None, stop_r2=0.05, max_rounds=100, rounds=None):
    """Directions to delete so that no ridge probe can read the columns of Y from Z.

    Z       training embeddings (rows with all targets present)
    Y       (n, m) targets
    check   boolean mask of rows held out for the stopping rule: directions are
            found on the other rows only, and the rule asks whether a probe
            trained on those rows can still predict the check rows. (Checking on
            the rows the directions came from would stop far too early: deleting
            in-sample probe directions removes in-sample fit, not the property.)
    rounds  run exactly this many rounds, no stopping rule (for controls)
    Returns (V: orthonormal rows deleted, rounds done, per-round max held-out R^2, stopped by rule).
    """
    fit_rows = np.ones(len(Z), bool) if check is None else ~check
    Zfit, Yfit = Z[fit_rows], Y[fit_rows]
    V = np.zeros((0, Z.shape[1]))
    history = []
    total = rounds if rounds is not None else max_rounds
    for r in range(total + 1):
        Zr = project_out(Zfit, V)
        if rounds is None:
            Zc = project_out(Z[check], V)
            worst = max(heldout_r2(Zr, Yfit[:, j], Zc, Y[check][:, j], alphas[j]) for j in range(Y.shape[1]))
            history.append(worst)
            if worst < stop_r2:
                return V, r, history, True
        if r == total:
            break
        new = np.stack([pdir.ridge_operator(Zr, alphas[j]) @ (Yfit[:, j] - Yfit[:, j].mean()) for j in range(Y.shape[1])])
        new = project_out(new, V)
        Q, R = np.linalg.qr(new.T)
        keep = np.abs(np.diag(R)) > 1e-8 * np.abs(R).max()
        V = np.vstack([V, Q[:, keep].T])
    return V, total, history, rounds is not None


def variance_removed(Z, V):
    return float(((Z @ V.T) ** 2).sum() / (Z ** 2).sum()) if len(V) else 0.0


# ------------------------------------------------------------------ one layer
def run_layer(dev, families, layer, args):
    fit = pdir.fit_layer(dev, None, [], layer, args.jobs)
    train, val = dev.split.eq("train").to_numpy(), dev.split.eq("validation").to_numpy()
    fam_train = [f for f, t in zip(families, train) if t]
    pairs = metrics.within_family_pairs(fit["y_val"], [f for f, v in zip(families, val) if v])
    alphas = {p: fit["props"][p]["alpha"] for p in PROPERTIES}
    finite = fit["finite"]
    Zf, Yall = fit["Z_train"][finite], fit["values_train"][finite]
    check = fit["folds"][finite] == 0          # one of the five training folds checks the stopping rule
    rng = np.random.default_rng([args.seed, layer])

    sets = {"properties": list(range(len(PROPERTIES))), "charge": [PROPERTIES.index("charge_proxy")]}
    deleted, info, history = {}, [], []
    for name, cols in sets.items():
        a = [alphas[PROPERTIES[j]] for j in cols]
        V, rounds, hist, stopped = iterative_delete(Zf, Yall[:, cols], a, check, args.stop_r2, args.max_rounds)
        deleted[name] = V
        history += [{"layer": layer, "deletion": name, "round": i, "max_cv_r2": h} for i, h in enumerate(hist)]
        info.append({"layer": layer, "deletion": name, "rounds": rounds, "directions": len(V), "stopped_by_rule": stopped})
        print(f"  layer {layer}, {name}: {rounds} rounds, {len(V)} directions, "
              f"{'stopped by rule' if stopped else 'NOT fully deleted (max rounds)'}", flush=True)

        def shuffled(seed, cols=cols, a=a, rounds=rounds):
            perm = np.random.default_rng(seed).permutation(len(Zf))
            return iterative_delete(Zf, Yall[perm][:, cols], a, check, rounds=rounds)[0]
        seeds = rng.integers(0, 2**31, args.n_shuffled)
        for i, V_s in enumerate(Parallel(n_jobs=args.jobs)(delayed(shuffled)(s) for s in seeds)):
            deleted[(f"{name}_shuffled", i)] = V_s

    candidates, _ = dd.solubility_candidates(fit["Z_train"], fit["y_train"], fam_train)
    V_sol, _ = orthonormal_rows(np.vstack([candidates, pdir.unit(fit["w_sol"])]))
    deleted["solubility_top2"] = V_sol[:2]
    deleted["nothing"] = np.zeros((0, fit["Z_train"].shape[1]))

    def one(key, V):
        condition, draw = key if isinstance(key, tuple) else (key, 0)
        return {"layer": layer, "condition": condition, "draw": draw, "directions": len(V),
                "variance_removed": variance_removed(fit["Z_train"], V),
                **dd.readout(fit, V, pairs, alphas)}
    rows = Parallel(n_jobs=args.jobs)(delayed(one)(k, V) for k, V in deleted.items())
    return pd.DataFrame(rows), pd.DataFrame(info), pd.DataFrame(history)


# ------------------------------------------------------------------ figures
ORDER = ["nothing", "properties", "properties_shuffled", "charge", "charge_shuffled", "solubility_top2"]


def bar_figure(table, layer, out):
    t = table[table.layer == layer]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [2.2, 1]})
    width = 0.13
    for g, column in enumerate(["existing_auroc", "retrained_auroc"]):
        for c, condition in enumerate(ORDER):
            vals = t[t.condition == condition][column]
            if vals.empty:
                continue
            x, v = g + (c - 2.5) * width, vals.mean()
            ax.bar(x, v, width * 0.92, color=COLORS[condition], label=LABELS[condition] if g == 0 else None)
            if condition.endswith("shuffled"):
                ax.errorbar(x, v, yerr=[[v - vals.quantile(0.025)], [vals.quantile(0.975) - v]], fmt="none",
                            ecolor="#555555", capsize=3, lw=1)
            ax.text(x, v + 0.006, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5,
                    fontweight="bold" if condition in ("properties", "charge", "solubility_top2") else "normal")
    plotting.chance_line(ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Existing probe\n(trained before deletion)", "Retrained probe\n(refit after deletion)"])
    ax.set(ylim=(0.4, 0.92), ylabel="Solubility AUROC (validation)",
           title=f"Delete the properties until they cannot be read: what is left of solubility? (layer {layer})")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.14))
    # manipulation check: property R^2 after deletion
    r2 = [f"r2_{p}" for p in PROPERTIES]
    shown = ["nothing", "properties", "properties_shuffled", "charge"]
    m = t[t.condition.isin(shown)].groupby("condition")[r2 + ["directions", "variance_removed"]].mean().loc[shown]
    y = np.arange(len(PROPERTIES))
    for i, condition in enumerate(shown):
        bx.barh(y + (i - 1.5) * 0.2, m.loc[condition, r2], 0.19, color=COLORS[condition],
                label=f"{LABELS[condition].split(':')[-1].strip()} ({int(m.loc[condition, 'directions'])} dirs, "
                      f"{m.loc[condition, 'variance_removed']:.0%} of variance)")
    bx.set_yticks(y)
    bx.set_yticklabels([paths.PROPERTY_LABELS.get(p, p) for p in PROPERTIES])
    bx.axvline(0, color="#555555", lw=1)
    bx.set(xlim=(-0.1, 1.02), xlabel="property R² on validation (probe refit)", title="Check: were the properties removed?")
    bx.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    plotting.save(fig, out, f"bars_layer{layer:02d}")
    plt.close(fig)


def layers_figure(summary, out):
    layers = sorted(summary.layer.unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    x = plotting.layer_axis(axes[0], layers)
    for name in ("properties", "charge", "solubility_top2"):
        s = summary[summary.condition == name].set_index("layer").loc[layers]
        axes[0].plot(x, s.retrained_auroc, "o-", color=COLORS[name], label=LABELS[name])
        if name != "solubility_top2":
            axes[0].fill_between(x, s.control_low, s.control_high, color=COLORS[f"{name}_shuffled"], alpha=0.6)
    base = summary[summary.condition == "nothing"].set_index("layer").loc[layers]
    axes[0].plot(x, base.retrained_auroc, "o-", color=COLORS["nothing"], label="nothing deleted")
    plotting.chance_line(axes[0])
    axes[0].set(title="Retrained solubility AUROC (bands: shuffled controls, 95%)", ylabel="AUROC (validation)", ylim=(0.45, 0.9))
    axes[0].legend(fontsize=7.5)
    x = plotting.layer_axis(axes[1], layers)
    for name in ("properties", "charge"):
        s = summary[summary.condition == name].set_index("layer").loc[layers]
        axes[1].plot(x, s.drop_beyond_control, "o-", color=COLORS[name], label=LABELS[name])
    axes[1].axhline(0, color="#555555", lw=1)
    axes[1].set(title="Solubility AUROC lost beyond the matched shuffled control", ylabel="control mean − deleted")
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    plotting.save(fig, out, "by_layer")
    plt.close(fig)


def summarise(table):
    rows = []
    for (layer, condition), g in table[~table.condition.str.endswith("shuffled")].groupby(["layer", "condition"]):
        r = g.iloc[0].to_dict()
        control = table[(table.layer == layer) & (table.condition == f"{condition}_shuffled")]
        if len(control):
            r.update(control_mean=control.retrained_auroc.mean(), control_low=control.retrained_auroc.quantile(0.025),
                     control_high=control.retrained_auroc.quantile(0.975),
                     control_variance_removed=control.variance_removed.mean(),
                     control_pair_mean=control.retrained_pair_auroc.mean(),
                     drop_beyond_control=control.retrained_auroc.mean() - r["retrained_auroc"],
                     below_every_control=bool(r["retrained_auroc"] < control.retrained_auroc.min()),
                     **{f"control_r2_{p}": control[f"r2_{p}"].mean() for p in PROPERTIES})
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layers", default="all")
    p.add_argument("--stop-r2", type=float, default=0.05, help="stop when every target is predicted on the held-out training fold with R^2 below this")
    p.add_argument("--max-rounds", type=int, default=100)
    p.add_argument("--n-shuffled", type=int, default=20, help="shuffled-control draws per deletion")
    p.add_argument("--seed", type=int, default=1031)
    p.add_argument("--jobs", type=int, default=pfam_probe._available_cpus())
    args = p.parse_args(argv)
    layers = list(paths.LAYERS) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    plotting.use_style()
    out = runs.results_folder("property_deletion")

    dev = data.load_development()
    families = data.families_of(data.load_pfam("raw"), dev.sha256)
    tables, infos, histories = [], [], []
    for L in layers:
        t, i, h = run_layer(dev, families, L, args)
        tables.append(t), infos.append(i), histories.append(h)
        print(f"layer {L}: done", flush=True)
    table, info, history = (pd.concat(x, ignore_index=True) for x in (tables, infos, histories))
    summary = summarise(table)
    table.to_csv(out / "deletion_all.tsv", sep="\t", index=False)
    summary.to_csv(out / "deletion_summary.tsv", sep="\t", index=False)
    info.to_csv(out / "rounds.tsv", sep="\t", index=False)
    history.to_csv(out / "history.tsv", sep="\t", index=False)
    for L in layers:
        bar_figure(table, L, out)
    layers_figure(summary, out)

    pd.set_option("display.width", 250)
    print("\n0. deletion: rounds, directions, stopped by the rule")
    print(info.to_string(index=False))
    r2 = [f"r2_{q}" for q in PROPERTIES]
    print("\n1. property R² on validation after deletion, and share of variance removed (shuffled: mean)")
    m = table.groupby(["layer", "condition"])[r2 + ["directions", "variance_removed"]].mean()
    print(m.round(3).to_string())
    print("\n2. solubility AUROC (validation): existing and retrained, against the shuffled control")
    cols = ["layer", "condition", "directions", "existing_auroc", "retrained_auroc", "control_mean", "control_low",
            "control_high", "drop_beyond_control", "below_every_control"]
    print(summary[[c for c in cols if c in summary.columns]].round(3).to_string(index=False))
    print("\n3. within-family pair AUROC (retrained)")
    print(summary[["layer", "condition", "retrained_pair_auroc", "control_pair_mean"]].round(3).to_string(index=False))
    runs.record(out, {"experiment": "property_deletion", **vars(args), "layers": layers,
                      "fit_split": "train", "readout_split": "validation", "stop_rule": "train-fold CV R^2"})
    print("\nwritten to", paths.rel(out))


if __name__ == "__main__":
    main()
