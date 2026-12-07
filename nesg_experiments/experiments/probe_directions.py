"""Is the solubility probe's direction built out of the property directions?

    python -m experiments.probe_directions             (from nesg_experiments/; CPU, a few minutes)

For every ESM-2 layer, on mean-pooled training embeddings standardised once
(all probes live in that one space):

    solubility   the usual L2 logistic probe, C chosen on the frozen folds
    properties   one L2 linear (ridge) probe per biochemical property, alpha
                 chosen on the same folds by cross-validated R^2
    families     one L2 logistic probe per Pfam family (the 21 families of
                 experiments.pfam_probe), C chosen on the folds

Per property, signed, three numbers that answer different questions:

    cosine          cos(w_sol, w_prop) of the weight vectors (in the standardised space)
    readout_corr    correlation of the two probes' scores on validation proteins
    label_corr      correlation of the solubility LABEL with the true property value
    cov_ratio       cov(calibrated solubility probability, property) /
                    cov(solubility label, property), on validation proteins.

Why cov_ratio and not "score correlation vs label correlation": a continuous
score always correlates more strongly with a property than a 0/1 label does,
even when it uses the property exactly as the labels warrant. If the probe's
calibrated probability p estimates P(soluble | embedding) and the property is
a function of the sequence, cov(p, property) = cov(label, property) in
expectation. So the ratio is 1 when the readout uses the property exactly as
much as the labels imply, above 1 when it leans on it more, near 0 when it
ignores it. Calibration: a one-variable logistic fit of the training labels on
out-of-fold training scores (the frozen folds). The ratio is unstable when
label_corr is near zero (signed charge); both covariances are saved.

Checks that come before any reading:
  * property probe quality on validation (R^2, Spearman): a cosine with a probe
    that cannot predict its property means nothing;
  * null: cosines with probes fit to SHUFFLED property values (same rows, same
    alpha) and, for families, to shuffled memberships (same C). Random
    directions are not a valid null in a correlated 1,280-dim space, and log
    length is a real property here, not a null;
  * intervals by resampling training homology groups;
  * the full regularisation grid (every C x every alpha): weight cosines move
    with regularisation, so the CV-chosen value is reported with its range.

Spectrum: the five property probes, each scaled to unit length, stacked into W;
its singular values say how many independent property axes the probes span.
The baseline is the spectrum of the five properties' own correlation matrix:
hydrophobicity, AGGRESCAN and APR fraction correlate 0.67 to 0.83 as computed
values, so one dominant axis is expected even if ESM kept them apart.

Train and validation only; no test proteins. Kept reusable for the erasure
follow-up (delete the top-k directions of W, refit, compare with random
directions): `fit_layer` returns the standardised data and every weight vector.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from experiments import pfam_probe
from nesg import data, paths, plotting, probes, runs

PROPERTIES = list(paths.PROPERTIES)
ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


# ------------------------------------------------------------------ fitting
def standardise(X_train, *others):
    mean, sd = X_train.mean(0), X_train.std(0) + 1e-8
    return [(X - mean) / sd for X in (X_train, *others)]


def ridge_operator(Z, alpha):
    """A with w = A @ (y - mean(y)) for ridge on standardised rows Z (fit with intercept)."""
    Zc = Z - Z.mean(0)
    return np.linalg.solve(Zc.T @ Zc + alpha * np.eye(Z.shape[1]), Zc.T)


def ridge_cv(Z, y, folds, alphas=ALPHAS):
    """Alpha with the best mean held-out R^2 on the folds (ties to the larger alpha)."""
    score = {}
    for alpha in alphas:
        r2 = []
        for f in np.unique(folds):
            held = folds == f
            A = ridge_operator(Z[~held], alpha)
            w = A @ (y[~held] - y[~held].mean())
            pred = (Z[held] - Z[~held].mean(0)) @ w + y[~held].mean()
            r2.append(1 - ((y[held] - pred) ** 2).sum() / ((y[held] - y[held].mean()) ** 2).sum())
        score[alpha] = float(np.mean(r2))
    return max(alphas, key=lambda a: (score[a], a)), score


def logistic(Z, y, C):
    with threadpool_limits(1):
        model = LogisticRegression(C=C, solver="lbfgs", max_iter=5000, random_state=1031).fit(Z, y)
    return model.coef_[0].copy()


def calibrated(Z_train, y_train, folds, C, w_sol, Z_val):
    """P(soluble) on validation: the probe's score mapped through a Platt fit on out-of-fold training scores."""
    oof = np.empty(len(y_train))
    for f in np.unique(folds):
        held = folds == f
        oof[held] = Z_train[held] @ logistic(Z_train[~held], y_train[~held], C)
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(oof[:, None], y_train)
    return platt.predict_proba((Z_val @ w_sol)[:, None])[:, 1]


def unit(w):
    return w / (np.linalg.norm(w) + 1e-12)


def cosine(a, b):
    return float(unit(a) @ unit(b))


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[keep], b[keep])[0, 1])


def fit_layer(dev, members, families, layer, jobs):
    """Every probe at one layer. Returns a dict with the standardised data and all weight vectors."""
    emb = data.load_embeddings("development")
    train, val = dev.split.eq("train").to_numpy(), dev.split.eq("validation").to_numpy()
    Z_train, Z_val = standardise(emb.rows(dev.sha256[train], layer), emb.rows(dev.sha256[val], layer))
    y_train, y_val = dev.label.to_numpy()[train], dev.label.to_numpy()[val]
    folds = dev.cv_fold.to_numpy()[train]
    values_train = dev.loc[train, PROPERTIES].to_numpy(float)
    values_val = dev.loc[val, PROPERTIES].to_numpy(float)
    finite = np.isfinite(values_train).all(1)                  # three sequences with X lack four properties

    with threadpool_limits(1):
        _, C_sol, sol_cv = probes.fit_probe_cv(Z_train, y_train, folds)
    w_sol = logistic(Z_train, y_train, C_sol)

    props = {}
    for k, name in enumerate(PROPERTIES):
        y = values_train[finite, k]
        alpha, cv = ridge_cv(Z_train[finite], y, folds[finite])
        A = ridge_operator(Z_train[finite], alpha)
        props[name] = {"alpha": alpha, "cv_r2": cv[alpha], "w": A @ (y - y.mean()), "A": A, "y": y}

    in_family = {f: set(members.loc[members.pfam == f, "sha256"]) for f in families}

    def family_probe(f):
        yf = dev.sha256[train].isin(in_family[f]).to_numpy(int)
        with threadpool_limits(1):
            _, C, _ = probes.fit_probe_cv(Z_train, yf, folds)
        return f, C, logistic(Z_train, yf, C), yf
    fams = {f: {"C": C, "w": w, "y": yf} for f, C, w, yf in Parallel(n_jobs=jobs)(delayed(family_probe)(f) for f in families)}
    return dict(layer=layer, Z_train=Z_train, Z_val=Z_val, y_train=y_train, y_val=y_val, folds=folds,
                values_train=values_train, values_val=values_val, finite=finite, C_sol=C_sol, sol_cv=sol_cv,
                w_sol=w_sol, props=props, fams=fams, train_groups=dev.homology_group.to_numpy()[train],
                val_sha=dev.sha256[val].to_numpy(), in_family=in_family,
                val_groups=dev.homology_group.to_numpy()[val], p_val=calibrated(Z_train, y_train, folds, C_sol, w_sol, Z_val))


# ------------------------------------------------------------------ measuring
def property_rows(fit, n_null, rng):
    """One row per property: quality, the three correlations, the cosine and its shuffled null."""
    s_sol = fit["Z_val"] @ fit["w_sol"]
    rows = []
    for k, name in enumerate(PROPERTIES):
        p = fit["props"][name]
        truth = fit["values_val"][:, k]
        ok = np.isfinite(truth)
        s_prop = fit["Z_val"] @ p["w"]
        pred = (fit["Z_val"] - fit["Z_train"][fit["finite"]].mean(0)) @ p["w"] + p["y"].mean()
        null = np.array([cosine(fit["w_sol"], p["A"] @ (q - q.mean()))
                         for q in (rng.permutation(p["y"]) for _ in range(n_null))])
        rows.append({
            "layer": fit["layer"], "property": name, "alpha": p["alpha"], "C_sol": fit["C_sol"],
            "property_cv_r2": p["cv_r2"],
            "property_val_r2": float(1 - ((truth[ok] - pred[ok]) ** 2).sum() / ((truth[ok] - truth[ok].mean()) ** 2).sum()),
            "property_val_spearman": float(spearmanr(truth[ok], pred[ok])[0]),
            "cosine": cosine(fit["w_sol"], p["w"]),
            "null_low": float(np.quantile(null, 0.025)), "null_high": float(np.quantile(null, 0.975)),
            "null_sd": float(null.std()),
            "readout_corr": corr(s_sol, s_prop), "score_vs_value": corr(s_sol, truth),
            "label_corr": corr(fit["y_val"], truth),
            "label_corr_train": corr(fit["y_train"], fit["values_train"][:, k]),
            **cov_ratio(fit["p_val"], fit["y_val"], truth, fit["val_groups"], rng),
        })
    return rows


def cov_ratio(p, y, v, groups, rng, n_boot=1000):
    """cov(p, v) / cov(y, v) with a 95% interval from resampling validation homology groups."""
    ok = np.isfinite(v)
    p, y, v, groups = p[ok], y[ok].astype(float), v[ok], groups[ok]
    cov = lambda a, b: float(np.cov(a, b)[0, 1])
    unique = np.unique(groups)
    index = [np.flatnonzero(groups == g) for g in unique]
    boot = []
    for _ in range(n_boot):
        rows = np.concatenate([index[i] for i in rng.integers(0, len(unique), len(unique))])
        boot.append(cov(p[rows], v[rows]) / cov(y[rows], v[rows]))
    return {"cov_prob_value": cov(p, v), "cov_label_value": cov(y, v), "cov_ratio": cov(p, v) / cov(y, v),
            "cov_ratio_ci_low": float(np.quantile(boot, 0.025)), "cov_ratio_ci_high": float(np.quantile(boot, 0.975))}


def family_rows(fit, n_null, rng, jobs):
    s_sol = fit["Z_val"] @ fit["w_sol"]

    def one(f, seed):
        r = np.random.default_rng(seed)
        fam = fit["fams"][f]
        null = np.array([cosine(fit["w_sol"], logistic(fit["Z_train"], r.permutation(fam["y"]), fam["C"]))
                         for _ in range(n_null)])
        member_val = np.array([s in fit["in_family"][f] for s in fit["val_sha"]], int)
        return {"layer": fit["layer"], "family": f, "C": fam["C"], "train_members": int(fam["y"].sum()),
                "validation_members": int(member_val.sum()), "cosine": cosine(fit["w_sol"], fam["w"]),
                "null_low": float(np.quantile(null, 0.025)), "null_high": float(np.quantile(null, 0.975)),
                "readout_corr": corr(s_sol, fit["Z_val"] @ fam["w"]),
                "label_corr": corr(fit["y_val"], member_val) if member_val.any() else np.nan}
    seeds = rng.integers(0, 2**31, len(fit["fams"]))
    return Parallel(n_jobs=jobs)(delayed(one)(f, s) for f, s in zip(fit["fams"], seeds))


def spectrum_row(fit, n_null, rng):
    """Singular values of the stacked unit property directions, with two baselines."""
    W = np.stack([unit(fit["props"][p]["w"]) for p in PROPERTIES])
    s = np.linalg.svd(W, compute_uv=False)
    values = fit["values_train"][fit["finite"]]
    label_s = np.sqrt(np.clip(np.linalg.eigvalsh(np.corrcoef(values.T))[::-1], 0, None))   # same scale as W's
    shuffled = []
    for _ in range(n_null):
        Ws = np.stack([unit(fit["props"][p]["A"] @ (q - q.mean()))
                       for p in PROPERTIES for q in [rng.permutation(fit["props"][p]["y"])]])
        shuffled.append(np.linalg.svd(Ws, compute_uv=False))
    shuffled = np.mean(shuffled, 0)
    share = lambda v: v ** 2 / (v ** 2).sum()
    row = {"layer": fit["layer"]}
    for k in range(len(PROPERTIES)):
        row[f"sigma_{k + 1}"] = float(s[k])
        row[f"share_{k + 1}"] = float(share(s)[k])
        row[f"property_corr_share_{k + 1}"] = float(share(label_s)[k])
        row[f"shuffled_share_{k + 1}"] = float(share(shuffled)[k])
    return row


def bootstrap(fit, n_boot, rng, jobs):
    """Cosines refit on training sets resampled by homology group (C and alphas held at their CV values)."""
    groups = fit["train_groups"]
    unique = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in unique}

    def one(seed):
        r = np.random.default_rng(seed)
        rows = np.concatenate([index[g] for g in r.choice(unique, len(unique))])
        Z, y = fit["Z_train"][rows], fit["y_train"][rows]
        if y.min() == y.max():
            return None
        w_sol = logistic(Z, y, fit["C_sol"])
        out = {}
        for k, name in enumerate(PROPERTIES):
            ok = np.isfinite(fit["values_train"][rows, k])
            v = fit["values_train"][rows, k][ok]
            out[name] = cosine(w_sol, ridge_operator(Z[ok], fit["props"][name]["alpha"]) @ (v - v.mean()))
        return out
    results = [r for r in Parallel(n_jobs=jobs)(delayed(one)(s) for s in rng.integers(0, 2**31, n_boot)) if r]
    return {p: (float(np.quantile([r[p] for r in results], 0.025)), float(np.quantile([r[p] for r in results], 0.975)))
            for p in PROPERTIES}


def grid_rows(fit):
    """The cosine at every solubility C crossed with every property alpha."""
    rows = []
    sol = {C: logistic(fit["Z_train"], fit["y_train"], C) for C in probes.C_GRID}
    for k, name in enumerate(PROPERTIES):
        y, Z = fit["props"][name]["y"], fit["Z_train"][fit["finite"]]
        for alpha in ALPHAS:
            w = ridge_operator(Z, alpha) @ (y - y.mean())
            for C, ws in sol.items():
                rows.append({"layer": fit["layer"], "property": name, "C_sol": C, "alpha": alpha,
                             "cv_choice": C == fit["C_sol"] and alpha == fit["props"][name]["alpha"],
                             "cosine": cosine(ws, w)})
    return rows


# ------------------------------------------------------------------ figures
def layer_figure(prop, fam, layer, out):
    p = prop[prop.layer == layer].set_index("property").loc[PROPERTIES]
    f = fam[fam.layer == layer]
    fig, (ax, cx, bx) = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [2.4, 1.6, 1.3]})
    y = np.arange(len(PROPERTIES))[::-1]
    names = [f"{paths.PROPERTY_LABELS.get(n, n)}\n(probe R² {p.loc[n, 'property_val_r2']:.2f})" for n in PROPERTIES]
    for yi, (_, r) in zip(y, p.iterrows()):
        ax.fill_betweenx([yi - 0.38, yi + 0.38], r.null_low, r.null_high, color="#e6e8eb", zorder=0)
        ax.barh(yi, r.cosine, height=0.5, color=plotting.BLUE, zorder=1)
        ax.plot([r.cosine_ci_low, r.cosine_ci_high], [yi, yi], color="#1b3b5a", lw=1.5, zorder=2)
    ax.axvline(0, color="#555555", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    lim = max(0.3, float(np.abs(p[["cosine_ci_low", "cosine_ci_high", "null_low", "null_high"]]).max().max()) + 0.05)
    ax.set(xlim=(-lim, lim), xlabel="cosine of probe weights (line: 95% group bootstrap; grey: shuffled-property 95%)",
           title=f"1. Weight cosine with the solubility probe, layer {layer}")
    for yi, (_, r) in zip(y, p.iterrows()):
        cx.plot([r.cov_ratio_ci_low, r.cov_ratio_ci_high], [yi, yi], color=plotting.ORANGE, lw=2)
        cx.scatter(r.cov_ratio, yi, color=plotting.ORANGE, zorder=3, s=30)
        cx.text(3.4, yi, f"label r {r.label_corr:+.2f}", fontsize=7.5, color="#555555", ha="right", va="center")
    cx.axvline(1, color="#555555", lw=1, ls="--")
    cx.axvline(0, color="#555555", lw=1)
    cx.set_yticks(y)
    cx.set_yticklabels([])
    cx.set(xlim=(-1, 3.5), xlabel="cov(calibrated P(soluble), property) / cov(label, property)",
           title="2. Uses the property as the labels imply?\n(1 = exactly; dashed line)")
    order = f.sort_values("cosine")
    yy = np.arange(len(order))
    bx.hlines(yy, order.null_low, order.null_high, color="#c9cdd2", lw=5)
    bx.scatter(order.cosine, yy, color=plotting.BLUE, s=18, zorder=3)
    bx.axvline(0, color="#555555", lw=1)
    bx.set_yticks(yy)
    bx.set_yticklabels(order.family, fontsize=6.5)
    inside = int(((f.cosine >= f.null_low) & (f.cosine <= f.null_high)).sum())
    bx.set(title=f"3. Pfam families: {inside}/{len(f)} inside their\nshuffled-membership band", xlabel="cosine with solubility probe")
    fig.tight_layout()
    plotting.save(fig, out, f"directions_layer{layer:02d}")
    plt.close(fig)


def layer_trend_figure(prop, fam, spec, out):
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    colors = dict(zip(PROPERTIES, [plotting.BLUE, plotting.ORANGE, "#2a9d8f", "#c0517a", plotting.GREY]))
    layers = sorted(prop.layer.unique())
    for name in PROPERTIES:
        q = prop[prop.property == name].set_index("layer").loc[layers]
        x = plotting.layer_axis(axes[0], layers)
        axes[0].plot(x, q.cosine, "o-", color=colors[name], label=paths.PROPERTY_LABELS.get(name, name))
        axes[0].fill_between(x, q.null_low, q.null_high, color=colors[name], alpha=0.08)
        x = plotting.layer_axis(axes[1], layers)
        axes[1].plot(x, q.cov_ratio, "o-", color=colors[name])
        axes[1].fill_between(x, q.cov_ratio_ci_low, q.cov_ratio_ci_high, color=colors[name], alpha=0.08)
    axes[0].axhline(0, color="#555555", lw=1)
    axes[0].set(title="Cosine of solubility and property probes\n(shading: shuffled-property 95%)", ylabel="cosine")
    axes[0].legend(fontsize=7.5)
    axes[1].axhline(1, color="#555555", lw=1, ls="--")
    axes[1].axhline(0, color="#555555", lw=1)
    axes[1].set(ylim=(-1, 3.5), title="cov(calibrated P(soluble), property) / cov(label, property)\n(1 = as the labels imply; signed charge is unstable)",
                ylabel="ratio, validation")
    s = spec.set_index("layer").loc[layers]
    x = plotting.layer_axis(axes[2], layers)
    axes[2].plot(x, s.share_1, "o-", color=plotting.BLUE, label="property probes: σ₁² share")
    axes[2].plot(x, s.share_1 + s.share_2, "s--", color=plotting.BLUE, alpha=0.6, label="property probes: σ₁²+σ₂² share")
    axes[2].plot(x, s.property_corr_share_1, ":", color=plotting.GREY, label="property values themselves: first share")
    axes[2].plot(x, s.shuffled_share_1, ":", color=plotting.ORANGE, label="shuffled-property probes: first share")
    axes[2].set(ylim=(0, 1.02), title="How many property axes? (5 = all independent)", ylabel="share of Σσ²")
    axes[2].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    plotting.save(fig, out, "directions_by_layer")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layers", default="all", help="comma-separated layers or 'all'")
    p.add_argument("--n-null", type=int, default=100, help="shuffled-property probes per property and layer")
    p.add_argument("--n-family-null", type=int, default=20, help="shuffled-membership probes per family and layer")
    p.add_argument("--n-boot", type=int, default=100, help="homology-group bootstrap refits per layer")
    p.add_argument("--seed", type=int, default=1031)
    p.add_argument("--jobs", type=int, default=pfam_probe._available_cpus())
    args = p.parse_args(argv)
    layers = paths.LAYERS if args.layers == "all" else tuple(int(x) for x in args.layers.split(","))
    plotting.use_style()
    out = runs.results_folder("probe_directions")

    dev = data.load_development()
    members = data.load_pfam("raw")
    families = pfam_probe.eligible_families(dev, members)
    saved_C = pd.read_csv(paths.TEST_SOL_AUROC, sep="\t").set_index("layer").C   # chosen C only; no labels read
    props, fams, specs, grid = [], [], [], []
    for L in layers:
        rng = np.random.default_rng([args.seed, L])
        fit = fit_layer(dev, members, families, L, args.jobs)
        rows = property_rows(fit, args.n_null, rng)
        ci = bootstrap(fit, args.n_boot, rng, args.jobs)
        for r in rows:
            r["cosine_ci_low"], r["cosine_ci_high"] = ci[r["property"]]
            r["sol_cv_auroc"] = fit["sol_cv"]
            r["sol_val_auroc"] = float(roc_auc_score(fit["y_val"], fit["Z_val"] @ fit["w_sol"]))
            r["C_matches_pipeline"] = bool(np.isclose(fit["C_sol"], saved_C[L]))
        props += rows
        fams += family_rows(fit, args.n_family_null, rng, args.jobs)
        specs.append(spectrum_row(fit, args.n_null, rng))
        grid += grid_rows(fit)
        print(f"layer {L}: done (solubility C {fit['C_sol']}, {'matches' if rows[0]['C_matches_pipeline'] else 'DIFFERS FROM'} "
              f"the pipeline's)", flush=True)

    prop, fam, spec, grid = map(pd.DataFrame, (props, fams, specs, grid))
    for name, table in [("properties", prop), ("families", fam), ("spectrum", spec), ("grid", grid)]:
        table.to_csv(out / f"{name}.tsv", sep="\t", index=False)
    for L in layers:
        layer_figure(prop, fam, L, out)
    layer_trend_figure(prop, fam, spec, out)

    pd.set_option("display.width", 250)
    print("\n1. property probe quality (validation)")
    print(prop.pivot(index="layer", columns="property", values="property_val_r2")[PROPERTIES].round(3).to_string())
    print("\n2. cosine(w_sol, w_property) [shuffled-property 95% band]")
    print(prop.assign(cell=[f"{c:+.3f} [{lo:+.3f},{hi:+.3f}]" for c, lo, hi in zip(prop.cosine, prop.null_low, prop.null_high)])
          .pivot(index="layer", columns="property", values="cell")[PROPERTIES].to_string())
    print("\n3. cov ratio: cov(calibrated P(soluble), property) / cov(label, property) [95%], validation; label r in ()")
    print(prop.assign(cell=[f"{c:.2f} [{lo:.2f},{hi:.2f}] ({r:+.2f})" for c, lo, hi, r in
                            zip(prop.cov_ratio, prop.cov_ratio_ci_low, prop.cov_ratio_ci_high, prop.label_corr)])
          .pivot(index="layer", columns="property", values="cell")[PROPERTIES].to_string())
    print("\n4. readout correlation (solubility score vs property score), validation")
    print(prop.pivot(index="layer", columns="property", values="readout_corr")[PROPERTIES].round(3).to_string())
    g = grid.groupby(["layer", "property"]).cosine.agg(["min", "max"]).round(3)
    print("\n5. cosine range over the regularisation grid (6 C x 6 alpha)")
    print(g.unstack("property").to_string())
    print("\n6. spectrum of the stacked unit property probes: share of Σσ² per axis")
    print(spec[["layer"] + [f"share_{k}" for k in range(1, 6)] + ["property_corr_share_1", "shuffled_share_1"]].round(3).to_string(index=False))
    fam["inside"] = (fam.cosine >= fam.null_low) & (fam.cosine <= fam.null_high)
    print("\n7. Pfam families: cosine with solubility probe")
    print(fam.groupby("layer").agg(families=("family", "size"), inside_band=("inside", "sum"),
                                   cosine_median=("cosine", "median"), cosine_min=("cosine", "min"),
                                   cosine_max=("cosine", "max")).round(3).to_string())
    runs.record(out, {"experiment": "probe_directions", **vars(args), "layers": list(layers), "alphas": ALPHAS,
                      "C_grid": probes.C_GRID, "families": families, "fit_split": "train", "readout_split": "validation"})
    print("\nwritten to", paths.rel(out))


if __name__ == "__main__":
    main()
