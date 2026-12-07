"""Which properties matter, alone and together? And what if each protein loses its own Pfam family?

    python -m experiments.combination_deletion --layers 33      (from nesg_experiments/; CPU)

Same space and rules as experiments.property_deletion: standardised mean-pooled
ESM-2 embeddings; directions from training proteins; readout on validation;
no test proteins; solubility never decides anything.

PART 1. Property combinations. Each set of properties is deleted iteratively
until no ridge probe trained on four training folds can predict the fifth
(R^2 < --stop-r2), exactly as in property_deletion:
    singles        each property alone (5)
    leave-one-out  all properties but one (5): what the left-out one adds
    pairs          every pair (10)
Each set has its own control: the same procedure for the same number of rounds
on the same properties shuffled across proteins (--n-shuffled draws). Because
hydrophobicity, AGGRESCAN and APR fraction correlate 0.67-0.83, deleting one
drags the others along: every row also reports which properties became
unreadable, and that column decides what the row can be said to have removed.

PART 2. Pfam family, per protein. For each family with at least
--min-family training members, K directions are found by iterative deletion
on its membership (K = each value of --family-k). Two edits:
    own family     each protein that belongs to family f is moved, along f's
                   K directions, by the offset between the family's training
                   mean and the training mean of non-members: the family's
                   centre is moved onto the non-member centre. Members keep
                   their differences from one another (within-family pairs
                   move together), and no protein is pinned to a tell-tale
                   value. Proteins in several families get the sum.
    wrong family   control: each annotated protein instead gets the offsets of
                   the same number of randomly chosen families it does NOT
                   belong to (--n-wrong draws): the same kind and size of edit,
                   not its own family.
    global         reference: delete every family's directions from every
                   protein (K = 1 only; more would remove most of the space),
                   with the same procedure on shuffled memberships as control.
Check first: family average precision of probes refit on the edited training
embeddings and scored on edited validation proteins (conditional.family_readout).
The per-protein edit failed that check in the layer-33 trial (family AP rose from
0.72 to 0.87): it marks membership rather than removing it.

PART 3 (--parts family_global). Global deletion until family cannot be read:
each round deletes one ridge membership-probe direction per family (families
with --min-family training members) from every protein, found on four training
folds; stop when probes trained on those folds predict the fifth fold's
memberships with macro average precision within --family-stop of chance.
Control: the same procedure for the same rounds on memberships shuffled across
proteins (family sizes and co-memberships kept). Readouts as in part 1, plus
family AP on validation.
"""

from __future__ import annotations

import argparse
from itertools import combinations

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
from experiments.property_deletion import variance_removed
from experiments.property_erasure import project_out
from nesg import conditional, data, metrics, paths, plotting, probes, runs

PROPERTIES = pdir.PROPERTIES
SHORT = {"hydrophobicity": "hyd", "charge_proxy": "chg", "log_length": "len", "aggregation_Na4vSS": "agg",
         "apr_fraction": "apr"}


# ------------------------------------------------------------------ deletion core
def iterative_delete(Z, Y, alphas, check=None, stop=0.05, max_rounds=100, rounds=None):
    """property_deletion.iterative_delete with one Gram matrix per round (same result, much faster).

    Directions come from rows outside `check`; the rule stops when every target's
    held-out R^2 on `check` is below `stop`. With `rounds`, runs exactly that many.
    Returns (V, rounds done, history of worst held-out R^2, stopped by rule).
    """
    Y = Y.reshape(len(Y), -1)
    alphas = np.broadcast_to(np.asarray(alphas, float), (Y.shape[1],))
    fit_rows = np.ones(len(Z), bool) if check is None else ~check
    Zfit, Yfit = Z[fit_rows], Y[fit_rows]
    d = Z.shape[1]
    V = np.zeros((0, d))
    history = []
    total = rounds if rounds is not None else max_rounds
    for r in range(total + 1):
        Zr = project_out(Zfit, V)
        mu, ymu = Zr.mean(0), Yfit.mean(0)
        Zc = Zr - mu
        G, B = Zc.T @ Zc, Zc.T @ (Yfit - ymu)
        W = np.empty((d, Y.shape[1]))
        for a in np.unique(alphas):
            cols = alphas == a
            W[:, cols] = np.linalg.solve(G + a * np.eye(d), B[:, cols])
        if rounds is None:
            pred = (project_out(Z[check], V) - mu) @ W + ymu
            truth = Y[check]
            r2 = 1 - ((truth - pred) ** 2).sum(0) / ((truth - truth.mean(0)) ** 2).sum(0)
            history.append(float(r2.max()))
            if r2.max() < stop:
                return V, r, history, True
        if r == total:
            break
        new = project_out(W.T, V)
        Q, R = np.linalg.qr(new.T)
        keep = np.abs(np.diag(R)) > 1e-8 * np.abs(R).max()
        V = np.vstack([V, Q[:, keep].T])
    return V, total, history, rounds is not None


def solubility_readout(fit, Et, Ev, pairs):
    row = {"existing_auroc": float(roc_auc_score(fit["y_val"], Ev @ fit["w_sol"]))}
    with threadpool_limits(1):
        _, C, _ = probes.fit_probe_cv(Et, fit["y_train"], fit["folds"])
        w = pdir.logistic(Et, fit["y_train"], C)
    s = Ev @ w
    row.update(retrained_auroc=float(roc_auc_score(fit["y_val"], s)), retrained_C=C,
               retrained_pair_auroc=metrics.pair_auroc(s, pairs))
    return row


def property_r2(fit, Et, Ev, alphas):
    out = {}
    for k, name in enumerate(PROPERTIES):
        ok_t, ok_v = fit["finite"], np.isfinite(fit["values_val"][:, k])
        y = fit["values_train"][ok_t, k]
        w = pdir.ridge_operator(Et[ok_t], alphas[name]) @ (y - y.mean())
        pred = (Ev[ok_v] - Et[ok_t].mean(0)) @ w + y.mean()
        t = fit["values_val"][ok_v, k]
        out[f"r2_{name}"] = float(1 - ((t - pred) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return out


# ------------------------------------------------------------------ part 1
def property_sets():
    n = range(len(PROPERTIES))
    sets = [("single", (i,)) for i in n]
    sets += [("leave_one_out", tuple(j for j in n if j != i)) for i in n]
    sets += [("pair", c) for c in combinations(n, 2)]
    return sets


def set_name(kind, cols):
    if kind == "leave_one_out":
        kept = [PROPERTIES[j] for j in range(len(PROPERTIES)) if j not in cols][0]
        return f"all but {SHORT[kept]}"
    return "+".join(SHORT[PROPERTIES[j]] for j in cols)


def part_properties(fit, pairs, args, rng):
    alphas = {p: fit["props"][p]["alpha"] for p in PROPERTIES}
    finite = fit["finite"]
    Zf, Y = fit["Z_train"][finite], fit["values_train"][finite]
    check = fit["folds"][finite] == 0

    def delete(kind, cols, seed=None, rounds=None):
        Yc = Y[:, list(cols)] if seed is None else Y[np.random.default_rng(seed).permutation(len(Y))][:, list(cols)]
        a = [alphas[PROPERTIES[j]] for j in cols]
        return iterative_delete(Zf, Yc, a, check, args.stop_r2, args.max_rounds, rounds)

    sets = property_sets()
    real = Parallel(n_jobs=args.jobs)(delayed(delete)(k, c) for k, c in sets)
    tasks = []
    for (kind, cols), (V, r, _, stopped) in zip(sets, real):
        tasks.append((kind, cols, "deleted", 0, V, r, stopped))
        for i, s in enumerate(rng.integers(0, 2**31, args.n_shuffled)):
            tasks.append((kind, cols, "shuffled", i, ("shuffled", s, r), r, None))

    def one(kind, cols, condition, draw, V, r, stopped):
        if isinstance(V, tuple):
            V = delete(kind, cols, seed=V[1], rounds=V[2])[0]
        Et, Ev = project_out(fit["Z_train"], V), project_out(fit["Z_val"], V)
        return {"layer": fit["layer"], "kind": kind, "set": set_name(kind, cols), "condition": condition, "draw": draw,
                "rounds": r, "stopped_by_rule": stopped, "directions": len(V),
                "variance_removed": variance_removed(fit["Z_train"], V),
                **property_r2(fit, Et, Ev, alphas), **solubility_readout(fit, Et, Ev, pairs)}
    rows = Parallel(n_jobs=args.jobs)(delayed(one)(*t) for t in tasks)
    base = {"layer": fit["layer"], "kind": "nothing", "set": "nothing", "condition": "deleted", "draw": 0, "rounds": 0,
            "stopped_by_rule": True, "directions": 0, "variance_removed": 0.0,
            **property_r2(fit, fit["Z_train"], fit["Z_val"], alphas),
            **solubility_readout(fit, fit["Z_train"], fit["Z_val"], pairs)}
    return pd.DataFrame([base, *rows])


def summarise_properties(t):
    base = t[t.kind == "nothing"].iloc[0]
    rows = []
    for (kind, name), g in t[t.kind != "nothing"].groupby(["kind", "set"], sort=False):
        r = g[g.condition == "deleted"].iloc[0]
        c = g[g.condition == "shuffled"]
        unreadable = [SHORT[p] for p in PROPERTIES if r[f"r2_{p}"] < 0.1]
        rows.append({"layer": r.layer, "kind": kind, "set": name, "directions": int(r.directions),
                     "stopped_by_rule": bool(r.stopped_by_rule), "variance_removed": r.variance_removed,
                     "control_variance_removed": c.variance_removed.mean(), "unreadable_after": "+".join(unreadable),
                     "retrained_auroc": r.retrained_auroc, "control_mean": c.retrained_auroc.mean(),
                     "control_low": c.retrained_auroc.quantile(0.025), "control_high": c.retrained_auroc.quantile(0.975),
                     "drop_beyond_control": c.retrained_auroc.mean() - r.retrained_auroc,
                     "below_every_control": bool(r.retrained_auroc < c.retrained_auroc.min()),
                     "pair_auroc": r.retrained_pair_auroc, "control_pair_auroc": c.retrained_pair_auroc.mean(),
                     "base_auroc": base.retrained_auroc,
                     **{f"r2_{p}": r[f"r2_{p}"] for p in PROPERTIES}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ part 2
def family_directions(Zf, member, check, K, alpha):
    """K directions per family by iterative deletion of its membership (fixed rounds)."""
    return iterative_delete(Zf, member.astype(float), alpha, check, rounds=K)[0]


def offsets(Zt, member, U):
    """The family's training centre minus the non-member centre, inside the family's directions."""
    gap = Zt[member].mean(0) - Zt[~member].mean(0)
    return (gap @ U.T) @ U


def apply_shift(Z, sets, shift):
    out = Z.copy()
    for i, fs in enumerate(sets):
        for f in fs:
            out[i] -= shift[f]
    return out


def part_family(fit, dev, families, pairs, args, rng):
    train, val = dev.split.eq("train").to_numpy(), dev.split.eq("validation").to_numpy()
    fam_t = [families[i] for i in np.flatnonzero(train)]
    fam_v = [families[i] for i in np.flatnonzero(val)]
    counts = pd.Series([f for fs in fam_t for f in fs]).value_counts()
    names = sorted(counts[counts >= args.min_family].index)
    keep = set(names)
    sets_t = [sorted(set(fs) & keep) for fs in fam_t]
    sets_v = [sorted(set(fs) & keep) for fs in fam_v]
    member = {f: np.array([f in fs for fs in fam_t]) for f in names}
    Zt, Zv = fit["Z_train"], fit["Z_val"]
    check = fit["folds"] == 0
    alpha = args.family_alpha
    both = np.vstack([Zt, Zv])
    is_train = np.r_[np.ones(len(Zt), bool), np.zeros(len(Zv), bool)]
    all_fams = fam_t + fam_v

    def family_check(Et, Ev):
        E = np.vstack([Et, Ev])
        r = conditional.family_readout(E, {"x": E}, all_fams, is_train, ~is_train, names=names)
        return {"family_ap": r["x"], "family_ap_chance": r["chance"], "family_ap_families": r["families"]}

    rows = [{"layer": fit["layer"], "edit": "nothing", "K": 0, "draw": 0, "displacement": 0.0,
             **family_check(Zt, Zv), **solubility_readout(fit, Zt, Zv, pairs)}]
    print(f"  {len(names)} families with >= {args.min_family} training members; "
          f"{sum(map(bool, sets_v))} of {len(sets_v)} validation proteins belong to one", flush=True)
    for K in args.family_k:
        U = dict(zip(names, Parallel(n_jobs=args.jobs)(
            delayed(family_directions)(Zt, member[f], check, K, alpha) for f in names)))
        shift = {f: offsets(Zt, member[f], U[f]) for f in names}

        def edit(sets_train, sets_val):
            return apply_shift(Zt, sets_train, shift), apply_shift(Zv, sets_val, shift)

        def wrong(sets, r):
            out = []
            for fs in sets:
                pool = [f for f in names if f not in fs]
                out.append(list(r.choice(pool, len(fs), replace=False)) if fs else [])
            return out

        def displacement(Et, Ev, sets_val):
            moved = np.array([bool(fs) for fs in sets_val])
            return float(np.linalg.norm(Ev - Zv, axis=1)[moved].mean() / np.linalg.norm(Zv, axis=1)[moved].mean())

        jobs = [("own family", 0, sets_t, sets_v)]
        for i, s in enumerate(rng.integers(0, 2**31, args.n_wrong)):
            r = np.random.default_rng(s)
            jobs.append(("wrong family", i, wrong(sets_t, r), wrong(sets_v, r)))

        def one(name, draw, st, sv):
            Et, Ev = edit(st, sv)
            return {"layer": fit["layer"], "edit": name, "K": K, "draw": draw, "displacement": displacement(Et, Ev, sv),
                    **family_check(Et, Ev), **solubility_readout(fit, Et, Ev, pairs)}
        rows += Parallel(n_jobs=args.jobs)(delayed(one)(*j) for j in jobs)

        if K == 1:
            V = np.vstack([U[f] for f in names])
            V = np.linalg.qr(V.T)[0].T

            def global_edit(V, name, draw):
                Et, Ev = project_out(Zt, V), project_out(Zv, V)
                return {"layer": fit["layer"], "edit": name, "K": K, "draw": draw, "directions": len(V),
                        "variance_removed": variance_removed(Zt, V), "displacement": float(
                            np.linalg.norm(Ev - Zv, axis=1).mean() / np.linalg.norm(Zv, axis=1).mean()),
                        **family_check(Et, Ev), **solubility_readout(fit, Et, Ev, pairs)}
            rows.append(global_edit(V, "global", 0))

            def shuffled_global(s, draw):
                perm = np.random.default_rng(s).permutation(len(Zt))
                Vs = np.vstack([family_directions(Zt, member[f][perm], check, 1, alpha) for f in names])
                return global_edit(np.linalg.qr(Vs.T)[0].T, "global shuffled", draw)
            rows += [shuffled_global(s, i) for i, s in enumerate(rng.integers(0, 2**31, args.n_global_shuffled))]
        print(f"  family K={K}: done", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ part 3
def delete_families(Z, M, alpha, check, stop_excess=0.05, max_rounds=6, rounds=None):
    """Delete family-membership probe directions from everyone until family cannot be read.

    Z      training embeddings; M (n, families) 0/1 membership
    check  rows held out for the stopping rule (directions come from the others)
    Each round fits one ridge probe per family on the edited fit rows and deletes
    all their directions. Stops when the macro average precision of those probes
    on the check rows is within `stop_excess` of the check rows' prevalence
    (chance), over families with at least one member there. With `rounds`, runs
    exactly that many (controls). Returns (V, rounds, history of AP - chance, stopped).
    """
    from sklearn.metrics import average_precision_score
    d = Z.shape[1]
    fit_rows = ~check
    Zfit, Mfit = Z[fit_rows], M[fit_rows].astype(float)
    scored = M[check].sum(0) > 0
    V = np.zeros((0, d))
    history = []
    total = rounds if rounds is not None else max_rounds
    for r in range(total + 1):
        Zr = project_out(Zfit, V)
        mu = Zr.mean(0)
        Zc = Zr - mu
        W = np.linalg.solve(Zc.T @ Zc + alpha * np.eye(d), Zc.T @ (Mfit - Mfit.mean(0)))
        if rounds is None:
            S = (project_out(Z[check], V) - mu) @ W
            ap = np.mean([average_precision_score(M[check][:, j], S[:, j]) for j in np.flatnonzero(scored)])
            excess = ap - M[check][:, scored].mean(0).mean()
            history.append(float(excess))
            if excess < stop_excess:
                return V, r, history, True
        if r == total or len(V) + W.shape[1] > d - min(50, d // 4):   # keep some of the space
            break
        new = project_out(W.T, V)
        Q, R = np.linalg.qr(new.T)
        keep = np.abs(np.diag(R)) > 1e-8 * np.abs(R).max()
        V = np.vstack([V, Q[:, keep].T])
    return V, r, history, False


def part_family_global(fit, dev, families, pairs, args, rng):
    train, val = dev.split.eq("train").to_numpy(), dev.split.eq("validation").to_numpy()
    fam_t = [families[i] for i in np.flatnonzero(train)]
    fam_v = [families[i] for i in np.flatnonzero(val)]
    counts = pd.Series([f for fs in fam_t for f in fs]).value_counts()
    names = sorted(counts[counts >= args.min_family].index)
    M = np.array([[f in fs for f in names] for fs in fam_t])
    Zt, Zv = fit["Z_train"], fit["Z_val"]
    check = fit["folds"] == 0
    alphas = {p: fit["props"][p]["alpha"] for p in PROPERTIES}
    is_train = np.r_[np.ones(len(Zt), bool), np.zeros(len(Zv), bool)]
    all_fams = fam_t + fam_v

    def readout(V, name, draw, rounds, stopped):
        Et, Ev = project_out(Zt, V), project_out(Zv, V)
        E = np.vstack([Et, Ev])
        fam = conditional.family_readout(E, {"x": E}, all_fams, is_train, ~is_train, names=names)
        return {"layer": fit["layer"], "condition": name, "draw": draw, "rounds": rounds, "stopped_by_rule": stopped,
                "directions": len(V), "variance_removed": variance_removed(Zt, V),
                "family_ap": fam["x"], "family_ap_chance": fam["chance"], "family_ap_families": fam["families"],
                **property_r2(fit, Et, Ev, alphas), **solubility_readout(fit, Et, Ev, pairs)}

    V, rounds, history, stopped = delete_families(Zt, M, args.family_alpha, check, args.family_stop,
                                                  args.family_max_rounds)
    print(f"  {len(names)} families; {rounds} rounds, {len(V)} directions, "
          f"{'stopped by rule' if stopped else 'NOT unreadable before the space ran out / max rounds'}; "
          f"held-out AP above chance by round: {np.round(history, 3).tolist()}", flush=True)

    def shuffled(seed, draw):
        perm = np.random.default_rng(seed).permutation(len(Zt))
        Vs = delete_families(Zt, M[perm], args.family_alpha, check, rounds=rounds)[0]
        return readout(Vs, "family shuffled", draw, rounds, None)
    rows = [readout(np.zeros((0, Zt.shape[1])), "nothing", 0, 0, True), readout(V, "family", 0, rounds, stopped)]
    rows += Parallel(n_jobs=args.jobs)(delayed(shuffled)(s, i) for i, s in enumerate(rng.integers(0, 2**31, args.n_family_shuffled)))
    return pd.DataFrame(rows)


def family_global_figure(t, out):
    layers = sorted(t.layer.unique())
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
    colors = {"nothing": "#4a4f57", "family": "#8a6fb3", "family shuffled": "#bfc4ca"}
    for ax, col, title in [(axes[0], "family_ap", "1. Check: family AP after deletion (probes refit)"),
                           (axes[1], "retrained_auroc", "2. Solubility AUROC, probe retrained"),
                           (axes[2], "retrained_pair_auroc", "3. Within-family pair AUROC, retrained")]:
        x = plotting.layer_axis(ax, layers)
        for name in colors:
            g = t[t.condition == name].groupby("layer")[col]
            ax.plot(x, g.mean().reindex(layers), "o-", color=colors[name], label=name)
            if name == "family shuffled":
                ax.fill_between(x, g.quantile(0.025).reindex(layers), g.quantile(0.975).reindex(layers),
                                color=colors[name], alpha=0.5)
        ax.set_title(title)
    axes[0].plot(plotting.layer_axis(axes[0], layers), t.groupby("layer").family_ap_chance.first().reindex(layers), ":",
                 color="#888888", label="chance")
    axes[0].legend(fontsize=8)
    plotting.chance_line(axes[1])
    plotting.chance_line(axes[2])
    fig.tight_layout()
    plotting.save(fig, out, "family_global_by_layer")
    plt.close(fig)


# ------------------------------------------------------------------ figures
def property_figure(s, layer, out):
    s = s[s.layer == layer]
    fig, ax = plt.subplots(figsize=(15, 5))
    colors = {"single": "#2a9d8f", "leave_one_out": plotting.BLUE, "pair": "#8a6fb3"}
    x = np.arange(len(s))
    ax.bar(x, s.drop_beyond_control, color=[colors[k] for k in s.kind])
    for xi, (_, r) in zip(x, s.iterrows()):
        ax.text(xi, max(r.drop_beyond_control, 0) + 0.002, f"{r.directions}d\n{r.variance_removed:.0%}",
                ha="center", va="bottom", fontsize=6.5, color="#555555")
        if r.below_every_control:
            ax.text(xi, -0.006, "*", ha="center", fontsize=12)
    ax.axhline(0, color="#555555", lw=1)
    ax.set_ylim(min(-0.01, s.drop_beyond_control.min() - 0.005), s.drop_beyond_control.max() * 1.25 + 0.005)
    ax.set_xticks(x)
    ax.set_xticklabels(s.set, rotation=60, ha="right", fontsize=8)
    ax.set(ylabel="solubility AUROC lost beyond the shuffled control",
           title=f"Which properties matter? Delete them until unreadable, retrain the solubility probe (layer {layer}; "
                 f"base AUROC {s.base_auroc.iloc[0]:.3f})")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()],
              labels=["one property", "all but one (left-out named)", "pair"], fontsize=8, loc="upper left")
    fig.text(0.01, -0.12, "Above each bar: directions deleted and share of variance removed. * = below every shuffled draw. "
             "hyd hydrophobicity, agg AGGRESCAN, apr APR fraction, chg signed charge, len log length.",
             fontsize=7.5, color="#555555")
    fig.tight_layout()
    plotting.save(fig, out, f"property_combinations_layer{layer:02d}")
    plt.close(fig)


def family_figure(f, layer, out):
    f = f[f.layer == layer]
    groups = [("nothing", 0)] + [(e, K) for K in sorted(f.K.unique()) if K for e in ("own family", "wrong family")]
    groups += [(e, 1) for e in ("global", "global shuffled") if (f.edit == e).any()]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    labels = [e if not K else f"{e}\n(K={K})" for e, K in groups]
    colors = {"nothing": "#4a4f57", "own family": plotting.ORANGE, "wrong family": "#bfc4ca", "global": "#8a6fb3",
              "global shuffled": "#d9cfe6"}
    for ax, col, title in [(axes[0], "family_ap", "1. Check: family AP, probes refit on edited data"),
                           (axes[1], "retrained_auroc", "2. Solubility AUROC, probe retrained")]:
        for i, (e, K) in enumerate(groups):
            v = f[(f.edit == e) & (f.K == K)][col]
            ax.bar(i, v.mean(), color=colors[e], width=0.7)
            if len(v) > 1:
                ax.errorbar(i, v.mean(), yerr=[[v.mean() - v.quantile(0.025)], [v.quantile(0.975) - v.mean()]],
                            fmt="none", ecolor="#555555", capsize=3)
            ax.text(i, v.mean() + 0.01, f"{v.mean():.2f}", ha="center", fontsize=8)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(title)
    axes[0].axhline(f.family_ap_chance.iloc[0], color="#888888", ls=":", lw=1)
    axes[1].set_ylim(0.45, max(0.9, f.retrained_auroc.max() + 0.03))
    plotting.chance_line(axes[1])
    fig.tight_layout()
    plotting.save(fig, out, f"family_reset_layer{layer:02d}")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layers", default="33")
    p.add_argument("--parts", default="properties,family")
    p.add_argument("--stop-r2", type=float, default=0.05)
    p.add_argument("--max-rounds", type=int, default=100)
    p.add_argument("--n-shuffled", type=int, default=10, help="shuffled controls per property set")
    p.add_argument("--min-family", type=int, default=5, help="training members a family needs")
    p.add_argument("--family-k", default="1,5,20", help="directions per family")
    p.add_argument("--family-alpha", type=float, default=100.0, help="ridge strength for membership probes")
    p.add_argument("--n-wrong", type=int, default=10, help="wrong-family draws per K")
    p.add_argument("--n-global-shuffled", type=int, default=3, help="shuffled-membership draws for the global edit")
    p.add_argument("--family-stop", type=float, default=0.05,
                   help="family_global: stop when held-out family AP is within this of chance")
    p.add_argument("--family-max-rounds", type=int, default=6, help="family_global: at most this many rounds")
    p.add_argument("--n-family-shuffled", type=int, default=10, help="family_global: shuffled-membership controls")
    p.add_argument("--seed", type=int, default=1031)
    p.add_argument("--jobs", type=int, default=pfam_probe._available_cpus())
    args = p.parse_args(argv)
    args.family_k = [int(x) for x in args.family_k.split(",")]
    parts = set(args.parts.split(","))
    layers = list(paths.LAYERS) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    plotting.use_style()
    out = runs.results_folder("combination_deletion")
    pd.set_option("display.width", 250)

    dev = data.load_development()
    families = data.families_of(data.load_pfam("raw"), dev.sha256)
    val = dev.split.eq("validation").to_numpy()
    fam_val = [families[i] for i in np.flatnonzero(val)]
    globals_rows = []
    for L in layers:
        rng = np.random.default_rng([args.seed, L])
        fit = pdir.fit_layer(dev, None, [], L, args.jobs)
        pairs = metrics.within_family_pairs(fit["y_val"], fam_val)
        if "properties" in parts:
            t = part_properties(fit, pairs, args, rng)
            s = summarise_properties(t)
            t.to_csv(out / f"property_combinations_all_layer{L:02d}.tsv", sep="\t", index=False)
            s.to_csv(out / f"property_combinations_layer{L:02d}.tsv", sep="\t", index=False)
            property_figure(s, L, out)
            print(f"\nlayer {L}: property combinations (retrained solubility AUROC; base {s.base_auroc.iloc[0]:.3f})")
            print(s[["kind", "set", "directions", "variance_removed", "control_variance_removed", "unreadable_after",
                     "retrained_auroc", "control_mean", "control_low", "control_high", "drop_beyond_control",
                     "below_every_control", "pair_auroc", "control_pair_auroc"]].round(3).to_string(index=False))
            print("\n   property R² on validation after each deletion")
            print(s[["set"] + [f"r2_{q}" for q in PROPERTIES]].round(2).to_string(index=False))
        if "family_global" in parts:
            globals_rows.append(part_family_global(fit, dev, families, pairs, args, rng))
            print(f"layer {L}: global family deletion done", flush=True)
        if "family" in parts:
            f = part_family(fit, dev, families, pairs, args, rng)
            f.to_csv(out / f"family_reset_layer{L:02d}.tsv", sep="\t", index=False)
            family_figure(f, L, out)
            g = f.groupby(["edit", "K"], sort=False)
            print(f"\nlayer {L}: family edits (mean over draws; 95% where several)")
            print(g.agg(draws=("draw", "size"), displacement=("displacement", "mean"), family_ap=("family_ap", "mean"),
                        family_ap_low=("family_ap", lambda v: v.quantile(0.025)),
                        retrained_auroc=("retrained_auroc", "mean"),
                        auroc_low=("retrained_auroc", lambda v: v.quantile(0.025)),
                        auroc_high=("retrained_auroc", lambda v: v.quantile(0.975)),
                        existing_auroc=("existing_auroc", "mean"),
                        pair_auroc=("retrained_pair_auroc", "mean")).round(3).to_string())
            print(f"   family AP chance {f.family_ap_chance.iloc[0]:.3f} over {int(f.family_ap_families.iloc[0])} families")
    if "family_global" in parts:
        t = pd.concat(globals_rows, ignore_index=True)
        t.to_csv(out / "family_global.tsv", sep="\t", index=False)
        family_global_figure(t, out)
        g = t.groupby(["layer", "condition"], sort=False)
        print("\nglobal family deletion until unreadable (shuffled: mean over draws)")
        print(g.agg(directions=("directions", "mean"), variance_removed=("variance_removed", "mean"),
                    family_ap=("family_ap", "mean"), chance=("family_ap_chance", "first"),
                    retrained_auroc=("retrained_auroc", "mean"),
                    auroc_low=("retrained_auroc", lambda v: v.quantile(0.025)),
                    auroc_high=("retrained_auroc", lambda v: v.quantile(0.975)),
                    existing_auroc=("existing_auroc", "mean"), pair_auroc=("retrained_pair_auroc", "mean"),
                    r2_hydrophobicity=("r2_hydrophobicity", "mean")).round(3).to_string())
    runs.record(out, {"experiment": "combination_deletion", **vars(args), "layers": layers,
                      "fit_split": "train", "readout_split": "validation"})
    print("\nwritten to", paths.rel(out))


if __name__ == "__main__":
    main()
