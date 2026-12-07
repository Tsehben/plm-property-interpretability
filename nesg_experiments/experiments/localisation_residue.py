"""Per-residue attribution and N-terminal direction deletion for ANY binary task (written for DeepLoc EX vs CY).

    python -m experiments.localisation_residue --table proteins.tsv --maps maps_L32/ --C 1e-4 --out results/localisation_residue

Dataset-agnostic: it reads no NESG data. Inputs
    --table   TSV, one row per protein, columns
                  id         matches the map file name
                  sequence   amino acids (length must equal the map's rows)
                  label      0/1 (1 = the positive class, e.g. EX)
                  split      "train" or "eval"
                  group      optional homology cluster (used for folds and bootstraps)
                  family     optional Pfam IDs, ";"-separated (within-family pairs)
    --maps    folder of <id>.npy, each (residues, 1280) float16/32: ONE ESM-2 layer,
              residues 1..L only (no <cls>/<eos>), the same vectors whose mean the probe reads
    --C       probe C (StandardScaler + L2 logistic, as in the NESG pipeline)

STEP 0  verify: mean_r(H @ w) + const equals the probe's score (it must, to 1e-6).
STEP 1  per-residue contribution c[r] = H[r] . w, w = coef / scale.
        positional profile: mean c by position from the N-terminus and from the
        C-terminus, per class (eval proteins).
        N-terminal enrichment: the share of the class score gap (mean score of
        label 1 minus label 0) carried by the first K residues (each residue
        contributes c[r] / L to its protein's score), divided by the mean share
        of residues that are in the first K. 1 = no concentration. Same for the
        last K residues as the comparison. Interval: bootstrap over groups.
STEP 2  top / bottom 10% residues: amino-acid enrichment, hydrophobic patches,
        terminal share (experiments.residue_attribution.position_table).
STEP 3  (if family given) within-family label-discordant pairs: alignment, mismatch
        enrichment, and the signed gap split (experiments.residue_attribution).
STEP 4  direction deletion. Target: the 20 amino-acid fractions of the first K
        residues. Directions found by iterative ridge on training folds 1-4,
        stop when held-out R^2 on fold 0 < 0.05 for every target; then the probe
        is refit on the edited training vectors and scored on eval. Controls:
        the same number of rounds on the targets shuffled across proteins (5
        draws), and the placebo: the LAST K residues' composition, deleted the
        same way.
STEP 5  the intermediate property, like hydrophobicity for solubility, from
        experiments/nterminal.py (unchanged): h_max = highest mean Kyte-Doolittle
        over a 9-residue window in the first 40 residues; h_len = longest
        hydrophobic run there. Placebo: the same features read from the
        C-terminal end. For h_max and h_len separately:
          decodable?   ridge from the standardised pooled vector, alpha by
                       grouped CV on train, R^2 on eval
          used?        cosine of the ridge direction with the probe weight,
                       against 20 shuffled-target ridge fits
        and deletion as in step 4 for h_max, h_len and both together (probe
        refit; shuffled targets with the same rounds; C-terminal placebo).
STEP 6  hiding the property: label-1 vs label-0 pair AUROC of the probe over
        pairs whose property differs by less than a caliper (0.05 to 2 SD),
        against all pairs; the same for the placebo. Group bootstrap.

Reading key, fixed before looking:
    N-terminal cue present   N-terminal enrichment > 1.5 with its interval
                             above 1, and above the C-terminal enrichment
    deletion matters         refit eval AUROC after deleting the N-terminal
                             directions at least 0.02 below every shuffled
                             draw AND below the C-terminal placebo
    property decodable       eval R^2 >= 0.3 (otherwise its deletion is not
                             interpretable)
    property used            |cosine| above every shuffled-target fit
    property deletion        as for "deletion matters", with the property
    hiding matters           at the 0.25 SD caliper, all-pairs AUROC minus
                             matched AUROC >= 0.02 with its interval above 0,
                             and larger than the placebo's
CAVEAT: H[r] is contextualised by the whole sequence: a high c[r] means the
representation at r points along the probe direction, not that the residue
itself causes the label.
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

from experiments import combination_deletion as cd
from experiments import nterminal
from experiments import probe_directions as pdir
from experiments.property_erasure import project_out
from experiments import residue_attribution as ra
from nesg import plotting, probes

AMINO = ra.AMINO
CAVEAT = ("c[r] = H[r]·w. H[r] is contextualised by the whole sequence: a high value means the representation at "
          "that position points along the probe direction, not that the residue itself causes the label.")


# ------------------------------------------------------------------ inputs
def load_inputs(table_path, maps_dir):
    t = pd.read_csv(table_path, sep="\t", dtype={"id": str}, keep_default_na=False)
    need = {"id", "sequence", "label", "split"}
    if need - set(t.columns):
        raise ValueError(f"table lacks columns {sorted(need - set(t.columns))}")
    t["label"] = t.label.astype(int)
    if "group" not in t:
        t["group"] = t.id
    H = {}
    for i, row in t.iterrows():
        m = np.load(Path(maps_dir) / f"{row.id}.npy").astype(np.float32)
        if len(m) != len(row.sequence):
            raise ValueError(f"{row.id}: map has {len(m)} rows, sequence has {len(row.sequence)} residues")
        H[i] = m
    return t, H


def composition(seq, k, end="N"):
    part = seq[:k] if end == "N" else seq[-k:]
    return np.array([part.count(a) for a in AMINO], float) / max(len(part), 1)


def delete_and_refit(Zt, Ze, yt, ye, target, placebo, check, C, alpha, n_shuffled, rng):
    """Iterative deletion of `target` (rule-stopped), placebo and shuffled controls with the same rounds."""
    target, placebo = target.reshape(len(Zt), -1), placebo.reshape(len(Zt), -1)
    keep, keep_p = target.std(0) > 0, placebo.std(0) > 0

    def refit_after(V):
        e = probes.fit_probe(project_out(Zt, V), yt, C=C)
        return float(roc_auc_score(ye, e.decision_function(project_out(Ze, V))))

    V, rounds, _, stopped = cd.iterative_delete(Zt, target[:, keep], alpha, check=check)
    rows = [{"kind": "target", "draw": 0, "rounds": rounds, "directions": len(V), "stopped_by_rule": stopped,
             "eval_auroc_refit": refit_after(V)}]
    Vp, *_ = cd.iterative_delete(Zt, placebo[:, keep_p], alpha, rounds=rounds)
    rows.append({"kind": "placebo", "draw": 0, "rounds": rounds, "directions": len(Vp), "eval_auroc_refit": refit_after(Vp)})
    for d in range(n_shuffled):
        Vs, *_ = cd.iterative_delete(Zt, target[rng.permutation(len(Zt))][:, keep], alpha, rounds=rounds)
        rows.append({"kind": "shuffled", "draw": d, "rounds": rounds, "directions": len(Vs), "eval_auroc_refit": refit_after(Vs)})
    if len(V) > Zt.shape[1] // 4:
        print(f"WARNING: {len(V)} of {Zt.shape[1]} directions deleted; the deletion is no longer targeted")
    return pd.DataFrame(rows)


def deletion_matters(table):
    real = float(table.loc[table.kind == "target", "eval_auroc_refit"].iloc[0])
    ctrl = table.loc[table.kind == "shuffled", "eval_auroc_refit"]
    plac = float(table.loc[table.kind == "placebo", "eval_auroc_refit"].iloc[0])
    return bool(real <= ctrl.min() - 0.02 and real < plac), real, float(ctrl.min()), plac


def caliper_auroc(scores, labels, prop, groups, calipers=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0), n_boot=500, seed=0):
    """Pair AUROC over label-1 x label-0 pairs with |prop difference| < caliper * SD, and over all pairs."""
    scores, labels, prop, groups = map(np.asarray, (scores, labels, prop, groups))
    pos, neg = labels == 1, labels == 0
    win = (scores[pos][:, None] > scores[neg][None, :]).astype(np.float32) + \
          0.5 * (scores[pos][:, None] == scores[neg][None, :])
    gap = np.abs(prop[pos][:, None] - prop[neg][None, :])
    sd = prop.std()
    masks = {"all": np.ones_like(win)}
    masks.update({c: (gap < c * sd).astype(np.float32) for c in calipers})
    codes, uniq = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    draws = [np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes] for _ in range(n_boot)]

    def auc(m, w):
        wp, wn = w[pos], w[neg]
        den = wp @ m @ wn
        return float(wp @ (m * win) @ wn / den) if den > 0 else np.nan

    rows = []
    ones = np.ones(len(scores))
    for c, m in masks.items():
        est = auc(m, ones)
        diff = [auc(masks["all"], w) - auc(m, w) for w in draws]
        rows.append({"caliper_sd": c, "pairs": int(m.sum()), "auroc": est, "cost": auc(masks["all"], ones) - est,
                     "cost_ci_low": float(np.nanquantile(diff, 0.025)), "cost_ci_high": float(np.nanquantile(diff, 0.975))})
    return pd.DataFrame(rows)


def group_folds(groups, n=5, seed=0):
    uniq = pd.unique(groups)
    fold_of = dict(zip(np.random.default_rng(seed).permutation(uniq), np.arange(len(uniq)) % n))
    return np.array([fold_of[g] for g in groups])


# ------------------------------------------------------------------ step 1
def positional_profile(contribs, labels, max_pos=100):
    rows = []
    for end in ("N", "C"):
        for lab in (0, 1):
            for pos in range(1, max_pos + 1):
                vals = [c[pos - 1] if end == "N" else c[-pos] for c, l in zip(contribs, labels) if l == lab and len(c) >= pos]
                rows.append({"from": end, "label": lab, "position": pos, "n": len(vals),
                             "mean_c": float(np.mean(vals)) if vals else np.nan})
    return pd.DataFrame(rows)


def terminal_parts(contribs, k, end="N"):
    """Per protein: score carried by the first/last k residues, whole score, share of residues there."""
    part = np.array([(c[:k] if end == "N" else c[-k:]).sum() / len(c) for c in contribs])
    whole = np.array([c.mean() for c in contribs])
    frac = np.array([min(k, len(c)) / len(c) for c in contribs])
    return part, whole, frac


def enrichment_from_parts(part, whole, frac, labels):
    labels = np.asarray(labels)
    gap = whole[labels == 1].mean() - whole[labels == 0].mean()
    share = (part[labels == 1].mean() - part[labels == 0].mean()) / gap
    return float(share / frac.mean()), float(share), float(gap)


def terminal_enrichment(contribs, labels, k, end="N"):
    """(share of the class score gap in the first/last k residues) / (mean share of residues there)."""
    return enrichment_from_parts(*terminal_parts(contribs, k, end), labels)


def bootstrap_enrichment(contribs, labels, groups, k, end, n=1000, seed=0):
    part, whole, frac = terminal_parts(contribs, k, end)
    labels, groups = np.asarray(labels), np.asarray(groups)
    rng = np.random.default_rng(seed)
    uniq = pd.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    out = []
    for _ in range(n):
        idx = np.concatenate([members[g] for g in rng.choice(uniq, len(uniq))])
        if labels[idx].min() == labels[idx].max():
            continue
        out.append(enrichment_from_parts(part[idx], whole[idx], frac[idx], labels[idx])[0])
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


# ------------------------------------------------------------------ figures
def profile_figure(prof, enr, k, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [3, 3, 1.4]})
    for ax, end, xl in ((axes[0], "N", "position from the N-terminus"), (axes[1], "C", "position from the C-terminus")):
        for lab, col, name in ((1, plotting.ORANGE, "label 1"), (0, plotting.BLUE, "label 0")):
            p = prof[(prof["from"] == end) & (prof.label == lab)]
            ax.plot(p.position, p.mean_c, color=col, label=name)
        ax.axvspan(1, k, color=plotting.LIGHT, alpha=0.4, lw=0)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel(xl)
        ax.set_ylabel("mean c[r] (eval proteins)")
    axes[0].legend(fontsize=8)
    ax = axes[2]
    x = np.arange(len(enr))
    ax.bar(x, enr.enrichment, color=[plotting.ORANGE, plotting.GREY][:len(enr)])
    ax.errorbar(x, enr.enrichment, yerr=[enr.enrichment - enr.ci_low, enr.ci_high - enr.enrichment], fmt="none", color="k")
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, [f"first {k}", f"last {k}"])
    ax.set_title("share of class gap / share of residues", fontsize=9)
    fig.text(0.01, 0.005, CAVEAT, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    plotting.save(fig, out, "positional_profile")


def deletion_figure(dele, base, out):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    order = ["N-terminal", "C-terminal placebo", "shuffled"]
    for x, kind in enumerate(order):
        v = dele.loc[dele.kind == kind, "eval_auroc_refit"]
        ax.scatter(np.full(len(v), x), v, color=plotting.ORANGE if kind == "N-terminal" else plotting.GREY, s=30)
    ax.axhline(base, color="k", lw=0.8, ls="--", label="no deletion")
    ax.set_xticks(range(len(order)), order)
    ax.set_ylabel("eval AUROC, probe refit after deletion")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plotting.save(fig, out, "nterminal_deletion")


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--table", required=True)
    p.add_argument("--maps", required=True)
    p.add_argument("--C", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=30, help="terminal window for the enrichment and composition (residues)")
    p.add_argument("--region", type=int, default=40, help="N-terminal region for h_max / h_len (nterminal.py default)")
    p.add_argument("--n-shuffled", type=int, default=5)
    p.add_argument("--ridge-alpha", type=float, default=100.0)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    plotting.use_style()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t, H = load_inputs(args.table, args.maps)
    train, ev = t.split.eq("train").to_numpy(), t.split.eq("eval").to_numpy()
    X = np.stack([H[i].mean(0) for i in range(len(t))]).astype(np.float64)
    y = t.label.to_numpy()
    probe = probes.fit_probe(X[train], y[train], C=args.C)
    w, const = ra.decomposition(probe)
    print(f"{len(t)} proteins ({train.sum()} train, {ev.sum()} eval); eval AUROC "
          f"{roc_auc_score(y[ev], probe.decision_function(X[ev])):.4f}", flush=True)

    # STEP 0
    check = np.flatnonzero(ev)[:20]
    diff = np.array([(H[i] @ w).mean() + const for i in check]) - probe.decision_function(X[check])
    pd.DataFrame({"id": t.id.to_numpy()[check], "difference": diff}).to_csv(out / "verification.tsv", sep="\t", index=False)
    if np.abs(diff).max() > 1e-6:
        print(f"FAILED: decomposition off by {np.abs(diff).max():.2e}. Stopping.")
        return
    print(f"STEP 0 verified: largest difference {np.abs(diff).max():.1e}")

    # STEP 1
    ei = np.flatnonzero(ev)
    contribs = [H[i] @ w for i in ei]
    labels, groups = y[ei], t.group.to_numpy()[ei]
    pd.DataFrame({"id": np.repeat(t.id.to_numpy()[ei], [len(c) for c in contribs]),
                  "position": np.concatenate([np.arange(1, len(c) + 1) for c in contribs]),
                  "aa": np.concatenate([list(t.sequence[i]) for i in ei]),
                  "c": np.concatenate(contribs)}).to_csv(out / "residues.tsv.gz", sep="\t", index=False, float_format="%.6g")
    prof = positional_profile(contribs, labels)
    prof.to_csv(out / "positional_profile.tsv", sep="\t", index=False)
    enr = []
    for end in ("N", "C"):
        e, share, gap = terminal_enrichment(contribs, labels, args.k, end)
        lo, hi = bootstrap_enrichment(contribs, labels, groups, args.k, end, seed=args.seed)
        enr.append({"end": end, "k": args.k, "enrichment": e, "ci_low": lo, "ci_high": hi, "gap_share": share, "class_gap": gap})
    enr = pd.DataFrame(enr)
    enr.to_csv(out / "terminal_enrichment.tsv", sep="\t", index=False)
    profile_figure(prof, enr, args.k, out)
    print("\nSTEP 1 terminal enrichment (share of class score gap / share of residues; 1 = none)")
    print(enr.round(3).to_string(index=False))

    # STEP 2
    pos, _, enrich = ra.position_table({t.id[i]: c for i, c in zip(ei, contribs)}, {t.id[i]: t.sequence[i] for i in ei})
    pos.to_csv(out / "positions.tsv", sep="\t", index=False)
    enrich.T.to_csv(out / "composition_log2_enrichment.tsv", sep="\t")
    print("\nSTEP 2 top / bottom 10% residues")
    print(pos.groupby("group")[["in_patch", "terminal"]].mean().round(3).to_string())
    print(enrich.round(2).to_string())

    # STEP 3
    if "family" in t and (t.family[ev] != "").any():
        fams = [frozenset(f for f in s.split(";") if f) for s in t.family.to_numpy()[ei]]
        disc, same = ra.pairs_by_label(labels, fams)
        al = ra.aligner()
        rows = []
        for arm, prs in (("discordant", disc), ("same-label", same)):
            for a, b in prs:
                rows.append({"arm": arm, "a": t.id[ei[a]], "b": t.id[ei[b]],
                             **ra.pair_stats(contribs[a], contribs[b], ra.columns(al, t.sequence[ei[a]], t.sequence[ei[b]]))})
        pairs = pd.DataFrame(rows)
        pairs.to_csv(out / "pairs.tsv", sep="\t", index=False)
        print(f"\nSTEP 3 within-family pairs: {len(disc)} discordant, {len(same)} same-label")
        print(pairs.groupby("arm").mismatch_enrichment.median().round(3).to_string())
    else:
        print("\nSTEP 3 skipped: no family column")

    # STEP 4
    Z = (X - X[train].mean(0)) / (X[train].std(0) + 1e-8)
    folds = group_folds(t.group.to_numpy()[train], seed=args.seed)
    Zt, Ze, yt = Z[train], Z[ev], y[train]
    rng = np.random.default_rng(args.seed)
    seq_t = t.sequence.to_numpy()[train]
    comp = {end: np.stack([composition(q, args.k, end) for q in seq_t]) for end in ("N", "C")}
    base = float(roc_auc_score(y[ev], probes.fit_probe(Zt, yt, C=args.C).decision_function(Ze)))
    dele = delete_and_refit(Zt, Ze, yt, y[ev], comp["N"], comp["C"], folds == 0, args.C, args.ridge_alpha,
                            args.n_shuffled, rng)
    dele["kind"] = dele.kind.map({"target": "N-terminal", "placebo": "C-terminal placebo", "shuffled": "shuffled"})
    dele.to_csv(out / "nterminal_deletion.tsv", sep="\t", index=False)
    deletion_figure(dele, base, out)
    print(f"\nSTEP 4 composition deletion (eval AUROC, probe refit; no deletion {base:.4f})")
    print(dele.round(4).to_string(index=False))

    # STEP 5: the intermediate property (experiments/nterminal.py: h_max, h_len)
    def feats(q, end):
        part = q if end == "N" else q[::-1]          # C-terminal placebo: the same features read from the other end
        return nterminal.nterminal_features(part, region=args.region)
    props = {}
    for name in ("h_max", "h_len"):
        props[name] = {end: np.array([feats(q, end)[name] for q in t.sequence], float) for end in ("N", "C")}
    pd.DataFrame({"id": t.id, "label": y, "split": t.split,
                  **{f"{n}_{e}": props[n][e] for n in props for e in ("N", "C")}}).to_csv(
        out / "nterminal_features.tsv", sep="\t", index=False)
    w_sol = probes.fit_probe(Zt, yt, C=args.C)[-1].coef_[0]
    scores = probes.fit_probe(Zt, yt, C=args.C).decision_function(Ze)
    prop_rows, prop_dels, hide = [], [], []
    for name, v in list(props.items()) + [("h_max+h_len", {e: np.stack([props["h_max"][e], props["h_len"][e]], 1)
                                                              for e in ("N", "C")})]:
        vN, vC = v["N"], v["C"]
        row = {"property": name, "mean_label1": float(np.mean(vN[y == 1], 0).mean()),
               "mean_label0": float(np.mean(vN[y == 0], 0).mean())}
        if vN.ndim == 1:
            alpha, cv = pdir.ridge_cv(Zt, vN[train], folds)
            A = pdir.ridge_operator(Zt, alpha)
            w_p = A @ (vN[train] - vN[train].mean())
            pred = (Ze - Zt.mean(0)) @ w_p + vN[train].mean()
            row["eval_r2"] = float(1 - ((vN[ev] - pred) ** 2).sum() / ((vN[ev] - vN[ev].mean()) ** 2).sum())
            row["cosine"] = pdir.cosine(w_sol, w_p)
            row["shuffled_abs_cosine_max"] = max(abs(pdir.cosine(w_sol, A @ (q - q.mean())))
                                                 for q in (rng.permutation(vN[train]) for _ in range(20)))
            for pname, pv in ((name, vN[ev]), (f"{name} placebo (C-terminal)", vC[ev])):
                c = caliper_auroc(scores, y[ev], pv, t.group.to_numpy()[ev], seed=args.seed)
                c.insert(0, "property", pname)
                hide.append(c)
        d = delete_and_refit(Zt, Ze, yt, y[ev], vN[train], vC[train], folds == 0, args.C, args.ridge_alpha,
                             args.n_shuffled, rng)
        d.insert(0, "property", name)
        prop_dels.append(d)
        prop_rows.append(row)
    prop_tab, prop_del, hide = pd.DataFrame(prop_rows), pd.concat(prop_dels), pd.concat(hide)
    prop_tab.to_csv(out / "nterminal_property.tsv", sep="\t", index=False)
    prop_del.to_csv(out / "nterminal_property_deletion.tsv", sep="\t", index=False)
    hide.to_csv(out / "nterminal_property_matching.tsv", sep="\t", index=False)
    print(f"\nSTEP 5 intermediate property (experiments/nterminal.py, region {args.region})")
    print(prop_tab.round(3).to_string(index=False))
    print(prop_del.round(4).to_string(index=False))
    print("\nSTEP 6 matching: pair AUROC over pairs within the caliper; cost = all pairs - matched")
    print(hide.round(4).to_string(index=False))

    # reading key
    n = enr.set_index("end")
    cue = bool(n.enrichment.N > 1.5 and n.ci_low.N > 1 and n.enrichment.N > n.enrichment.C)
    matters, real, cmin, plac = deletion_matters(dele.replace({"N-terminal": "target", "C-terminal placebo": "placebo"}))
    key_props = {}
    for name in ("h_max", "h_len", "h_max+h_len"):
        r = prop_tab.set_index("property").loc[name]
        m, real_, cmin_, plac_ = deletion_matters(prop_del[prop_del.property == name])
        entry = {"deletion_matters": m, "deleted": real_, "shuffled_min": cmin_, "placebo": plac_}
        if name != "h_max+h_len":
            at = lambda p: hide[(hide.property == p) & (hide.caliper_sd == 0.25)].iloc[0]
            hn, hc = at(name), at(f"{name} placebo (C-terminal)")
            entry.update(decodable=bool(r.eval_r2 >= 0.3), eval_r2=float(r.eval_r2), cosine=float(r.cosine),
                         used=bool(abs(r.cosine) > r.shuffled_abs_cosine_max),
                         hiding_matters=bool(hn.cost >= 0.02 and hn.cost_ci_low > 0 and hn.cost > hc.cost),
                         hiding_cost=float(hn.cost), hiding_ci=[float(hn.cost_ci_low), float(hn.cost_ci_high)],
                         placebo_hiding_cost=float(hc.cost))
        key_props[name] = entry
    print("\nREADING KEY (fixed before looking)")
    print(f"  N-terminal cue present: {cue} (enrichment {n.enrichment.N:.2f} [{n.ci_low.N:.2f}, {n.ci_high.N:.2f}], "
          f"C-terminal {n.enrichment.C:.2f})")
    print(f"  composition deletion matters: {matters} (N-terminal {real:.4f}, shuffled min {cmin:.4f}, placebo {plac:.4f})")
    for name, e in key_props.items():
        if "decodable" in e:
            print(f"  {name}: decodable {e['decodable']} (eval R^2 {e['eval_r2']:.3f}); used {e['used']} "
                  f"(cosine {e['cosine']:+.3f}); hiding matters {e['hiding_matters']} (cost at 0.25 SD "
                  f"{e['hiding_cost']:+.4f} [{e['hiding_ci'][0]:+.4f}, {e['hiding_ci'][1]:+.4f}], placebo "
                  f"{e['placebo_hiding_cost']:+.4f})")
        print(f"  {name}: deletion matters {e['deletion_matters']} (deleted {e['deleted']:.4f}, shuffled min "
              f"{e['shuffled_min']:.4f}, placebo {e['placebo']:.4f})"
              + ("" if e.get("decodable", True) else "  [not interpretable: property not decodable]"))
    print("\nCAVEAT:", CAVEAT)
    (out / "run.json").write_text(json.dumps({"experiment": "localisation_residue", **vars(args),
                                              "nterminal_cue": cue, "deletion_matters": matters, "intermediate_property": key_props,
                                              "eval_auroc": base, "caveat": CAVEAT}, indent=2, default=str))
    print("written to", out)


if __name__ == "__main__":
    main()
