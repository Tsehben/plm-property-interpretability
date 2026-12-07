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

Reading key, fixed before looking:
    N-terminal cue present   N-terminal enrichment > 1.5 with its interval
                             above 1, and above the C-terminal enrichment
    deletion matters         refit eval AUROC after deleting the N-terminal
                             directions at least 0.02 below every shuffled
                             draw AND below the C-terminal placebo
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
    p.add_argument("--k", type=int, default=30, help="terminal window (residues)")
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
    target = {end: np.stack([composition(s, args.k, end) for s in t.sequence.to_numpy()[train]]) for end in ("N", "C")}
    base = float(roc_auc_score(y[ev], probes.fit_probe(Zt, yt, C=args.C).decision_function(Ze)))
    rows = []

    def refit_after(V):
        e = probes.fit_probe(project_out(Zt, V), yt, C=args.C)
        return float(roc_auc_score(y[ev], e.decision_function(project_out(Ze, V))))

    keep = target["N"].std(0) > 0
    V, rounds, hist, stopped = cd.iterative_delete(Zt, target["N"][:, keep], args.ridge_alpha, check=folds == 0)
    rows.append({"kind": "N-terminal", "draw": 0, "rounds": rounds, "directions": len(V), "stopped_by_rule": stopped,
                 "eval_auroc_refit": refit_after(V)})
    keep_c = target["C"].std(0) > 0
    Vc, *_ = cd.iterative_delete(Zt, target["C"][:, keep_c], args.ridge_alpha, rounds=rounds)
    rows.append({"kind": "C-terminal placebo", "draw": 0, "rounds": rounds, "directions": len(Vc),
                 "eval_auroc_refit": refit_after(Vc)})
    rng = np.random.default_rng(args.seed)
    for d in range(args.n_shuffled):
        Vs, *_ = cd.iterative_delete(Zt, target["N"][rng.permutation(len(Zt))][:, keep], args.ridge_alpha, rounds=rounds)
        rows.append({"kind": "shuffled", "draw": d, "rounds": rounds, "directions": len(Vs), "eval_auroc_refit": refit_after(Vs)})
    dele = pd.DataFrame(rows)
    if len(V) > Z.shape[1] // 4:
        print(f"WARNING: {len(V)} of {Z.shape[1]} directions deleted; the deletion is no longer targeted")
    dele.to_csv(out / "nterminal_deletion.tsv", sep="\t", index=False)
    deletion_figure(dele, base, out)
    print(f"\nSTEP 4 deletion (eval AUROC, probe refit; no deletion {base:.4f})")
    print(dele.round(4).to_string(index=False))

    # reading key
    n = enr.set_index("end")
    cue = bool(n.enrichment.N > 1.5 and n.ci_low.N > 1 and n.enrichment.N > n.enrichment.C)
    real = float(dele.loc[dele.kind == "N-terminal", "eval_auroc_refit"].iloc[0])
    ctrl = dele.loc[dele.kind == "shuffled", "eval_auroc_refit"]
    plac = float(dele.loc[dele.kind == "C-terminal placebo", "eval_auroc_refit"].iloc[0])
    matters = bool(real <= ctrl.min() - 0.02 and real < plac)
    print("\nREADING KEY (fixed before looking)")
    print(f"  N-terminal cue present: {cue} (enrichment {n.enrichment.N:.2f} [{n.ci_low.N:.2f}, {n.ci_high.N:.2f}], "
          f"C-terminal {n.enrichment.C:.2f})")
    print(f"  deletion matters: {matters} (N-terminal {real:.4f}, shuffled min {ctrl.min():.4f}, placebo {plac:.4f})")
    print("\nCAVEAT:", CAVEAT)
    (out / "run.json").write_text(json.dumps({"experiment": "localisation_residue", **vars(args),
                                              "nterminal_cue": cue, "deletion_matters": matters,
                                              "eval_auroc": base, "caveat": CAVEAT}, indent=2, default=str))
    print("written to", out)


if __name__ == "__main__":
    main()
