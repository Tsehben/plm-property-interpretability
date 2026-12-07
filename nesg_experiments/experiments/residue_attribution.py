"""Per-residue decomposition of the solubility score, read through within-family pairs.

    python -m experiments.residue_attribution            (from nesg_experiments/; needs the HF token)

The probe is StandardScaler + logistic regression on the MEAN of the per-residue
layer vectors, so its score splits exactly over residues:

    w      = coef / scale                          (probe weight in embedding space)
    const  = intercept - sum(coef * mean / scale)
    c[r]   = H[r] @ w                              (H: residues x 1280, BOS/EOS excluded)
    score  = mean_r c[r] + const

No attribution method, gradient or approximation. The script first checks that
this reproduces the probe's score on cached pooled embeddings and stops, writing
only verification.tsv, if it does not.

CAVEAT carried into every figure: H[r] is contextualised by the whole sequence.
A high c[r] means the representation at position r points along the solubility
direction, not that the amino acid at r is itself what matters.

Proteins. Per-residue maps exist for training and VALIDATION proteins only (no
test maps), so the within-family pairs are validation pairs: proteins sharing a
resolved Pfam family (the test figures' convention).
    discordant pairs   one soluble, one insoluble
    same-label pairs   both soluble or both insoluble, same families: the control.
                       Same alignment machinery and mismatch structure, no
                       solubility difference to read.

(a) Example pairs: global alignment (Biopython PairwiseAligner, BLOSUM62, gap
    open -10, extend -0.5); c along the alignment for both members.
(b) For every pair, d = c_a[i]/L_a - c_b[j]/L_b per aligned column: each
    column's share of the score difference (gap columns carry the present
    residue's share). Mismatch enrichment = share of sum|d| at mismatched
    columns / share of aligned columns that are mismatches (1 = no
    concentration). Compared between arms overall and within identity bins,
    because mismatch structure depends on identity. For discordant pairs also
    the signed split of the score gap into matched, mismatched and gap columns.
(c) Top and bottom decile residues by c in every protein: amino-acid
    composition against all residues, overlap with Kyte-Doolittle hydrophobic
    patches (window 9, mean >= 1.6), and terminal (within 20 residues of
    either end) versus core. No disorder or secondary-structure annotation
    exists for NESG in this repository, so those are not reported.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from nesg import data, maps, metrics, paths, plotting, probes, runs

AMINO = "ACDEFGHIKLMNPQRSTVWY"
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
      "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}
CAVEAT = ("c[r] = H[r]·w. H[r] is contextualised: a high value means the representation at that position points "
          "along the solubility direction, not that the residue itself matters.")
BINS = [0, 0.3, 0.5, 0.7, 1.01]


# ------------------------------------------------------------------ decomposition
def decomposition(probe):
    """(w, const) with score = mean(H @ w) + const for a StandardScaler + LogisticRegression pipeline."""
    scaler, model = probe[0], probe[-1]
    coef = model.coef_[0]
    w = coef / scaler.scale_
    return w, float(model.intercept_[0] - (coef * scaler.mean_ / scaler.scale_).sum())


# ------------------------------------------------------------------ pairs and alignment
def pairs_by_label(labels, families):
    """Discordant (soluble, insoluble) and same-label pairs that share a family; unique pairs."""
    members = defaultdict(list)
    for i, fs in enumerate(families):
        for f in fs:
            members[f].append(i)
    discordant, same = set(), set()
    for rows in members.values():
        for a in rows:
            for b in rows:
                if a < b:
                    if labels[a] == labels[b]:
                        same.add((a, b))
                    else:
                        discordant.add((a, b) if labels[a] == 1 else (b, a))
    return sorted(discordant), sorted(same)


def aligner():
    from Bio import Align
    from Bio.Align import substitution_matrices
    al = Align.PairwiseAligner(mode="global", open_gap_score=-10, extend_gap_score=-0.5)
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    return al


def columns(al, a: str, b: str):
    """Alignment columns as (i or -1, j or -1, kind) with kind in match / mismatch / gap."""
    aln = al.align(a, b)[0]
    out = []
    i = j = 0
    for (a0, a1), (b0, b1) in zip(*aln.aligned):
        out += [(x, -1, "gap") for x in range(i, a0)] + [(-1, y, "gap") for y in range(j, b0)]
        out += [(a0 + k, b0 + k, "match" if a[a0 + k] == b[b0 + k] else "mismatch") for k in range(a1 - a0)]
        i, j = a1, b1
    out += [(x, -1, "gap") for x in range(i, len(a))] + [(-1, y, "gap") for y in range(j, len(b))]
    return out


def pair_stats(ca, cb, cols):
    """Mismatch enrichment and the split of the score difference over column kinds."""
    La, Lb = len(ca), len(cb)
    d, kind = [], []
    for i, j, k in cols:
        d.append((ca[i] / La if i >= 0 else 0.0) - (cb[j] / Lb if j >= 0 else 0.0))
        kind.append(k)
    d, kind = np.array(d), np.array(kind)
    aligned = kind != "gap"
    mis = kind == "mismatch"
    n_al, n_mis = aligned.sum(), mis.sum()
    abs_al = np.abs(d[aligned]).sum()
    share_mis = np.abs(d[mis]).sum() / abs_al if abs_al > 0 else np.nan
    frac_mis = n_mis / n_al if n_al else np.nan
    return {"identity": float((kind == "match").sum() / n_al) if n_al else np.nan, "aligned_columns": int(n_al),
            "gap_columns": int((~aligned).sum()), "mismatch_fraction": float(frac_mis),
            "abs_share_mismatch": float(share_mis),
            "mismatch_enrichment": float(share_mis / frac_mis) if frac_mis and frac_mis > 0 else np.nan,
            "gap_abs_share": float(np.abs(d[~aligned]).sum() / np.abs(d).sum()) if np.abs(d).sum() > 0 else np.nan,
            "score_difference": float(d.sum()),
            "signed_match": float(d[kind == "match"].sum()), "signed_mismatch": float(d[mis].sum()),
            "signed_gap": float(d[~aligned].sum())}


# ------------------------------------------------------------------ (c) positions
def patches(seq, window=9, threshold=1.6):
    v = np.array([KD.get(a, 0.0) for a in seq])
    flag = np.zeros(len(seq), bool)
    if len(seq) >= window:
        means = np.convolve(v, np.ones(window) / window, mode="valid")
        for s in np.flatnonzero(means >= threshold):
            flag[s:s + window] = True
    return flag


def position_table(contribs, sequences, decile=0.1, terminal=20):
    rows, comp = [], []
    for sha, c in contribs.items():
        seq = sequences[sha]
        n = len(c)
        k = max(1, int(round(decile * n)))
        order = np.argsort(c)
        groups = {"top": order[-k:], "bottom": order[:k], "all": np.arange(n)}
        patch = patches(seq)
        term = np.zeros(n, bool)
        term[:terminal] = term[-terminal:] = True
        for g, idx in groups.items():
            rows.append({"sha256": sha, "group": g, "n": len(idx), "in_patch": patch[idx].mean(),
                         "terminal": term[idx].mean()})
            for a in idx:
                comp.append((g, seq[a]))
    comp = pd.DataFrame(comp, columns=["group", "aa"])
    freq = comp.groupby("group").aa.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=list(AMINO), fill_value=0)
    enrich = np.log2((freq.loc[["top", "bottom"]] + 1e-4) / (freq.loc["all"] + 1e-4))
    return pd.DataFrame(rows), freq, enrich


# ------------------------------------------------------------------ figures
def example_figure(pair, contribs, sequences, ids, cols, labels, out, name):
    a, b = ids[pair[0]], ids[pair[1]]
    ca, cb = contribs[a], contribs[b]
    x = np.arange(len(cols))
    ya = np.array([ca[i] if i >= 0 else np.nan for i, _, _ in cols])
    yb = np.array([cb[j] if j >= 0 else np.nan for _, j, _ in cols])
    fig, ax = plt.subplots(figsize=(14, 3.8))
    for k, color in (("mismatch", "#f3d9c4"), ("gap", "#e6e8eb")):
        for xi in x[np.array([c[2] for c in cols]) == k]:
            ax.axvspan(xi - 0.5, xi + 0.5, color=color, lw=0)
    smooth = lambda y: pd.Series(y).rolling(9, center=True, min_periods=3).mean().to_numpy()
    ax.plot(x, ya, color=plotting.BLUE, lw=0.5, alpha=0.35)
    ax.plot(x, yb, color=plotting.ORANGE, lw=0.5, alpha=0.35)
    ax.plot(x, smooth(ya), color=plotting.BLUE, lw=1.8, label=f"soluble member (mean c {np.nanmean(ya):+.2f}; thick: 9-column mean)")
    ax.plot(x, smooth(yb), color=plotting.ORANGE, lw=1.8, label=f"insoluble member (mean c {np.nanmean(yb):+.2f})")
    ax.axhline(0, color="#555555", lw=0.8)
    st = pair_stats(ca, cb, cols)
    ax.set(xlabel="alignment column", ylabel="c[r] = H[r]·w (layer 33)",
           title=f"Example discordant pair: identity {st['identity']:.0%}, mismatch enrichment "
                 f"{st['mismatch_enrichment']:.2f} (orange shading: mismatch, grey: gap)")
    ax.legend(fontsize=8, loc="upper right")
    fig.text(0.01, -0.06, CAVEAT, fontsize=8, color="#555555")
    fig.tight_layout()
    plotting.save(fig, out, name)
    plt.close(fig)


def enrichment_figure(table, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    colors = {"discordant": plotting.ORANGE, "same-label": "#9aa1aa"}
    ax = axes[0]
    for arm, color in colors.items():
        v = np.log2(table[table.arm == arm].mismatch_enrichment.dropna())
        ax.hist(v, bins=40, alpha=0.55, color=color, density=True, label=f"{arm} (n={len(v)}, median {np.median(v):+.2f})")
    ax.axvline(0, color="#555555", lw=1)
    ax.set(xlabel="log2 mismatch enrichment (0 = contribution difference spread like the columns)",
           ylabel="density", title="(b) Does the contribution difference concentrate at mismatches?")
    ax.legend(fontsize=8)
    ax = axes[1]
    table = table.assign(bin=pd.cut(table.identity, BINS, labels=["<30%", "30–50%", "50–70%", ">70%"], right=False))
    g = table.groupby(["bin", "arm"], observed=False).mismatch_enrichment.median().unstack()
    x = np.arange(len(g))
    for k, (arm, color) in enumerate(colors.items()):
        ax.bar(x + (k - 0.5) * 0.38, np.log2(g[arm]), 0.36, color=color, label=arm)
    n = table.groupby(["bin", "arm"], observed=False).size().unstack()
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={n.loc[b, 'discordant']}/{n.loc[b, 'same-label']})" for b in g.index])
    ax.axhline(0, color="#555555", lw=1)
    ax.set(ylabel="median log2 enrichment", title="Within sequence-identity bins (n = discordant/same-label)")
    ax.legend(fontsize=8)
    fig.text(0.01, -0.07, CAVEAT, fontsize=8, color="#555555")
    fig.tight_layout()
    plotting.save(fig, out, "mismatch_enrichment")
    plt.close(fig)


def positions_figure(pos, enrich, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), gridspec_kw={"width_ratios": [2.4, 1]})
    x = np.arange(len(AMINO))
    axes[0].bar(x - 0.2, enrich.loc["top"], 0.38, color=plotting.BLUE, label="top decile (most toward soluble)")
    axes[0].bar(x + 0.2, enrich.loc["bottom"], 0.38, color=plotting.ORANGE, label="bottom decile (most toward insoluble)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(list(AMINO))
    axes[0].axhline(0, color="#555555", lw=1)
    axes[0].set(ylabel="log2 frequency vs all residues", title="(c) Amino acids at the extreme positions")
    axes[0].legend(fontsize=8)
    m = pos.groupby("group")[["in_patch", "terminal"]].mean().loc[["top", "bottom", "all"]]
    xx = np.arange(2)
    for k, (g, color) in enumerate([("top", plotting.BLUE), ("bottom", plotting.ORANGE), ("all", "#9aa1aa")]):
        axes[1].bar(xx + (k - 1) * 0.27, m.loc[g], 0.25, color=color, label=g)
    axes[1].set_xticks(xx)
    axes[1].set_xticklabels(["in a KD hydrophobic\npatch (w9, ≥1.6)", "within 20 residues\nof a terminus"])
    axes[1].set(ylabel="fraction of residues", title="Patch and terminal positions")
    axes[1].legend(fontsize=8)
    fig.text(0.01, -0.08, CAVEAT, fontsize=8, color="#555555")
    fig.tight_layout()
    plotting.save(fig, out, "top_positions")
    plt.close(fig)


# ------------------------------------------------------------------ main
def family_bootstrap(table, families_of_pair, n=1000, seed=0):
    """95% interval of (median log2 enrichment, discordant - same-label), resampling families."""
    rng = np.random.default_rng(seed)
    fams = sorted({f for fs in families_of_pair for f in fs})
    by = defaultdict(list)
    for k, fs in enumerate(families_of_pair):
        for f in fs:
            by[f].append(k)
    v = np.log2(table.mismatch_enrichment.to_numpy())
    arm = table.arm.to_numpy()
    diffs = []
    for _ in range(n):
        rows = np.concatenate([by[f] for f in rng.choice(fams, len(fams))])
        a, b = v[rows][arm[rows] == "discordant"], v[rows][arm[rows] == "same-label"]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) and len(b):
            diffs.append(np.median(a) - np.median(b))
    return float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layer", type=int, default=33)
    p.add_argument("--pfam", default="resolved", choices=["resolved", "raw"])
    p.add_argument("--verify-tolerance", type=float, default=0.02,
                   help="largest allowed |decomposed score - probe score| (float16 maps vs cached float32 pooling)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--map-revision", default=paths.HF_DATASET_REVISION)
    args = p.parse_args(argv)
    plotting.use_style()
    out = runs.results_folder("residue_attribution")
    L = args.layer

    dev = data.load_development()
    train, val = dev[dev.split == "train"], dev[dev.split == "validation"].reset_index(drop=True)
    emb = data.load_embeddings("development")
    C = float(pd.read_csv(paths.TEST_SOL_AUROC, sep="\t").set_index("layer").C[L])   # the pipeline's chosen C (no labels)
    probe = probes.fit_probe(emb.rows(train.sha256, L), train.label, C=C)
    w, const = decomposition(probe)

    families = data.families_of(data.load_pfam(args.pfam), val.sha256)
    discordant, same = pairs_by_label(val.label.to_numpy(), families)
    needed = sorted({i for pr in discordant + same for i in pr})
    ids = val.sha256.to_numpy()
    print(f"validation pairs sharing a {args.pfam} family: {len(discordant)} discordant, {len(same)} same-label; "
          f"{len(needed)} proteins need maps (layer {L}; probe C {C})", flush=True)

    store = maps.MapStore(revision=args.map_revision)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(args.workers) as pool:
        H = dict(zip(needed, pool.map(lambda i: store.read_layer(ids[i], L), needed)))
    store.save_index()

    # VERIFY FIRST
    check = needed[:20]
    pooled = emb.rows(ids[check], L)
    ver = pd.DataFrame({"sha256": ids[check], "residues": [len(H[i]) for i in check],
                        "sequence_length": [len(val.sequence[i]) for i in check],
                        "decomposed_score": [float((H[i] @ w).mean() + const) for i in check],
                        "probe_score": probe.decision_function(pooled),
                        "max_abs_pooled_difference": [float(np.abs(H[i].mean(0) - pooled[k]).max()) for k, i in enumerate(check)]})
    ver["difference"] = ver.decomposed_score - ver.probe_score
    ver.to_csv(out / "verification.tsv", sep="\t", index=False)
    print("\nVERIFICATION: mean(H @ w) + const against the probe's score on cached pooled embeddings")
    print(ver.round(5).to_string(index=False))
    ok = (ver.difference.abs().max() <= args.verify_tolerance) and (ver.residues == ver.sequence_length).all()
    if not ok:
        print(f"\nFAILED: largest score difference {ver.difference.abs().max():.4f} (tolerance {args.verify_tolerance}) "
              "or map length differs from sequence length. Stopping; nothing below would be valid.")
        runs.record(out, {"experiment": "residue_attribution", **vars(args), "verified": False})
        return
    print(f"verified: largest difference {ver.difference.abs().max():.2e} (float16 maps), map lengths equal sequence lengths\n")

    contrib = {i: H[i] @ w for i in needed}
    pd.DataFrame({"sha256": np.repeat(ids[needed], [len(contrib[i]) for i in needed]),
                  "position": np.concatenate([np.arange(1, len(contrib[i]) + 1) for i in needed]),
                  "aa": np.concatenate([list(val.sequence[i]) for i in needed]),
                  "c": np.concatenate([contrib[i] for i in needed]).astype(np.float64)}
                 ).to_csv(out / "residues.tsv.gz", sep="\t", index=False, float_format="%.6g")
    al = aligner()
    rows, fam_of_pair, cols_of = [], [], {}
    for arm, prs in (("discordant", discordant), ("same-label", same)):
        for a, b in prs:
            cols = columns(al, val.sequence[a], val.sequence[b])
            cols_of[(a, b)] = cols
            rows.append({"arm": arm, "a": ids[a], "b": ids[b], "label_a": int(val.label[a]), "label_b": int(val.label[b]),
                         "shared_families": ";".join(sorted(families[a] & families[b])),
                         **pair_stats(contrib[a], contrib[b], cols)})
            fam_of_pair.append(families[a] & families[b])
    table = pd.DataFrame(rows)
    table.to_csv(out / "pairs.tsv", sep="\t", index=False)

    # (a) two illustrative discordant pairs: identity 40-80%, largest score difference
    disc = table[(table.arm == "discordant") & table.identity.between(0.4, 0.8)].sort_values("score_difference", ascending=False)
    lookup = {(ids[a], ids[b]): (a, b) for a, b in discordant}
    for k, (_, r) in enumerate(disc.head(2).iterrows()):
        a, b = lookup[(r.a, r.b)]
        example_figure((a, b), {ids[i]: contrib[i] for i in (a, b)}, None, ids, cols_of[(a, b)], val.label, out,
                       f"example_pair_{k + 1}")

    # (b)
    enrichment_figure(table, out)
    d = np.log2(table[table.arm == "discordant"].mismatch_enrichment.dropna())
    s = np.log2(table[table.arm == "same-label"].mismatch_enrichment.dropna())
    low, high = family_bootstrap(table, fam_of_pair)
    binned = table.assign(bin=pd.cut(table.identity, BINS, labels=["<30%", "30-50%", "50-70%", ">70%"], right=False))
    by_bin = binned.groupby(["bin", "arm"], observed=False).agg(pairs=("arm", "size"),
                                                                median_identity=("identity", "median"),
                                                                median_enrichment=("mismatch_enrichment", "median"))
    by_bin.to_csv(out / "enrichment_by_identity.tsv", sep="\t")
    print("(b) mismatch enrichment: share of |contribution difference| at mismatched columns / share of columns that mismatch")
    print(table.groupby("arm").agg(pairs=("arm", "size"), median_identity=("identity", "median"),
                                   median_mismatch_fraction=("mismatch_fraction", "median"),
                                   median_enrichment=("mismatch_enrichment", "median"),
                                   mean_log2_enrichment=("mismatch_enrichment", lambda v: np.log2(v.dropna()).mean()),
                                   median_gap_abs_share=("gap_abs_share", "median")).round(3).to_string())
    print(f"   median log2 enrichment, discordant minus same-label: {np.median(d) - np.median(s):+.3f} "
          f"[family bootstrap 95% {low:+.3f}, {high:+.3f}]; Mann-Whitney p = {mannwhitneyu(d, s).pvalue:.3g}")
    print("   by sequence identity:")
    print(by_bin.round(3).to_string())
    dd = table[table.arm == "discordant"]
    print("   discordant pairs, where the score gap comes from (mean share of the signed difference):")
    tot = dd.score_difference
    print(pd.DataFrame({"matched": dd.signed_match / tot, "mismatched": dd.signed_mismatch / tot, "gap": dd.signed_gap / tot})
          .median().round(3).to_string())
    print(f"   soluble member scores higher in {(tot > 0).mean():.1%} of {len(dd)} discordant pairs")

    # (c)
    contribs = {ids[i]: contrib[i] for i in needed}
    sequences = {ids[i]: val.sequence[i] for i in needed}
    pos, freq, enrich = position_table(contribs, sequences)
    pos.to_csv(out / "positions.tsv", sep="\t", index=False)
    enrich.T.to_csv(out / "composition_log2_enrichment.tsv", sep="\t")
    positions_figure(pos, enrich, out)
    print("\n(c) top / bottom decile residues by contribution, all proteins in pairs")
    print(pos.groupby("group")[["in_patch", "terminal"]].mean().round(3).to_string())
    print("   log2 amino-acid enrichment vs all residues")
    print(enrich.round(2).to_string())
    print("   disorder / secondary structure: no annotation for NESG in this repository; not reported")
    print("\nCAVEAT:", CAVEAT)
    runs.record(out, {"experiment": "residue_attribution", **vars(args), "verified": True, "probe_C": C,
                      "pairs_discordant": len(discordant), "pairs_same_label": len(same), "proteins": len(needed),
                      "split": "validation", "caveat": CAVEAT})
    print("written to", paths.rel(out))


if __name__ == "__main__":
    main()
