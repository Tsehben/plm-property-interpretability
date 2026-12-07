"""Is the per-residue picture the model's, or an artifact of this one probe?

    python -m experiments.residue_robustness          (from nesg_experiments/; needs the HF token)

Same proteins, maps and alignments as experiments.residue_attribution. Every
direction v below is applied to the same per-residue vectors, c_v[r] = H[r] @ v,
and summarised the same way.

Directions
    main          the probe residue_attribution used (pipeline C, all training rows)
    probe_C       same training rows, every other C in the frozen grid
    probe_fold    pipeline C, one training cv_fold left out each time
    shuffled      pipeline C, training labels permuted (20 seeds): a probe with
                  the same machinery and no solubility to learn
    random        isotropic Gaussian directions in embedding space (100)
    random_scaled Gaussian coefficients in standardised space divided by the
                  feature scale, i.e. shaped like a probe weight (100)

Per direction
    residue_r       median over proteins of the within-protein Pearson r between
                    c_v and c_main (how alike the per-residue maps are)
    composition_r   Pearson r between the 40-number signature (log2 amino-acid
                    enrichment of the top and bottom deciles, as in
                    residue_attribution part c) and main's signature
    charged_r, aromatic_r, kd_r
                    median within-protein r between c_v and a residue being
                    charged (DEKR), aromatic (FWY), or its Kyte-Doolittle value
    mismatch_diff   median log2 mismatch enrichment, discordant minus same-label
    soluble_higher  share of discordant pairs where the soluble member scores higher

A null direction's sign is arbitrary, so the comparisons use |r| for the
shuffled and random kinds.

Reference directions (the comparison that tests the worry: is charge-versus-
greasy simply the dominant axis of residue variation, which ANY meaningful
direction would show?). Probes from experiments.probe_directions.fit_layer on
the same layer, mapped back to embedding space (w_standardised / sd):
    property      log length and signed charge ((K+R-D-E)/L) ridge probes
    family        the 21 eligible Pfam family probes
    related       AGGRESCAN and APR-fraction probes (computed from
                  hydrophobicity-type scales; reported, not used in the key)
    ceiling       the hydrophobicity probe. NOT a control: the property is
                  exactly mean Kyte-Doolittle (GRAVY), so it is the most
                  KD-like direction a probe can learn
    pc            top 5 principal components of the per-residue vectors of
                  the 485 proteins (centred, uncentred projection)

Headline statistic per direction: mean projection per amino acid (a 20-vector
over all residues of the 485 proteins), correlated with the Kyte-Doolittle
scale (aa_kd_r, signed) and with the solubility probe's own 20-vector
(aa_sol_r). aa_profiles.tsv keeps every non-null 20-vector.

Reading key, fixed before running (|r| throughout; signs of PCs and nulls are arbitrary):
    not noise            |aa_kd_r(solubility)| above the 95th percentile of
                         shuffled, of random and of random_scaled
    specific             ALSO above length, charge, PC1 and every family probe
    = dominant axis      |aa_sol_r(PC1)| >= 0.8
    = hydrophobicity     |aa_sol_r(hydrophobicity)| >= 0.8

Decision rule, fixed before looking:
    robust to the probe   probe_C and probe_fold composition_r >= 0.8
    not noise (charged)   main's |charged_r| above the 95th percentile of
                          |charged_r| in shuffled and in random_scaled. This
                          only rules out noise; specificity is the reading key
                          below.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import pfam_probe
from experiments import probe_directions as pdir
from experiments import residue_attribution as ra
from nesg import data, maps, paths, plotting, probes, runs

AA_INDEX = {a: k for k, a in enumerate(ra.AMINO)}
KD_VEC = np.array([ra.KD[a] for a in ra.AMINO])
CHARGED = np.array([a in "DEKR" for a in ra.AMINO], float)
AROMATIC = np.array([a in "FWY" for a in ra.AMINO], float)
NULL_KINDS = ("shuffled", "random", "random_scaled")
ORDER = ["probe_C", "probe_fold", "shuffled", "random", "random_scaled"]
REFERENCE_KINDS = ("ceiling", "related", "property", "family", "pc")


# ------------------------------------------------------------------ summaries of one direction
def prepare(sequences):
    """Per-protein amino-acid indices (unknown letters -> -1)."""
    return [np.array([AA_INDEX.get(a, -1) for a in s]) for s in sequences]


def signature(contribs, aa_idx, decile=0.1):
    """40-vector: log2 enrichment of each amino acid in the top then bottom decile, as ra.position_table."""
    counts = np.zeros((3, 21))
    for c, aa in zip(contribs, aa_idx):
        n = len(c)
        k = max(1, int(round(decile * n)))
        order = np.argsort(c, kind="stable")
        for g, idx in enumerate((order[-k:], order[:k], np.arange(n))):
            counts[g] += np.bincount(aa[idx] + 1, minlength=21)
    freq = counts[:, 1:] / counts.sum(1, keepdims=True)
    return np.log2((freq[:2] + 1e-4) / (freq[2] + 1e-4)).ravel()


def _within_r(x, y):
    x, y = x - x.mean(), y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else np.nan


def residue_r(contribs, reference):
    return float(np.nanmedian([_within_r(c, r) for c, r in zip(contribs, reference)]))


def property_r(contribs, aa_idx, table):
    vals = [_within_r(c[aa >= 0], table[aa[aa >= 0]]) for c, aa in zip(contribs, aa_idx)]
    return float(np.nanmedian(vals))


def mismatch_summary(contrib_of, pair_cols):
    """(median log2 enrichment discordant - same-label, soluble-higher share) for one direction."""
    by = {"discordant": [], "same-label": []}
    gaps = []
    for arm, a, b, cols in pair_cols:
        st = ra.pair_stats(contrib_of[a], contrib_of[b], cols)
        e = st["mismatch_enrichment"]
        if np.isfinite(e) and e > 0:
            by[arm].append(np.log2(e))
        if arm == "discordant":
            gaps.append(st["score_difference"])
    return float(np.median(by["discordant"]) - np.median(by["same-label"])), float(np.mean(np.array(gaps) > 0))


# ------------------------------------------------------------------ directions
def probe_directions(X, y, folds, C, rng, n_shuffled=20):
    """[(kind, setting, probe)] for every probe-based direction; main first."""
    out = [("main", f"C={C:g}", probes.fit_probe(X, y, C=C))]
    out += [("probe_C", f"C={c:g}", probes.fit_probe(X, y, C=c)) for c in probes.C_GRID if not np.isclose(c, C)]
    for f in np.unique(folds):
        keep = folds != f
        out.append(("probe_fold", f"without fold {f}", probes.fit_probe(X[keep], y[keep], C=C)))
    for s in range(n_shuffled):
        out.append(("shuffled", f"seed {s}", probes.fit_probe(X, rng.permutation(y), C=C)))
    return out


def random_directions(scale, norm, rng, n=100):
    d = len(scale)
    iso = rng.normal(size=(n, d))
    shaped = rng.normal(size=(n, d)) / scale
    fix = lambda V: V / np.linalg.norm(V, axis=1, keepdims=True) * norm
    return [("random", f"seed {k}", v) for k, v in enumerate(fix(iso))] + \
           [("random_scaled", f"seed {k}", v) for k, v in enumerate(fix(shaped))]


def aa_profile(p, aa_flat):
    """Mean projection per amino acid (20-vector, ra.AMINO order) over every residue."""
    ok = aa_flat >= 0
    total = np.bincount(aa_flat[ok], weights=p[ok], minlength=20)
    count = np.bincount(aa_flat[ok], minlength=20)
    return total / np.maximum(count, 1)


def reference_directions(dev, layer, X_train, jobs):
    """[(kind, setting, v)] for the property, family and hydrophobicity probes, in embedding space."""
    members = data.load_pfam("raw")
    families = pfam_probe.eligible_families(dev, members)
    fit = pdir.fit_layer(dev, members, families, layer, jobs)
    sd = X_train.std(0) + 1e-8                                   # fit_layer's standardisation
    kind = {"hydrophobicity": "ceiling", "log_length": "property", "charge_proxy": "property",
            "aggregation_Na4vSS": "related", "apr_fraction": "related"}
    out = [(kind[name], name, fit["props"][name]["w"] / sd) for name in pdir.PROPERTIES]
    out += [("family", f, fit["fams"][f]["w"] / sd) for f in families]
    return out


def pc_directions(Hcat, n=5):
    """[(kind, setting, unit v)] for the top principal components of the per-residue vectors."""
    X = Hcat.astype(np.float64)
    mu = X.mean(0)
    cov = (X.T @ X) / len(X) - np.outer(mu, mu)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1][:n]
    share = vals[order] / vals.sum()
    return [("pc", f"PC{k + 1} ({share[k]:.1%} var)", vecs[:, j]) for k, j in enumerate(order)]


# ------------------------------------------------------------------ figure
def robustness_figure(table, out):
    panels = [("residue_r", "per-residue agreement with main\n(within-protein r)"),
              ("composition_r", "amino-acid signature agreement\nwith main (r)"),
              ("charged_r", "correlation with charged residues\n(within-protein |r|)"),
              ("mismatch_diff", "mismatch enrichment,\ndiscordant − same-label (log2)")]
    main = table[table.kind == "main"].iloc[0]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    rng = np.random.default_rng(0)
    for ax, (col, title) in zip(axes, panels):
        for x, kind in enumerate(ORDER):
            v = table.loc[table.kind == kind, col].to_numpy(float)
            if (kind in NULL_KINDS and col != "mismatch_diff") or col == "charged_r":
                v = np.abs(v)
            color = plotting.ORANGE if kind.startswith("probe") else "#9aa1aa"
            ax.scatter(x + rng.uniform(-0.18, 0.18, len(v)), v, s=12, color=color, alpha=0.7, lw=0)
        ref = main[col] if col not in ("residue_r", "composition_r") else 1.0
        if col == "charged_r":
            ref = abs(ref)
        ax.axhline(ref, color="k", lw=1, ls="--")
        ax.set_xticks(range(len(ORDER)), [k.replace("_", "\n") for k in ORDER], fontsize=8)
        ax.set_title(title, fontsize=10)
    axes[0].text(0.01, 0.01, "dashed: main probe\nnulls plotted as |r|", transform=axes[0].transAxes, fontsize=7, va="bottom")
    fig.text(0.01, 0.005, ra.CAVEAT, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    plotting.save(fig, out, "robustness")


def kd_figure(table, out):
    """One bar per meaningful direction; shuffled and random 95% |r| bands behind."""
    keep = table[table.kind.isin(("main",) + REFERENCE_KINDS)].copy()
    rank = {"main": 0, "ceiling": 1, "related": 2, "property": 3, "pc": 4, "family": 5}
    keep["rank"] = keep.kind.map(rank)
    keep = keep.sort_values(["rank", "aa_kd_r"], key=lambda c: c if c.name == "rank" else -c.abs())
    colors = {"main": plotting.ORANGE, "ceiling": plotting.BLUE, "related": "#7fb0dc", "property": plotting.GREY,
              "pc": "#7b52ab", "family": plotting.LIGHT}
    names = [("solubility" if k == "main" else s.split(" (")[0]) for k, s in zip(keep.kind, keep.setting)]
    fig, axes = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True)
    for ax, col, title in ((axes[0], "aa_kd_r", "r(mean projection per amino acid, Kyte-Doolittle)"),
                           (axes[1], "aa_sol_r", "r(mean projection per amino acid, solubility's)")):
        for kind, shade in (("random", "#eceef1"), ("random_scaled", "#e1e4e8"), ("shuffled", "#d3d7dc")):
            q = float(np.quantile(table.loc[table.kind == kind, col].abs(), 0.95))
            ax.axhspan(-q, q, color=shade, zorder=0, lw=0)
        x = np.arange(len(keep))
        ax.bar(x, keep[col], color=[colors[k] for k in keep.kind], zorder=2)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylim(-1.05, 1.05)
        ax.set_ylabel(title, fontsize=9)
    axes[1].set_xticks(np.arange(len(keep)), names, rotation=75, fontsize=7)
    from matplotlib.patches import Patch
    handles = [Patch(color=colors[k], label=l) for k, l in (("main", "solubility"), ("ceiling", "hydrophobicity (ceiling)"),
               ("related", "aggregation / APR"), ("property", "length, signed charge"), ("pc", "residue PCs"),
               ("family", "Pfam family probes"))]
    handles.append(Patch(color="#d3d7dc", label="95% |r| band: shuffled (dark), random (light)"))
    axes[0].legend(handles=handles, fontsize=7, ncol=4, loc="upper right")
    fig.text(0.01, 0.005, ra.CAVEAT, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    plotting.save(fig, out, "kd_profile")


def reading_key(table, close=0.8):
    """The fixed reading key on |aa_kd_r| and |aa_sol_r|."""
    a = table.assign(kd=table.aa_kd_r.abs(), sol=table.aa_sol_r.abs())
    m = float(a.loc[a.kind == "main", "kd"].iloc[0])
    q95 = {k: float(a.loc[a.kind == k, "kd"].quantile(0.95)) for k in NULL_KINDS}
    one = lambda kind, setting: a.loc[(a.kind == kind) & a.setting.str.startswith(setting)]
    rivals = {"length": float(one("property", "log_length").kd.iloc[0]), "charge": float(one("property", "charge_proxy").kd.iloc[0]),
              "PC1": float(one("pc", "PC1").kd.iloc[0]), "best family": float(a.loc[a.kind == "family", "kd"].max())}
    not_noise = all(m > q for q in q95.values())
    specific = not_noise and all(m > v for v in rivals.values())
    pc1 = float(one("pc", "PC1").sol.iloc[0])
    hyd = float(one("ceiling", "hydrophobicity").sol.iloc[0])
    lines = [f"|aa_kd_r| solubility {m:.3f}; null 95th pct: " + ", ".join(f"{k} {v:.3f}" for k, v in q95.items()),
             f"rivals: " + ", ".join(f"{k} {v:.3f}" for k, v in rivals.items())
             + f"; hydrophobicity (ceiling) {float(one('ceiling', 'hydrophobicity').kd.iloc[0]):.3f}",
             f"not noise (beats shuffled and random): {not_noise}",
             f"specific to solubility (also beats length, charge, PC1, every family): {specific}",
             f"close to PC1 (|aa_sol_r| {pc1:.3f} >= {close}): {pc1 >= close}",
             f"close to hydrophobicity (|aa_sol_r| {hyd:.3f} >= {close}): {hyd >= close}"]
    return {"solubility_abs_kd_r": m, "null_q95": q95, "rivals": rivals, "not_noise": not_noise, "specific": specific,
            "pc1_abs_sol_r": pc1, "close_to_pc1": pc1 >= close, "hydrophobicity_abs_sol_r": hyd,
            "close_to_hydrophobicity": hyd >= close, "lines": lines}


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layer", type=int, default=33)
    p.add_argument("--pfam", default="resolved", choices=["resolved", "raw"])
    p.add_argument("--shuffled", type=int, default=20)
    p.add_argument("--random", type=int, default=100)
    p.add_argument("--verify-tolerance", type=float, default=0.02)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--map-revision", default=paths.HF_DATASET_REVISION)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=pfam_probe._available_cpus())
    args = p.parse_args(argv)
    plotting.use_style()
    out = runs.results_folder("residue_attribution") / "robustness"
    out.mkdir(exist_ok=True)
    L, rng = args.layer, np.random.default_rng(args.seed)

    dev = data.load_development()
    train, val = dev[dev.split == "train"], dev[dev.split == "validation"].reset_index(drop=True)
    emb = data.load_embeddings("development")
    C = float(pd.read_csv(paths.TEST_SOL_AUROC, sep="\t").set_index("layer").C[L])
    X, y, folds = emb.rows(train.sha256, L), train.label.to_numpy(), train.cv_fold.to_numpy()

    families = data.families_of(data.load_pfam(args.pfam), val.sha256)
    discordant, same = ra.pairs_by_label(val.label.to_numpy(), families)
    needed = sorted({i for pr in discordant + same for i in pr})
    ids = val.sha256.to_numpy()
    print(f"{len(discordant)} discordant, {len(same)} same-label pairs; {len(needed)} proteins (layer {L}, C {C})", flush=True)

    store = maps.MapStore(revision=args.map_revision)
    with ThreadPoolExecutor(args.workers) as pool:
        H = dict(zip(needed, pool.map(lambda i: store.read_layer(ids[i], L), needed)))
    store.save_index()

    print("fitting probe directions ...", flush=True)
    fitted = probe_directions(X, y, folds, C, rng, args.shuffled)
    check = needed[:20]
    pooled = emb.rows(ids[check], L)
    dirs, worst, dropped = [], 0.0, []
    for kind, setting, probe in fitted:
        w, const = ra.decomposition(probe)
        got = np.array([(H[i] @ w).mean() + const for i in check])
        diff = float(np.abs(got - probe.decision_function(pooled)).max())
        if diff > args.verify_tolerance:
            if kind == "main":
                print(f"FAILED: the main probe's decomposition is off by {diff:.4f}. Stopping.")
                runs.record(out, {"experiment": "residue_robustness", **vars(args), "verified": False, "worst": diff})
                return
            dropped.append(f"{kind} {setting} ({diff:.3f})")      # large weights amplify float16 rounding
            continue
        worst = max(worst, diff)
        dirs.append((kind, setting, w))
    print(f"probes decompose: largest difference {worst:.2e}"
          + (f"; dropped (above tolerance): {', '.join(dropped)}" if dropped else ""), flush=True)
    main_w = dirs[0][2]
    dirs += random_directions(fitted[0][2][0].scale_, np.linalg.norm(main_w), rng, args.random)
    print("fitting reference probes (properties, families) ...", flush=True)
    dirs += [(k, s_, v / np.linalg.norm(v) * np.linalg.norm(main_w))
             for k, s_, v in reference_directions(dev, L, X, args.jobs)]

    # project everything at once
    lengths = [len(H[i]) for i in needed]
    Hcat = np.concatenate([H[i].astype(np.float32) for i in needed])
    dirs += [(k, s_, v * np.linalg.norm(main_w)) for k, s_, v in pc_directions(Hcat)]
    V = np.stack([v for _, _, v in dirs], axis=1).astype(np.float32)
    P = Hcat @ V
    splits = np.cumsum(lengths)[:-1]
    aa_idx = prepare([val.sequence[i] for i in needed])
    al = ra.aligner()
    pos = {i: k for k, i in enumerate(needed)}
    pair_cols = [(arm, pos[a], pos[b], ra.columns(al, val.sequence[a], val.sequence[b]))
                 for arm, prs in (("discordant", discordant), ("same-label", same)) for a, b in prs]

    main_c = np.split(P[:, 0], splits)
    main_sig = signature(main_c, aa_idx)
    aa_flat = np.concatenate(aa_idx)
    main_prof = aa_profile(P[:, 0], aa_flat)
    rows, sigs, profiles = [], {}, {}
    for k, (kind, setting, _) in enumerate(dirs):
        c = np.split(P[:, k], splits)
        sig = signature(c, aa_idx)
        prof = aa_profile(P[:, k], aa_flat)
        if kind in ("main", "probe_C", "probe_fold"):
            sigs[f"{kind} {setting}"] = sig
        if kind not in NULL_KINDS:
            profiles[f"{kind} {setting}"] = prof
        md, sh = mismatch_summary(c, pair_cols)
        rows.append({"kind": kind, "setting": setting,
                     "aa_kd_r": float(np.corrcoef(prof, KD_VEC)[0, 1]),
                     "aa_sol_r": float(np.corrcoef(prof, main_prof)[0, 1]),
                     "residue_r": residue_r(c, main_c),
                     "composition_r": float(np.corrcoef(sig, main_sig)[0, 1]),
                     "charged_r": property_r(c, aa_idx, CHARGED), "aromatic_r": property_r(c, aa_idx, AROMATIC),
                     "kd_r": property_r(c, aa_idx, KD_VEC), "mismatch_diff": md, "soluble_higher": sh})
        if k % 25 == 0:
            print(f"  {k + 1}/{len(dirs)} directions", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "directions.tsv", sep="\t", index=False)
    labels = [f"{g}_{a}" for g in ("top", "bottom") for a in ra.AMINO]
    pd.DataFrame(sigs, index=labels).to_csv(out / "probe_signatures.tsv", sep="\t")
    pd.DataFrame(profiles, index=list(ra.AMINO)).to_csv(out / "aa_profiles.tsv", sep="\t")
    robustness_figure(table[~table.kind.isin(REFERENCE_KINDS)], out)
    kd_figure(table, out)

    # report
    show = table.copy()
    for col in ("aa_kd_r", "aa_sol_r", "residue_r", "composition_r", "charged_r", "aromatic_r", "kd_r"):
        show.loc[show.kind.isin(NULL_KINDS), col] = show.loc[show.kind.isin(NULL_KINDS), col].abs()
    summary = show.groupby("kind", sort=False)[["aa_kd_r", "aa_sol_r", "residue_r", "composition_r", "charged_r", "aromatic_r", "kd_r",
                                                 "mismatch_diff", "soluble_higher"]].median()
    summary.insert(0, "n", show.groupby("kind", sort=False).size())
    summary.to_csv(out / "summary.tsv", sep="\t")
    print("\nmedians by kind (shuffled / random: |r|)")
    print(summary.round(3).to_string())

    m = table[table.kind == "main"].iloc[0]
    probe_rows = table[table.kind.isin(["probe_C", "probe_fold"])]
    robust = bool((probe_rows.composition_r >= 0.8).all())
    pct = {k: float((show.loc[show.kind == k, "charged_r"] < abs(m.charged_r)).mean()) for k in ("shuffled", "random_scaled")}
    specific = all(v >= 0.95 for v in pct.values())
    print(f"\nrobust to the probe (every probe_C / probe_fold composition_r >= 0.8): {robust} "
          f"(lowest {probe_rows.composition_r.min():.2f}, {probe_rows.loc[probe_rows.composition_r.idxmin(), 'setting']})")
    print(f"charged-residue pattern above shuffled / random (main |charged_r| {abs(m.charged_r):.3f} above 95% of them): {specific} "
          f"(percentile: shuffled {pct['shuffled']:.0%}, random_scaled {pct['random_scaled']:.0%})")
    key = reading_key(table)
    print("\nheadline: r(mean projection per amino acid, Kyte-Doolittle) and r with solubility's 20-vector")
    print(table[~table.kind.isin(NULL_KINDS + ("probe_C", "probe_fold"))][["kind", "setting", "aa_kd_r", "aa_sol_r"]]
          .round(3).to_string(index=False))
    print("\nREADING KEY (fixed before running)")
    for line in key["lines"]:
        print("  " + line)
    print("\nCAVEAT:", ra.CAVEAT)
    runs.record(out, {"experiment": "residue_robustness", **vars(args), "probe_C": C, "verified": True,
                      "worst_decomposition_difference": worst, "directions": len(dirs),
                      "reading_key": {k: v for k, v in key.items() if k != "lines"},
                      "robust_to_probe": robust, "charged_pattern_beats_noise": specific, "null_percentiles": pct,
                      "caveat": ra.CAVEAT})
    print("written to", paths.rel(out))


if __name__ == "__main__":
    main()
