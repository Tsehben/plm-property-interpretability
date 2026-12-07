"""Do the per-residue contributions line up with predicted structure?

    python -m experiments.residue_structure          (from nesg_experiments/; local, seconds)

Joins results/residue_attribution/residues.tsv.gz (c[r]) with
results/residue_attribution/structure/residue_structure.tsv.gz (ESMFold pLDDT,
DSSP secondary structure, relative solvent accessibility; from
experiments.fold_structures). Outputs in results/residue_attribution/structure/.

SANITY FIRST (written to sanity.tsv; stops if any fails, because a broken
structure pipeline would make everything below meaningless):
    structures for >= 95% of the proteins, sequences identical
    hydrophobic residues (I L V F) more buried than charged ones (K R D E)
    helix + strand between 30% and 85% of residues

Every comparison is made on
    adj = c - (protein mean of c) - (amino-acid mean of that)
i.e. the part of a residue's contribution not explained by its protein's
offset or by its amino acid (the 48% "context" share of residue_variance).
Groups:
    ss          H helix, E strand, L loop
    exposure    buried (RSA < 0.2) or exposed
    confidence  pLDDT < 50 (likely disordered), 50-70, >= 70
Intervals: 95% bootstrap over proteins (1000 resamples).

Two specific questions:
    exposed hydrophobics   for I L V F M W Y C: adj exposed minus buried. The
                           aggregation story predicts exposed hydrophobics push
                           toward insoluble (negative).
    termini vs disorder    the first and last 20 residues pushed toward soluble.
                           Is that the ends being disordered? adj for termini
                           and core, split by pLDDT < 70 and >= 70.

Variance: R^2 of the additive model c ~ aa + protein, then adding ss +
exposure + confidence. The gain is how much of the context share predicted
structure accounts for.

Reading key, fixed before looking:
    gain >= 0.05                structure explains part of the context share
    gain < 0.02                 predicted structure does not explain it
    otherwise                   report, no verdict
    a group difference counts only if its 95% interval excludes 0 AND
    |difference| >= 0.25 (about a tenth of the SD of c)
CAVEAT: ESMFold is built on ESM-2, so its structures are not independent of
the representations being explained.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import residue_attribution as ra
from nesg import paths, plotting, runs

HYDROPHOBIC = list("ILVFMWYC")
GROUPS = {"ss": ["H", "E", "L"], "exposure": ["buried", "exposed"], "confidence": ["<50", "50-70", ">=70"]}
CAVEAT = ra.CAVEAT + " Structures are ESMFold predictions (built on ESM-2), not independent measurements."


def load(base):
    c = pd.read_csv(base / "residues.tsv.gz", sep="\t", keep_default_na=False)
    s = pd.read_csv(base / "structure" / "residue_structure.tsv.gz", sep="\t", keep_default_na=False)
    return c, s


def sanity(c, s):
    t = c.merge(s, on=["sha256", "position"], suffixes=("", "_s"))
    cover = s.sha256.nunique() / c.sha256.nunique()
    same = bool((t.aa == t.aa_s).all())
    buried = lambda aas: float(t.loc[t.aa.isin(aas), "rsa"].mean())
    hyd, chg = buried(list("ILVF")), buried(list("KRDE"))
    ordered = float(t.ss.isin(["H", "E"]).mean())
    checks = pd.DataFrame([
        ("proteins with structures", cover, cover >= 0.95),
        ("sequences identical", float(same), same),
        ("mean RSA hydrophobic (ILVF)", hyd, hyd < chg),
        ("mean RSA charged (KRDE)", chg, hyd < chg),
        ("helix + strand share", ordered, 0.30 <= ordered <= 0.85)], columns=["check", "value", "ok"])
    return t, checks


def annotate(t):
    t = t[t.aa.isin(list(ra.AMINO))].copy()
    cc = t.c - t.groupby("sha256").c.transform("mean")
    t["adj"] = cc - cc.groupby(t.aa).transform("mean")
    t["exposure"] = np.where(t.rsa < 0.2, "buried", "exposed")
    t["confidence"] = pd.cut(t.plddt, [-np.inf, 50, 70, np.inf], right=False, labels=["<50", "50-70", ">=70"]).astype(str)
    n = t.groupby("sha256").position.transform("max")
    t["terminal"] = (t.position <= 20) | (t.position > n - 20)
    return t


def protein_bootstrap(t, mask_a, mask_b=None, n=1000, seed=0):
    """Mean adj in mask_a (minus mask_b if given), and its 95% interval over protein resamples."""
    prots = t.sha256.to_numpy()
    codes, uniq = pd.factorize(prots)
    def sums(mask):
        return (np.bincount(codes[mask], t.adj.to_numpy()[mask], len(uniq)), np.bincount(codes[mask], minlength=len(uniq)))
    sa, na = sums(np.asarray(mask_a))
    sb, nb = sums(np.asarray(mask_b)) if mask_b is not None else (None, None)
    stat = lambda w: (w @ sa / max(w @ na, 1)) - ((w @ sb / max(w @ nb, 1)) if sb is not None else 0.0)
    rng = np.random.default_rng(seed)
    boot = [stat(np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))) for _ in range(n)]
    return float(stat(np.ones(len(uniq)))), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)), int((na > 0).sum())


def group_table(t):
    rows = []
    for col, levels in GROUPS.items():
        for lv in levels:
            m = (t[col] == lv).to_numpy()
            est, lo, hi, prots = protein_bootstrap(t, m)
            rows.append({"feature": col, "group": lv, "residues": int(m.sum()), "share": float(m.mean()),
                         "mean_adj": est, "ci_low": lo, "ci_high": hi, "mean_c": float(t.c[m].mean())})
    return pd.DataFrame(rows)


def hydrophobic_table(t):
    rows = []
    for a in HYDROPHOBIC + ["all hydrophobic"]:
        aa = t.aa.isin(HYDROPHOBIC) if a == "all hydrophobic" else (t.aa == a)
        exp, bur = (aa & (t.exposure == "exposed")).to_numpy(), (aa & (t.exposure == "buried")).to_numpy()
        est, lo, hi, _ = protein_bootstrap(t, exp, bur)
        rows.append({"aa": a, "exposed": int(exp.sum()), "buried": int(bur.sum()),
                     "exposed_minus_buried": est, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def termini_table(t):
    rows = []
    for conf, cm in (("pLDDT < 70", t.plddt < 70), ("pLDDT >= 70", t.plddt >= 70)):
        for where, wm in (("terminal", t.terminal), ("core", ~t.terminal)):
            m = (cm & wm).to_numpy()
            est, lo, hi, _ = protein_bootstrap(t, m)
            rows.append({"confidence": conf, "where": where, "residues": int(m.sum()), "mean_adj": est,
                         "ci_low": lo, "ci_high": hi})
    for conf, cm in (("pLDDT < 70", t.plddt < 70), ("pLDDT >= 70", t.plddt >= 70)):
        est, lo, hi, _ = protein_bootstrap(t, (cm & t.terminal).to_numpy(), (cm & ~t.terminal).to_numpy())
        rows.append({"confidence": conf, "where": "terminal minus core", "residues": np.nan, "mean_adj": est,
                     "ci_low": lo, "ci_high": hi})
    rows.append({"confidence": "all", "where": "share of terminal residues with pLDDT < 70",
                 "residues": int(t.terminal.sum()), "mean_adj": float((t.plddt[t.terminal] < 70).mean()),
                 "ci_low": np.nan, "ci_high": np.nan})
    rows.append({"confidence": "all", "where": "share of core residues with pLDDT < 70",
                 "residues": int((~t.terminal).sum()), "mean_adj": float((t.plddt[~t.terminal] < 70).mean()),
                 "ci_low": np.nan, "ci_high": np.nan})
    return pd.DataFrame(rows)


def additive_r2(y, factors, tol=1e-10, max_iter=500):
    """R^2 of y ~ sum of categorical factors, by backfitting."""
    codes = [pd.factorize(f)[0] for f in factors]
    counts = [np.bincount(c) for c in codes]
    r0 = y - y.mean()
    fits = [np.zeros_like(r0) for _ in codes]
    total, prev = (r0 ** 2).sum(), np.inf
    for _ in range(max_iter):
        for k, c in enumerate(codes):
            partial = r0 - sum(f for j, f in enumerate(fits) if j != k)
            fits[k] = (np.bincount(c, partial, len(counts[k])) / counts[k])[c]
        sse = ((r0 - sum(fits)) ** 2).sum()
        if prev - sse < tol * total:
            break
        prev = sse
    return float(1 - sse / total)


def variance_table(t):
    y = t.c.to_numpy(float)
    base = [t.aa.to_numpy(), t.sha256.to_numpy()]
    r_base = additive_r2(y, base)
    rows = [("aa + protein", r_base)]
    for col in GROUPS:
        rows.append((f"aa + protein + {col}", additive_r2(y, base + [t[col].to_numpy()])))
    r_all = additive_r2(y, base + [t[c].to_numpy() for c in GROUPS])
    rows.append(("aa + protein + ss + exposure + confidence", r_all))
    out = pd.DataFrame(rows, columns=["model", "r2"])
    out["gain_over_aa_protein"] = out.r2 - r_base
    return out


def counts_ok(est, lo, hi, threshold=0.25):
    return bool((lo > 0 or hi < 0) and abs(est) >= threshold)


def figure(groups, hyd, term, out):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), gridspec_kw={"width_ratios": [3, 2, 3, 9]})
    for ax, col in zip(axes[:3], GROUPS):
        g = groups[groups.feature == col]
        x = np.arange(len(g))
        ax.bar(x, g.mean_adj, color=plotting.BLUE, alpha=0.8)
        ax.errorbar(x, g.mean_adj, yerr=[g.mean_adj - g.ci_low, g.ci_high - g.mean_adj], fmt="none", color="k", lw=1)
        ax.set_xticks(x, [f"{lv}\n{s:.0%}" for lv, s in zip(g.group, g.share)], fontsize=8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(col, fontsize=10)
    axes[0].set_ylabel("mean c, protein and amino acid removed\n(+ = toward soluble)", fontsize=9)
    ax = axes[3]
    x = np.arange(len(hyd))
    ax.bar(x, hyd.exposed_minus_buried, color=plotting.ORANGE, alpha=0.85)
    ax.errorbar(x, hyd.exposed_minus_buried, yerr=[hyd.exposed_minus_buried - hyd.ci_low, hyd.ci_high - hyd.exposed_minus_buried],
                fmt="none", color="k", lw=1)
    ax.set_xticks(x, [a.replace("all hydrophobic", "all") for a in hyd.aa], fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title("hydrophobic residues: exposed minus buried", fontsize=10)
    lims = [min(a.get_ylim()[0] for a in axes), max(a.get_ylim()[1] for a in axes)]
    for a in axes:
        a.set_ylim(lims)
    fig.text(0.01, 0.005, CAVEAT, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    plotting.save(fig, out, "residue_structure")


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args(argv)
    plotting.use_style()
    base = runs.results_folder("residue_attribution")
    out = base / "structure"
    (out / "analysis").mkdir(parents=True, exist_ok=True)
    c, s = load(base)
    t, checks = sanity(c, s)
    checks.to_csv(out / "sanity.tsv", sep="\t", index=False)
    print("SANITY")
    print(checks.round(3).to_string(index=False))
    if not checks.ok.all():
        print("\nFAILED: the structure features look wrong; nothing below would be valid. Stopping.")
        runs.record(out / "analysis", {"experiment": "residue_structure", "sanity": False})
        return
    t = annotate(t)
    groups, hyd, term, var = group_table(t), hydrophobic_table(t), termini_table(t), variance_table(t)
    for name, table in (("by_structure", groups), ("hydrophobic_exposure", hyd), ("termini_disorder", term),
                        ("variance_structure", var)):
        table.to_csv(out / f"{name}.tsv", sep="\t", index=False)
    figure(groups, hyd, term, out)

    pd.set_option("display.width", 200)
    print(f"\n{len(t):,} residues, {t.sha256.nunique()} proteins")
    print("\n1. mean contribution after removing protein and amino acid (adj), 95% protein bootstrap")
    print(groups.round(3).to_string(index=False))
    print("\n2. hydrophobic residues, exposed minus buried (adj)")
    print(hyd.round(3).to_string(index=False))
    print("\n3. termini and disorder (adj)")
    print(term.round(3).to_string(index=False))
    print("\n4. variance of c explained")
    print(var.round(3).to_string(index=False))

    gain = float(var.gain_over_aa_protein.iloc[-1])
    verdict = ("structure explains part of the context share" if gain >= 0.05 else
               "predicted structure does not explain the context share" if gain < 0.02 else "in between: no verdict")
    diffs = {"helix - loop": (t.ss == "H", t.ss == "L"), "strand - loop": (t.ss == "E", t.ss == "L"),
             "exposed - buried": (t.exposure == "exposed", t.exposure == "buried"),
             "pLDDT<50 - pLDDT>=70": (t.confidence == "<50", t.confidence == ">=70")}
    counted = {}
    print("\nREADING KEY (fixed before looking)")
    print(f"  variance gain from structure {gain:.3f}: {verdict}")
    for name, (a, b) in diffs.items():
        est, lo, hi, _ = protein_bootstrap(t, a.to_numpy(), b.to_numpy())
        counted[name] = {"difference": est, "ci": [lo, hi], "counts": counts_ok(est, lo, hi)}
        print(f"  {name}: {est:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'counts' if counted[name]['counts'] else 'does not count'}")
    allh = hyd.iloc[-1]
    hc = counts_ok(allh.exposed_minus_buried, allh.ci_low, allh.ci_high)
    print(f"  exposed hydrophobics (all): {allh.exposed_minus_buried:+.3f} [{allh.ci_low:+.3f}, {allh.ci_high:+.3f}] -> "
          f"{'counts' if hc else 'does not count'}")
    print("\nCAVEAT:", CAVEAT)
    runs.record(out / "analysis", {"experiment": "residue_structure", "sanity": True, "residues": len(t),
                                   "variance_gain": gain, "verdict": verdict, "differences": counted,
                                   "exposed_hydrophobics": {"difference": float(allh.exposed_minus_buried), "counts": hc},
                                   "caveat": CAVEAT})
    print("written to", paths.rel(out))


if __name__ == "__main__":
    main()
