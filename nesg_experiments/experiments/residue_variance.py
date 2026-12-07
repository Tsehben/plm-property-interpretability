"""How much of a residue's contribution is its amino acid, its protein, or its context?

    python -m experiments.residue_variance          (from nesg_experiments/; local, seconds)

Outputs in results/residue_attribution/variance/.

Reads results/residue_attribution/residues.tsv.gz (one row per residue: sha256,
position, aa, c = H[r] @ w, written by experiments.residue_attribution) and
splits the variance of c over all residues of the 485 proteins:

    amino acid   one-way eta^2 of c on amino-acid type (is it a lookup?)
    protein      one-way eta^2 of c on protein (the whole-protein offset)
    both         R^2 of the additive model c ~ aa + protein (fit exactly by
                 backfitting); residual = 1 - R^2 = context (within type and
                 within protein, including aa x protein interaction)

The two factors are crossed and unbalanced, so their one-way shares overlap.
Reported: one-way shares, unique shares (R^2_both minus the other factor's
one-way share), the overlap, and the residual.

Per amino acid: n, mean, quartiles and IQR of c, and the IQR after removing
each protein's mean (context spread with the whole-protein offset taken out).

Reading key, fixed before looking. "Amino-acid share" is the one-way eta^2,
the most generous measure of "it's a lookup":
    > 0.60                                  close to a per-residue lookup;
                                            Finding 1 becomes puzzling: rethink
    < 0.40 and protein share >= 0.20        the findings fit: context plus
                                            whole-protein offset; Finding 2 is a
                                            correlation, not a mechanism
    otherwise                               report the numbers, no verdict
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


def eta2(c, groups):
    """Share of the variance of c explained by group means."""
    total = ((c - c.mean()) ** 2).sum()
    means = pd.Series(c).groupby(groups).transform("mean").to_numpy()
    return float(((means - c.mean()) ** 2).sum() / total)


def additive_r2(c, a, b, tol=1e-12, max_iter=1000):
    """R^2 of c ~ a + b (two categorical factors), by backfitting to convergence."""
    a, b = pd.factorize(a)[0], pd.factorize(b)[0]
    resid = c - c.mean()
    fa, fb = np.zeros_like(c), np.zeros_like(c)
    total = (resid ** 2).sum()
    prev = np.inf
    for _ in range(max_iter):
        r = resid - fb
        fa = (np.bincount(a, r) / np.bincount(a))[a]
        r = resid - fa
        fb = (np.bincount(b, r) / np.bincount(b))[b]
        sse = ((resid - fa - fb) ** 2).sum()
        if prev - sse < tol * total:
            break
        prev = sse
    return float(1 - sse / total)


def components(table):
    c, aa, prot = table.c.to_numpy(float), table.aa.to_numpy(), table.sha256.to_numpy()
    e_aa, e_prot, both = eta2(c, aa), eta2(c, prot), additive_r2(c, aa, prot)
    rows = [("amino acid (one-way)", e_aa), ("protein (one-way)", e_prot),
            ("amino acid, unique", both - e_prot), ("protein, unique", both - e_aa),
            ("overlap (aa and protein)", e_aa + e_prot - both), ("aa + protein (additive)", both),
            ("residual: context", 1 - both)]
    return pd.DataFrame(rows, columns=["component", "share_of_variance"])


def aa_spread(table):
    centred = table.c - table.groupby("sha256").c.transform("mean")
    t = table.assign(centred=centred)
    g = t.groupby("aa")
    out = pd.DataFrame({"n": g.size(), "mean": g.c.mean(), "q25": g.c.quantile(0.25), "median": g.c.median(),
                        "q75": g.c.quantile(0.75)})
    out["iqr"] = out.q75 - out.q25
    out["iqr_within_protein"] = g.centred.quantile(0.75) - g.centred.quantile(0.25)
    out["mean_within_protein"] = g.centred.mean()
    return out.reindex([a for a in ra.AMINO if a in out.index]).sort_values("mean", ascending=False)


def verdict(e_aa, e_prot):
    if e_aa > 0.60:
        return "aa share > 0.60: close to a per-residue lookup; Finding 1 is puzzling, not reconciled. Rethink."
    if e_aa < 0.40 and e_prot >= 0.20:
        return ("aa share < 0.40 and protein share >= 0.20: the findings fit. Most variation is context and "
                "whole-protein offset; Finding 2 is a correlation, not a mechanism.")
    return "in between: numbers reported, no verdict."


def spread_figure(table, spread, out):
    order = list(spread.index)
    centred = table.c - table.groupby("sha256").c.transform("mean")
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=False)
    for ax, values, title in ((axes[0], table.c, "c[r]"), (axes[1], centred, "c[r] minus its protein's mean")):
        data = [values[table.aa == a].to_numpy() for a in order]
        ax.boxplot(data, tick_labels=order, showfliers=False, whis=(5, 95),
                   medianprops={"color": plotting.ORANGE}, boxprops={"color": plotting.GREY})
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{title} by amino acid (box: IQR, whiskers: 5-95%)", fontsize=10)
    fig.text(0.01, 0.005, ra.CAVEAT, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    plotting.save(fig, out, "aa_spread")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--residues", default=None, help="default: results/residue_attribution/residues.tsv.gz")
    args = p.parse_args(argv)
    plotting.use_style()
    base = runs.results_folder("residue_attribution")
    src = args.residues or (base / "residues.tsv.gz")
    out = base / "variance"
    out.mkdir(exist_ok=True)
    table = pd.read_csv(src, sep="\t", keep_default_na=False)
    table = table[table.aa.isin(list(ra.AMINO))]
    print(f"{len(table):,} residues, {table.sha256.nunique()} proteins, variance of c {table.c.var():.4f}")

    comp = components(table)
    comp.to_csv(out / "variance_components.tsv", sep="\t", index=False)
    spread = aa_spread(table)
    spread.to_csv(out / "aa_spread.tsv", sep="\t")
    spread_figure(table, spread, out)

    print("\nshare of the variance of c[r]")
    print(comp.round(3).to_string(index=False))
    print("\nper amino acid (sorted by mean c)")
    print(spread.round(3).to_string())
    e_aa, e_prot = comp.share_of_variance[0], comp.share_of_variance[1]
    v = verdict(e_aa, e_prot)
    print("\nREADING KEY (fixed before looking):", v)
    print("\nCAVEAT:", ra.CAVEAT)
    runs.record(out, {"experiment": "residue_variance", "residues": len(table),
                                   "proteins": int(table.sha256.nunique()),
                                   "components": dict(zip(comp.component, comp.share_of_variance)), "verdict": v})
    print("written to", paths.rel(out))


if __name__ == "__main__":
    main()
