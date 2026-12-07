"""SAE features at the residue level: which carry the solubility score, and can property features be ablated?

    python -m experiments.sae_residue            (from nesg_experiments/; CPU; HF token; see cluster/sae_residue.sbatch)

Layer 33 by default, the solubility probe of experiments.residue_attribution
(pipeline C, all training rows). InterProt SAE, reference normalisation.

PART 1 — EXACT SPLIT OF THE PER-RESIDUE CONTRIBUTION ACROSS SAE FEATURES
The SAE reconstructs each residue vector as
    H[r] = sum_f a_f[r] d_f + std_r * b_pre + mu_r + err[r]        a_f[r] = std_r * latent_f[r]
so, with the probe's weight w (c[r] = H[r] . w),
    c[r] = sum_f a_f[r] (d_f . w) + std_r (b_pre . w) + mu_r sum(w) + err[r] . w
exactly. Per feature, on the 485 validation proteins of residue_attribution:
    variance_share      cov(term_f, c) / var(c); the shares of all terms sum to 1
    score_contribution  mean over proteins of S[p,f] (d_f . w): what the
                        feature adds to the probe score
    gap_share           share of the mean soluble-minus-insoluble score gap
                        over the discordant pairs of residue_attribution
and what the feature fires on: amino-acid enrichment, mean Kyte-Doolittle of
the residues it fires on, share within 20 residues of a terminus, share in a
hydrophobic patch. Without retraining, removing feature f changes every score
by exactly -S[p,f] (d_f . w): ablation without a refit IS this attribution.

PART 2 — PROPERTY ABLATION (protein level, global removal)
Features are SELECTED on residues of a random subset of training proteins
(default 600), by the correlation across residues of a_f[r] with
    hydrophobicity   the residue's Kyte-Doolittle value
    charge           the residue's signed charge (K, R +1; D, E -1)
    solubility       (positive control) the feature's variance_share of c on
                     the training residues
Top N (5, 10, 25, 50, 100) are removed from EVERY protein's pooled vector,
    pooled' = pooled - S[:, F] @ w_dec[F]
(the same edit for all proteins, so no family-specific mark). Readouts on the
validation split:
    protein property   hydrophobicity (GRAVY) and signed charge, ridge refit
                       on edited training proteins (alpha fixed on unedited), R^2
    residue property   the residue's Kyte-Doolittle value / signed charge from
                       its edited residue vector (ridge on sampled training
                       residues, R^2 on sampled validation residues)
    solubility         AUROC of the original probe (no refit) and of a probe
                       refit on edited training proteins (same C)
Controls at every N: 20 random feature sets removing the same share of the
vector (norm-matched, nesg.conditional.draw_norm_matched_global) and 3 sets
selected against residue values shuffled within each protein.

Reading key, fixed before looking:
    property removed       judged separately at the protein level and the
                           residue level: refit R^2 of the arm's property at
                           least 0.10 below the random mean AND below every
                           random draw
    positive control       solubility arm: refit solubility AUROC below every
                           random draw and 0.02 below their mean at some N;
                           if it fails, no solubility reading is possible
    solubility depends     only read where the property was removed (at either
                           level, saying which): refit solubility AUROC below
                           every random draw and at least 0.02 below their mean
    part 1 is readable     only if the reconstruction-error term carries less
                           than half of var(c)
    otherwise              the SAE features could not remove the property, or
                           solubility does not need them: say which
CAVEAT: a_f[r] is computed from H[r], which is contextualised by the whole
sequence; a feature that fires on lysines need not be "about" lysine.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.metrics import roc_auc_score

from experiments import probe_directions as pdir
from experiments import residue_attribution as ra
from nesg import conditional, data, features, maps, paths, plotting, probes, runs
from nesg import sae as sae_module

AMINO = ra.AMINO
AA_INDEX = {a: k for k, a in enumerate(AMINO)}
KD = np.array([ra.KD[a] for a in AMINO])
CHARGE = np.array([{"K": 1, "R": 1, "D": -1, "E": -1}.get(a, 0) for a in AMINO], float)
DOSES = (5, 10, 25, 50, 100)
RESIDUE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
CAVEAT = ("a_f[r] is computed from H[r], which is contextualised by the whole sequence; a feature that fires on "
          "lysines need not be about lysine.")


# ------------------------------------------------------------------ encoding
def encode_protein(sae, x, k):
    """Sparse SAE code of one protein: (idx (r, k) int, val (r, k) = std * latent, std (r,), mu (r,))."""
    latents, mu, std = sae_module.encode(sae, x)
    top = torch.topk(latents, k=k, dim=-1)
    val = (top.values * std).numpy()
    return top.indices.numpy().astype(np.int32), val, std[:, 0].numpy(), mu[:, 0].numpy()


class Accumulator:
    """Per-feature sums over residues for one set of proteins (streaming)."""

    def __init__(self, n_features, n_props):
        F = n_features
        self.n, self.c1, self.c2 = 0, 0.0, 0.0
        self.t1, self.tc = np.zeros(F), np.zeros(F)                      # term_f, term_f * c
        self.other = {k: np.zeros(2) for k in ("bias", "mu", "err")}     # sum, sum * c
        self.a1, self.a2 = np.zeros(F), np.zeros(F)                      # a_f, a_f^2
        self.ap = np.zeros((n_props, F))                                 # a_f * p_k
        self.p1, self.p2 = np.zeros(n_props), np.zeros(n_props)
        self.fire, self.aa = np.zeros(F), np.zeros((F, 20))
        self.kd, self.term, self.patch = np.zeros(F), np.zeros(F), np.zeros(F)

    def add(self, idx, val, std, mu, c, dw, bias_w, sum_w, props, aa, terminal, patch):
        r = len(c)
        flat_i, flat_v = idx.ravel(), val.ravel()
        rep = lambda v: np.repeat(v, idx.shape[1])
        term = flat_v * dw[flat_i]
        np.add.at(self.t1, flat_i, term)
        np.add.at(self.tc, flat_i, term * rep(c))
        b, m = std * bias_w, mu * sum_w
        err = c - term.reshape(r, -1).sum(1) - b - m
        for k, v in (("bias", b), ("mu", m), ("err", err)):
            self.other[k] += [v.sum(), (v * c).sum()]
        self.n += r
        self.c1 += c.sum()
        self.c2 += (c * c).sum()
        np.add.at(self.a1, flat_i, flat_v)
        np.add.at(self.a2, flat_i, flat_v ** 2)
        for k in range(props.shape[0]):
            np.add.at(self.ap[k], flat_i, flat_v * rep(props[k]))
        self.p1 += props.sum(1)
        self.p2 += (props ** 2).sum(1)
        on = flat_v > 0
        fi = flat_i[on]
        np.add.at(self.fire, fi, 1)
        ok = rep(aa)[on] >= 0
        np.add.at(self.aa, (fi[ok], rep(aa)[on][ok]), 1)
        np.add.at(self.kd, fi[ok], KD[rep(aa)[on][ok]])
        np.add.at(self.term, fi, rep(terminal.astype(float))[on])
        np.add.at(self.patch, fi, rep(patch.astype(float))[on])
        return err

    def variance_shares(self):
        var = self.c2 / self.n - (self.c1 / self.n) ** 2
        cov = lambda s, sc: sc / self.n - (s / self.n) * (self.c1 / self.n)
        feat = cov(self.t1, self.tc) / var
        other = {k: float(cov(*v) / var) for k, v in self.other.items()}
        return feat, other

    def correlations(self):
        """(n_props, F) Pearson r of a_f with each residue property."""
        n = self.n
        num = n * self.ap - self.p1[:, None] * self.a1[None, :]
        den = np.sqrt(np.maximum(n * self.a2 - self.a1 ** 2, 0))[None, :] * np.sqrt(n * self.p2 - self.p1 ** 2)[:, None]
        return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


# ------------------------------------------------------------------ ridge helpers
def ridge_fit(X, y, alpha):
    mx, my = X.mean(0), y.mean()
    Xc = X - mx
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - my))
    return lambda Z: (Z - mx) @ w + my


def r2(y, pred):
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def choose_alpha(X, y, alphas, seed=0):
    """Alpha by a single 80/20 split of the training rows."""
    rng = np.random.default_rng(seed)
    hold = rng.random(len(y)) < 0.2
    return max(alphas, key=lambda a: r2(y[hold], ridge_fit(X[~hold], y[~hold], a)(X[hold])))


# ------------------------------------------------------------------ ablation readouts
def make_readout(X, train, val, y, props, C, probe, res):
    """Closure: feature set -> readout dict. X: pooled (dev order); res: sampled residue data."""
    sd = X[train].std(0) + 1e-8
    mean = X[train].mean(0)
    Z = lambda M: (M - mean) / sd
    ok = {k: np.isfinite(v) for k, v in props.items()}          # a few sequences lack the properties
    prop_alpha = {k: choose_alpha(Z(X[train & ok[k]]), v[train & ok[k]], pdir.ALPHAS) for k, v in props.items()}
    rsd = res["H_train"].std(0) + 1e-8
    rZ = lambda M: M / rsd
    res_alpha = {k: choose_alpha(rZ(res["H_train"]), res[f"{k}_train"], RESIDUE_ALPHAS) for k in ("kd", "charge")}

    def readout(F, S, w_dec):
        F = np.asarray(F, int)
        Xe = X - (S[:, F] @ w_dec[F] if len(F) else 0.0)
        out = {}
        for k, v in props.items():
            tr, va = train & ok[k], val & ok[k]
            out[f"protein_{k}_r2"] = r2(v[va], ridge_fit(Z(Xe[tr]), v[tr], prop_alpha[k])(Z(Xe[va])))
        Ht = res["H_train"] - (res["A_train"][:, F] @ w_dec[F] if len(F) else 0.0)
        Hv = res["H_val"] - (res["A_val"][:, F] @ w_dec[F] if len(F) else 0.0)
        for k in ("kd", "charge"):
            out[f"residue_{k}_r2"] = r2(res[f"{k}_val"], ridge_fit(rZ(Ht), res[f"{k}_train"], res_alpha[k])(rZ(Hv)))
        out["solubility_fixed_auroc"] = float(roc_auc_score(y[val], probe.decision_function(Xe[val])))
        refit = probes.fit_probe(Xe[train], y[train], C=C)
        out["solubility_refit_auroc"] = float(roc_auc_score(y[val], refit.decision_function(Xe[val])))
        return out

    return readout


def judge(table, arm, n, metric, drop):
    """Real vs random at one dose: (removed?, real, random mean, random min)."""
    t = table[(table.arm == arm) & (table.n == n)]
    real = float(t.loc[t.kind == "selected", metric].iloc[0])
    rand = t.loc[t.kind == "random", metric]
    ok = real < rand.min() and real <= rand.mean() - drop
    return ok, real, float(rand.mean()), float(rand.min())


# ------------------------------------------------------------------ figures
def attribution_figure(feat, out, top=25):
    t = feat.sort_values("variance_share", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [3, 1.3]})
    ax = axes[0]
    head = t.head(top)
    ax.bar(np.arange(len(head)), head.variance_share, color=plotting.BLUE)
    ax.set_xticks(np.arange(len(head)), [f"f{f}\n{a}" for f, a in zip(head.feature, head.top_aa)], fontsize=7)
    ax.set_ylabel("share of the variance of c[r]")
    ax.set_title(f"top {top} SAE features by share of per-residue contribution (labels: most enriched amino acids)",
                 fontsize=10)
    ax = axes[1]
    shares = np.sort(feat.variance_share.clip(lower=0).to_numpy())[::-1]
    ax.plot(np.arange(1, len(shares) + 1), np.cumsum(shares), color=plotting.BLUE)
    ax.set_xscale("log")
    ax.set_xlabel("number of features (largest first)")
    ax.set_ylabel("cumulative share (positive shares)")
    ax.set_title("how concentrated is it?", fontsize=10)
    fig.text(0.01, 0.005, CAVEAT, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    plotting.save(fig, out, "attribution")


def ablation_figure(table, out):
    arms = ["hydrophobicity", "charge", "solubility"]
    metrics = [("protein_property_r2", "protein-level property R² (refit)"),
               ("residue_property_r2", "residue-level property R² (refit)"),
               ("solubility_refit_auroc", "solubility AUROC (refit)"),
               ("solubility_fixed_auroc", "solubility AUROC (original probe)")]
    fig, axes = plt.subplots(len(arms), len(metrics), figsize=(18, 11), sharex=True)
    for i, arm in enumerate(arms):
        t = table[table.arm == arm]
        for j, (m, title) in enumerate(metrics):
            ax = axes[i, j]
            if m not in t or t[m].isna().all():
                ax.set_visible(False)
                continue
            r = t[t.kind == "random"].groupby("n")[m]
            ax.fill_between(r.min().index, r.min(), r.max(), color=plotting.LIGHT, alpha=0.6, label="random (range)")
            ax.plot(r.mean().index, r.mean(), color=plotting.GREY, lw=1, label="random mean")
            s = t[t.kind == "shuffled"]
            ax.scatter(s.n, s[m], color=plotting.GREY, s=12, marker="x", label="shuffled selection")
            sel = t[t.kind == "selected"].sort_values("n")
            ax.plot(sel.n, sel[m], color=plotting.ORANGE, marker="o", label="selected")
            ax.axhline(float(t[t.kind == "none"][m].iloc[0]), color="k", lw=0.8, ls="--", label="no removal")
            ax.set_xscale("log")
            ns = sorted(t.n[t.n > 0].unique())
            ax.set_xticks(ns, [str(n) for n in ns])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{arm} arm", fontsize=10)
            if i == len(arms) - 1:
                ax.set_xlabel("features removed (N)")
    axes[0, -1].legend(fontsize=7)
    fig.text(0.01, 0.005, "Property for each arm: hydrophobicity -> hydrophobicity / Kyte-Doolittle; charge -> signed charge; "
             "solubility (positive control) -> hydrophobicity shown. " + CAVEAT, fontsize=7, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    plotting.save(fig, out, "ablation")


# ------------------------------------------------------------------ main
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--layer", type=int, default=33)
    p.add_argument("--n-train", type=int, default=600, help="training proteins whose residues select features")
    p.add_argument("--residues-per-protein", type=int, default=30, help="sampled residues for the residue-level readout")
    p.add_argument("--n-random", type=int, default=20)
    p.add_argument("--n-shuffled", type=int, default=3)
    p.add_argument("--doses", default=",".join(map(str, DOSES)))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--map-revision", default=paths.HF_DATASET_REVISION)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    doses = tuple(int(x) for x in args.doses.split(","))
    plotting.use_style()
    out = runs.results_folder("sae_residue")
    L, rng = args.layer, np.random.default_rng(args.seed)

    dev = data.load_development()
    is_train, is_val = dev.split.eq("train").to_numpy(), dev.split.eq("validation").to_numpy()
    emb = data.load_embeddings("development")
    X = emb.rows(dev.sha256, L).astype(np.float64)
    y = dev.label.to_numpy()
    C = float(pd.read_csv(paths.TEST_SOL_AUROC, sep="\t").set_index("layer").C[L])
    probe = probes.fit_probe(X[is_train], y[is_train], C=C)
    w, const = ra.decomposition(probe)

    sae = sae_module.load(L)
    stats = features.layer_stats(L, dev.sha256, sae=sae, store=maps.MapStore(revision=args.map_revision),
                                 workers=args.workers)
    w_dec, b_pre = sae.w_dec.numpy().astype(np.float64), sae.b_pre.numpy().astype(np.float64)
    S = stats.S.astype(np.float64)
    dw, bias_w, sum_w = w_dec @ w, float(b_pre @ w), float(w.sum())
    F = sae.n_features

    # proteins: the residue_attribution validation set, and a random training subset
    val_ids = pd.read_csv(runs.results_folder("residue_attribution") / "residues.tsv.gz", sep="\t",
                          usecols=["sha256"]).sha256.unique()
    train_ids = rng.choice(dev.sha256[is_train].to_numpy(), size=min(args.n_train, int(is_train.sum())), replace=False)
    seq = dict(zip(dev.sha256, dev.sequence))
    pos = {s: i for i, s in enumerate(dev.sha256)}
    print(f"layer {L}: probe C {C}; {len(val_ids)} validation proteins (part 1, residue readout), "
          f"{len(train_ids)} training proteins (selection)", flush=True)

    # stream maps -> SAE codes -> accumulators and sampled residues
    store = maps.MapStore(revision=args.map_revision)
    acc = {"val": Accumulator(F, 2 + 2 * args.n_shuffled), "train": Accumulator(F, 2 + 2 * args.n_shuffled)}
    perms = [np.random.default_rng([args.seed, s]) for s in range(args.n_shuffled)]
    sample = {part: {"H": [], "A": [], "kd": [], "charge": []} for part in ("train", "val")}
    top_rows, verify = [], []
    jobs = [("val", s) for s in val_ids] + [("train", s) for s in train_ids]
    with ThreadPoolExecutor(args.workers) as pool:
        for k0 in range(0, len(jobs), 64):
            chunk = jobs[k0:k0 + 64]
            for (part, sha), Hm in zip(chunk, pool.map(lambda j: store.read_layer(j[1], L), chunk)):
                H = Hm.astype(np.float32)
                s = seq[sha]
                idx, val, std, mu = encode_protein(sae, torch.from_numpy(H), sae.k)
                c = H.astype(np.float64) @ w
                aa = np.array([AA_INDEX.get(a, -1) for a in s])
                kd = np.where(aa >= 0, KD[np.maximum(aa, 0)], 0.0)
                ch = np.where(aa >= 0, CHARGE[np.maximum(aa, 0)], 0.0)
                props = [kd, ch]
                for g in perms:                                   # shuffled residue values within the protein set
                    order = g.permutation(len(s))
                    props += [kd[order], ch[order]]
                terminal = np.zeros(len(s), bool)
                terminal[:20] = terminal[-20:] = True
                err = acc[part].add(idx, val, std, mu, c, dw, bias_w, sum_w, np.array(props), aa, terminal,
                                    ra.patches(s))
                if part == "val" and len(verify) < 20:
                    recon = (val[:, :, None] * w_dec[idx]).sum(1) + std[:, None] * b_pre + mu[:, None]
                    verify.append({"sha256": sha, "score_decomposed": c.mean() + const,
                                   "score_probe": float(probe.decision_function(X[[pos[sha]]])[0]),
                                   "err_mean": err.mean(),
                                   "recon_cos": float(np.mean(np.sum(recon * H, 1) /
                                                              (np.linalg.norm(recon, axis=1) * np.linalg.norm(H, axis=1))))})
                m = min(args.residues_per_protein, len(s))
                pick = rng.choice(len(s), m, replace=False)
                smp = sample[part]
                smp["H"].append(H[pick])
                smp["A"].append(sp.csr_matrix((val[pick].ravel(), idx[pick].ravel(),
                                               np.arange(0, m * idx.shape[1] + 1, idx.shape[1])), shape=(m, F)))
                smp["kd"].append(kd[pick])
                smp["charge"].append(ch[pick])
                if part == "val":
                    top_rows.append((sha, idx, val))
            print(f"  {min(k0 + 64, len(jobs))}/{len(jobs)} proteins", flush=True)
    store.save_index()

    # ---------------- PART 1
    vshare, vother = acc["val"].variance_shares()
    tshare, _ = acc["train"].variance_shares()
    ver = pd.DataFrame(verify)
    ver.to_csv(out / "verification.tsv", sep="\t", index=False)
    vi = np.flatnonzero(is_val)
    pairs = pd.read_csv(runs.results_folder("residue_attribution") / "pairs.tsv", sep="\t")
    disc = pairs[pairs.arm == "discordant"]
    gap_f = (S[[pos[a] for a in disc.a]] - S[[pos[b] for b in disc.b]]).mean(0) * dw
    gap_total = float((probe.decision_function(X[[pos[a] for a in disc.a]]) -
                       probe.decision_function(X[[pos[b] for b in disc.b]])).mean())
    a_ = acc["val"]
    aa_freq = a_.aa / np.maximum(a_.aa.sum(1, keepdims=True), 1)
    background = np.bincount(np.concatenate([np.array([AA_INDEX.get(x, -1) for x in seq[s]]) for s in val_ids]) + 1,
                             minlength=21)[1:]
    background = background / background.sum()
    enrich = np.log2((aa_freq + 1e-4) / (background + 1e-4))
    top_aa = ["".join(AMINO[j] for j in np.argsort(e)[::-1][:2]) if f > 0 else "" for e, f in zip(enrich, a_.fire)]
    feat = pd.DataFrame({"feature": np.arange(F), "variance_share": vshare, "variance_share_train": tshare,
                         "score_contribution": (S[vi] * dw).mean(0), "gap_contribution": gap_f,
                         "gap_share": gap_f / gap_total, "d_dot_w": dw,
                         "firing_rate": a_.fire / a_.n, "top_aa": top_aa,
                         "top_aa_log2": [float(np.sort(e)[::-1][0]) for e in enrich],
                         "mean_kd_when_firing": a_.kd / np.maximum(a_.fire, 1),
                         "terminal_share_when_firing": a_.term / np.maximum(a_.fire, 1),
                         "patch_share_when_firing": a_.patch / np.maximum(a_.fire, 1)})
    feat = feat.sort_values("variance_share", ascending=False)
    feat.to_csv(out / "features_attribution.tsv", sep="\t", index=False)
    top_feats = feat.feature.head(30).to_numpy()
    recs = []
    for sha, idx, val in top_rows:
        r, j = np.nonzero(np.isin(idx, top_feats) & (val > 0))
        recs.append(pd.DataFrame({"sha256": sha, "position": r + 1, "feature": idx[r, j], "a": val[r, j],
                                  "term": val[r, j] * dw[idx[r, j]]}))
    pd.concat(recs).to_csv(out / "residue_top_features.tsv.gz", sep="\t", index=False, float_format="%.5g")
    attribution_figure(feat, out)

    pos_shares = np.sort(vshare.clip(min=0))[::-1]
    n50 = int(np.searchsorted(np.cumsum(pos_shares), 0.5 * pos_shares.sum()) + 1)
    print("\nPART 1: split of c[r] across SAE features (validation residues)")
    print(f"  verification on 20 proteins: largest |decomposed - probe score| "
          f"{(ver.score_decomposed - ver.score_probe).abs().max():.2e}; mean reconstruction cosine {ver.recon_cos.mean():.3f}")
    print(f"  shares of var(c): features {vshare.sum():.3f}, b_pre term {vother['bias']:.3f}, mu term "
          f"{vother['mu']:.3f}, reconstruction error {vother['err']:.3f}")
    if vother["err"] >= 0.5:
        print(f"  WARNING: reconstruction error carries {vother['err']:.2f} of var(c); the feature split is not readable")
    print(f"  features needed for half of the positive feature share: {n50}; top 10 carry {pos_shares[:10].sum():.3f}")
    print(f"  discordant pairs: mean score gap {gap_total:.3f}; features carry {gap_f.sum():.3f} of it "
          f"(top 10 by gap: {np.sort(gap_f)[::-1][:10].sum():.3f})")
    pd.set_option("display.width", 220)
    print(feat.head(15)[["feature", "variance_share", "variance_share_train", "gap_share", "firing_rate", "top_aa",
                         "top_aa_log2", "mean_kd_when_firing", "terminal_share_when_firing"]].round(3).to_string(index=False))

    # ---------------- PART 2
    res = {}
    for part in ("train", "val"):
        res[f"H_{part}"] = np.concatenate(sample[part]["H"]).astype(np.float64)
        res[f"A_{part}"] = sp.vstack(sample[part]["A"]).tocsc()
        for k in ("kd", "charge"):
            res[f"{k}_{part}"] = np.concatenate(sample[part][k])
    corr = acc["train"].correlations()                  # rows: kd, charge, then shuffled pairs
    selection = {"hydrophobicity": np.argsort(-np.abs(corr[0])), "charge": np.argsort(-np.abs(corr[1])),
                 "solubility": np.argsort(-tshare)}
    shuffled = {"hydrophobicity": [np.argsort(-np.abs(corr[2 + 2 * s])) for s in range(args.n_shuffled)],
                "charge": [np.argsort(-np.abs(corr[3 + 2 * s])) for s in range(args.n_shuffled)],
                "solubility": []}
    pd.DataFrame({"feature": np.arange(F), "r_kd": corr[0], "r_charge": corr[1],
                  "solubility_share_train": tshare}).to_csv(out / "selection.tsv", sep="\t", index=False)
    props = {"hydrophobicity": dev.hydrophobicity.to_numpy(float), "charge": dev.charge_proxy.to_numpy(float)}
    readout = make_readout(X, is_train, is_val, y, props, C, probe, res)
    layer = SimpleNamespace(stats=SimpleNamespace(S=S), base=X, w_dec=w_dec)
    live = np.flatnonzero((S != 0).any(0))
    rows = [{"arm": arm, "n": 0, "kind": "none", "draw": 0, **readout([], S, w_dec)} for arm in selection]
    for arm, order in selection.items():
        for n in doses:
            chosen = order[:n]
            rows.append({"arm": arm, "n": n, "kind": "selected", "draw": 0, **readout(chosen, S, w_dec)})
            for d in range(args.n_random):
                rf = conditional.draw_norm_matched_global(layer, chosen, live, rng, is_val)
                rows.append({"arm": arm, "n": n, "kind": "random", "draw": d, "n_random_features": len(rf),
                             **readout(rf, S, w_dec)})
            for d, o in enumerate(shuffled[arm]):
                rows.append({"arm": arm, "n": n, "kind": "shuffled", "draw": d, **readout(o[:n], S, w_dec)})
            print(f"  ablation {arm} N={n} done", flush=True)
    table = pd.DataFrame(rows)
    prop_col = {"hydrophobicity": ("protein_hydrophobicity_r2", "residue_kd_r2"),
                "charge": ("protein_charge_r2", "residue_charge_r2"),
                "solubility": ("protein_hydrophobicity_r2", "residue_kd_r2")}
    table["protein_property_r2"] = [r[prop_col[a][0]] for a, (_, r) in zip(table.arm, table.iterrows())]
    table["residue_property_r2"] = [r[prop_col[a][1]] for a, (_, r) in zip(table.arm, table.iterrows())]
    table.to_csv(out / "ablation.tsv", sep="\t", index=False)
    ablation_figure(table, out)

    print("\nPART 2: global ablation, validation readouts (selected | random mean [min] | shuffled mean)")
    for arm in selection:
        print(f"  {arm} arm")
        for n in doses:
            t = table[(table.arm == arm) & (table.n == n)]
            cell = lambda m: (f"{t.loc[t.kind == 'selected', m].iloc[0]:.3f} | {t.loc[t.kind == 'random', m].mean():.3f} "
                              f"[{t.loc[t.kind == 'random', m].min():.3f}]"
                              + (f" | {t.loc[t.kind == 'shuffled', m].mean():.3f}" if (t.kind == "shuffled").any() else ""))
            print(f"    N={n:<3} protein R² {cell('protein_property_r2')};  residue R² {cell('residue_property_r2')};  "
                  f"sol refit {cell('solubility_refit_auroc')};  sol fixed {cell('solubility_fixed_auroc')}")

    print("\nREADING KEY (fixed before looking)")
    key = {}
    pos_ok = [n for n in doses if judge(table, "solubility", n, "solubility_refit_auroc", 0.02)[0]]
    key["positive_control_passes_at"] = pos_ok
    print(f"  positive control (solubility features hurt refit solubility beyond random): "
          f"{'passes at N=' + ','.join(map(str, pos_ok)) if pos_ok else 'FAILS: ablation cannot show solubility dependence here'}")
    fmt = lambda ns: ",".join(map(str, ns)) if ns else "none"
    for arm in ("hydrophobicity", "charge"):
        prot = [n for n in doses if judge(table, arm, n, "protein_property_r2", 0.10)[0]]
        resi = [n for n in doses if judge(table, arm, n, "residue_property_r2", 0.10)[0]]
        removed = sorted(set(prot) | set(resi))
        depends = [n for n in removed if judge(table, arm, n, "solubility_refit_auroc", 0.02)[0]]
        key[arm] = {"protein_removed_at": prot, "residue_removed_at": resi, "solubility_depends_at": depends}
        print(f"  {arm}: removed at protein level N={fmt(prot)}, at residue level N={fmt(resi)}")
        if not removed:
            print("     SAE features could NOT remove the property at any N; no solubility reading")
        elif not pos_ok:
            print("     property removed, but the positive control failed: no solubility reading")
        else:
            print("     solubility " + (f"depends on them at N={fmt(depends)}" if depends else "does NOT depend on them"))
    print("\nCAVEAT:", CAVEAT)
    runs.record(out, {"experiment": "sae_residue", **vars(args), "probe_C": C, "reading_key": key,
                      "variance_other_terms": vother, "features_for_half": n50, "caveat": CAVEAT})
    print("written to", paths.rel(out))


if __name__ == "__main__":
    main()
