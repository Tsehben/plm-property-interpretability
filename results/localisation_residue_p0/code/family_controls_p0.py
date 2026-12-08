#!/usr/bin/env python3 -B
"""Two family controls on the P0 held-out split: family as a matching key, and as a
direction-deletion target.

Both use the locked Layer-32 probe (C = 1e-4, StandardScaler + L2 logistic, lbfgs),
fitted on train (P1+P2) only and read out on P0. CPU only; no per-residue maps.

Family definition. P0 has no Pfam annotation in this repository, so STEP 3 of
localisation_residue is skipped on it and `pairs.tsv` does not exist. Families here
are therefore the 30%-identity MMseqs2 clusters built by build_table_p0.py at the
frozen homology_audit settings, read from the `cluster` column of p0_manifest.tsv.

TASK 1 -- family as an exact matching key
    localisation_residue.caliper_auroc with the caliper mask replaced by an
    exact-family-match mask: a pair is eligible when the two proteins have opposite
    labels AND identical family. Same bootstrap as nterminal_property_matching.tsv
    (500 draws over `groups`, seed 0), same cost = all-pairs AUROC - matched AUROC.

    On P0 this yields 55 eligible pairs among 57 proteins in 11 families, far below
    the ~100 needed to read an AUROC, and one family supplies 20 of the 55. The row
    is written for completeness; the AUROC should not be interpreted.

TASK 2 -- family as a deletion target
    The same iterative direction deletion as nterminal_property_deletion: directions
    from ridge (alpha = 100) fitted off train fold 0, stop when every target column's
    held-out R^2 on fold 0 drops below 0.05, probe refit on the deflated space.

    The target is a one-hot over families with at least --min-members train proteins.
    Each round appends one direction PER target column, so k columns cost ~k
    directions per round and the direction budget goes quickly.

    No placebo is defined in this codebase for a categorical family target
    (family_features.py / family_ablation.py select SAE features from Pfam, a
    different mechanism). The 5 shuffled draws are the control: permuting rows of the
    one-hot matrix preserves the family-size distribution exactly, which is what a
    structured placebo would do.

    A guardrail halts the run once the deleted subspace exceeds --max-frac of the
    1,280 dimensions, rather than forcing the stop rule. The code's own warning
    (len(V) > d // 4) is reported separately.

Inputs. Train pooled Layer-32 vectors come from layer_sweep/v1/emb_store/layer_32
(gitignored, 1.6 GB, regenerable with the committed layer_sweep scripts; columns
0:1280 are the mean over residue tokens). P0 pooled vectors come from the .npz that
extract_pooled_p0.py writes. Both are excluded from the repository as binaries.

Usage:
    python3 -B family_controls_p0.py --repo <repo root> --nesg <nesg_experiments dir> \
        --table <work>/deeploc_ex_cy_p0.tsv --p0-pooled <work>/pooled_L32_p0.npz
"""
import argparse
import collections
import csv
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

C_PROBE, ALPHA, STOP, N_BOOT, SEED = 1e-4, 100.0, 0.05, 500, 0
N_CORE, HID = 10104, 1280


def exact_match_auroc(scores, labels, key, groups, n_boot=N_BOOT, seed=SEED):
    """caliper_auroc with the caliper mask replaced by an exact-family-match mask."""
    scores, labels, key, groups = map(np.asarray, (scores, labels, key, groups))
    pos, neg = labels == 1, labels == 0
    win = (scores[pos][:, None] > scores[neg][None, :]).astype(np.float32) + \
        0.5 * (scores[pos][:, None] == scores[neg][None, :])
    masks = {"all": np.ones_like(win),
             "exact": (key[pos][:, None] == key[neg][None, :]).astype(np.float32)}
    codes, uniq = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    draws = [np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes]
             for _ in range(n_boot)]

    def auc(m, w):
        wp, wn = w[pos], w[neg]
        den = wp @ m @ wn
        return float(wp @ (m * win) @ wn / den) if den > 0 else np.nan

    ones = np.ones(len(scores))
    rows = []
    for c, m in masks.items():
        est = auc(m, ones)
        diff = [auc(masks["all"], w) - auc(m, w) for w in draws]
        rows.append({"property": "family (30% cluster)", "caliper_sd": c, "pairs": int(m.sum()),
                     "auroc": est, "cost": auc(masks["all"], ones) - est,
                     "cost_ci_low": float(np.nanquantile(diff, 0.025)),
                     "cost_ci_high": float(np.nanquantile(diff, 0.975))})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--nesg", required=True, help="nesg_experiments directory (origin/NESG-analysis)")
    ap.add_argument("--table", required=True, help="deeploc_ex_cy_p0.tsv (with sequences)")
    ap.add_argument("--p0-pooled", required=True, help="pooled_L32_p0.npz from extract_pooled_p0.py")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
    ap.add_argument("--manifest", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, "p0_manifest.tsv"))
    ap.add_argument("--family-source", choices=("joint", "fold-group"), default="joint",
                    help="joint: joint_cluster30, one consistent clustering over train and eval "
                         "(DEFAULT). fold-group: the pipeline's `group`, which on train IS the "
                         "clustering the CV folds are built from -- see the note below.")
    ap.add_argument("--min-members", type=int, default=5)
    ap.add_argument("--max-frac", type=float, default=0.5, help="halt once this fraction of 1,280 is deleted")
    ap.add_argument("--tag", default="", help="suffix for the output filenames")
    a = ap.parse_args()

    os.environ.setdefault("NESG_PROJECT_ROOT", os.path.abspath(os.path.join(a.nesg, os.pardir)))
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, a.nesg)
    warnings.filterwarnings("ignore")
    from experiments import localisation_residue as lr, combination_deletion as cd
    from nesg import probes
    from sklearn.metrics import roc_auc_score

    t = pd.read_csv(a.table, sep="\t", dtype=str, keep_default_na=False)
    t["label"] = t.label.astype(int)
    train, ev = t.split.eq("train").to_numpy(), t.split.eq("eval").to_numpy()

    # ---- pooled Layer-32 vectors: train from emb_store, P0 from the npz -------------
    man = [r for r in csv.DictReader(open(os.path.join(
        a.repo, "discovery_analysis/v1/inclusion_manifest.tsv")), delimiter="\t") if r["in_core"] == "1"]
    assert len(man) == N_CORE
    row_of = {r["ACC"]: i for i, r in enumerate(man)}
    mm = np.memmap(os.path.join(a.repo, "layer_sweep/v1/emb_store/layer_32.float16"),
                   dtype="float16", mode="r", shape=(N_CORE, 2 * HID))
    z = np.load(a.p0_pooled, allow_pickle=True)
    p0 = dict(zip(z["ids"], z["X"].astype(np.float64)))
    X = np.stack([np.asarray(mm[row_of[i], :HID]).astype(np.float64) if s == "train" else p0[i]
                  for i, s in zip(t.id, t.split)])
    del mm

    Z = (X - X[train].mean(0)) / (X[train].std(0) + 1e-8)
    y = t.label.to_numpy()
    Zt, Ze, yt = Z[train], Z[ev], y[train]
    scores = probes.fit_probe(Zt, yt, C=C_PROBE).decision_function(Ze)
    auroc = roc_auc_score(y[ev], scores)
    print(f"GATE  probe AUROC on P0 = {auroc:.6f}   (locked run.json 0.989444)")
    assert abs(auroc - 0.9894442661310751) < 1e-6, "pooled reconstruction does not match the locked run"

    # ---- family labels -------------------------------------------------------------
    # The CV folds come from group_folds(t.group[train]). If `family` is that same
    # clustering, whole families land in one fold, a held-out protein's family has no
    # training members, and the deletion target's held-out R^2 is ~0 before any
    # deletion -- the experiment is degenerate, not negative. `joint` avoids that by
    # using a separate clustering of P1+P2+P0, but then family identity partially
    # straddles folds, which inflates the readable R^2. Both are reported; neither is
    # clean, and that limitation is the finding.
    if a.family_source == "joint":
        mani = pd.read_csv(a.manifest, sep="\t", dtype=str, keep_default_na=False)
        jc = dict(zip(mani.id, mani.joint_cluster30))
        fam = np.array([jc[i] for i in t.id])
    else:
        fam = t.group.to_numpy()
    print(f"family source: {a.family_source}  "
          f"({len(set(fam[ev]))} families on eval, {len(set(fam[train]))} on train)")

    # ---- TASK 1 --------------------------------------------------------------------
    m1 = exact_match_auroc(scores, y[ev], fam[ev], fam[ev])
    by = collections.defaultdict(list)
    for i, f in enumerate(fam[ev]):
        by[f].append(i)
    lb = y[ev]
    mixed = [f for f, ix in by.items() if any(lb[j] == 1 for j in ix) and any(lb[j] == 0 for j in ix)]
    m1["n_proteins_in_eligible_pairs"] = sum(len(by[f]) for f in mixed)
    m1["n_families_both_labels"] = len(mixed)
    m1["family_source"] = a.family_source
    m1.to_csv(os.path.join(a.out, f"p0_family_matching{a.tag}.tsv"), sep="\t", index=False)
    print("\nTASK 1  family as a matching key")
    print(m1.round(4).to_string(index=False))

    # ---- TASK 2 --------------------------------------------------------------------
    folds = lr.group_folds(t.group.to_numpy()[train], seed=SEED)
    check = folds == 0
    d = Zt.shape[1]
    cnt = collections.Counter(fam[train])
    keepf = sorted([f for f, c in cnt.items() if c >= a.min_members])
    Y = np.stack([(fam[train] == f).astype(float) for f in keepf], 1)
    print(f"\nTASK 2  target: one-hot of {Y.shape[1]} families with >= {a.min_members} train members "
          f"({int(Y.sum()):,} of {len(Y):,} train proteins covered)")

    def held_r2(V):
        Zs = cd.project_out(Zt, V)
        fit = ~check
        Zf, Yf = Zs[fit], Y[fit]
        mu, ymu = Zf.mean(0), Yf.mean(0)
        Zc = Zf - mu
        W = np.linalg.solve(Zc.T @ Zc + ALPHA * np.eye(d), Zc.T @ (Yf - ymu))
        pred = (Zs[check] - mu) @ W + ymu
        tr = Y[check]
        return float((1 - ((tr - pred) ** 2).sum(0) / ((tr - tr.mean(0)) ** 2).sum(0)).max())

    def refit(V):
        p = probes.fit_probe(cd.project_out(Zt, V), yt, C=C_PROBE)
        return float(roc_auc_score(y[ev], p.decision_function(cd.project_out(Ze, V))))

    print(f"{'round':>6}{'dirs':>7}{'worst R^2':>11}   note")
    print(f"{0:>6}{0:>7}{held_r2(np.zeros((0, d))):>11.3f}   before any deletion")
    R = V = None
    stopped = False
    warn_code = warn_guard = None
    for r in range(1, 101):
        V, _, _, _ = cd.iterative_delete(Zt, Y, ALPHA, rounds=r)
        r2 = held_r2(V)
        note = ""
        if warn_code is None and len(V) > d // 4:
            warn_code = r
            note += f"CODE WARNING (>{d//4}) "
        if warn_guard is None and len(V) > a.max_frac * d:
            warn_guard = r
            note += f"GUARDRAIL (>{int(a.max_frac*d)}) "
        print(f"{r:>6}{len(V):>7}{r2:>11.3f}   {note}")
        if r2 < STOP:
            R, stopped = r, True
            break
        if len(V) > a.max_frac * d:
            R, stopped = r, False
            print("  -> guardrail hit: halting, not forcing further")
            break

    base = refit(np.zeros((0, d)))
    rows = [{"property": "family", "kind": "target", "draw": 0, "rounds": R, "directions": len(V),
             "stopped_by_rule": stopped, "eval_auroc_refit": refit(V),
             "family_held_out_r2_after": held_r2(V), "code_warning_round": warn_code,
             "guardrail_round": warn_guard}]
    rng = np.random.default_rng(SEED)
    for draw in range(5):
        Vs, *_ = cd.iterative_delete(Zt, Y[rng.permutation(len(Zt))], ALPHA, rounds=R)
        rows.append({"property": "family", "kind": "shuffled", "draw": draw, "rounds": R,
                     "directions": len(Vs), "stopped_by_rule": "", "eval_auroc_refit": refit(Vs),
                     "family_held_out_r2_after": "", "code_warning_round": "", "guardrail_round": ""})
    out = pd.DataFrame(rows)
    out["family_source"] = a.family_source
    out.to_csv(os.path.join(a.out, f"p0_family_deletion{a.tag}.tsv"), sep="\t", index=False)
    print(f"\nTASK 2  deletion rows (no deletion {base:.4f})")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
