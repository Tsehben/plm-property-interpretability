#!/usr/bin/env python3 -B
"""Composition + length (comp21) baseline on the P0 held-out split. No ESM anywhere.

This reuses the repository's own baseline code, rq1_mean_pool_cv/cv_lib.py, rather
than reimplementing it, so the feature definition and the C search are identical to
the P3/P4 runs already in rq1_mean_pool_cv/:

    comp21(seq) = 20 standard-AA counts / full length + ln(full length)
                  whole sequence, no 1,022 cap, no first-30 block

    C by 5-fold grouped CV on train, folds = SHA256("rq1-mean-pool-cv-v1:" + cluster)
    [:16] mod 5 over 30%-identity clusters; grid [1e-4, 1e-3, 1e-2, 0.1, 1, 10];
    StandardScaler refit inside every fold; highest mean fold AUROC, ties -> smaller C.
    sklearn LogisticRegression, l2, lbfgs, max_iter 5000, random_state 42.

Fitting and C selection use train (P1+P2) only. P0 labels enter nothing but the final
roc_auc_score. probe_config.json in rq1_mean_pool_cv/ records "P0": "never read" for
the earlier runs; this script is the first P0 read for this baseline.

Sequences are UNTRUNCATED, as the comp21 definition requires: train sequences come
from DeepLoc2/esm2_probe/deeploc_pairs.tsv and P0 sequences from the local gitignored
DeepLoc2/raw CSV, not from the 1,022-truncated column of deeploc_ex_cy_p0.tsv.

Three arms are reported: composition + length (21), composition alone (20), and
length alone (1). All three are written; none is selected after seeing P0.

Usage:
    python3 -B comp21_baseline_p0.py --repo <repo root> --table <work>/deeploc_ex_cy_p0.tsv
"""
import argparse
import csv
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True)
    ap.add_argument("--table", required=True, help="deeploc_ex_cy_p0.tsv (for the id/split/label columns)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
    ap.add_argument("--esm-auroc", type=float, default=0.9894442661310751,
                    help="P0 AUROC of the locked ESM-2 Layer-32 probe, for the comparison column")
    a = ap.parse_args()

    warnings.filterwarnings("ignore")
    sys.path.insert(0, os.path.join(a.repo, "rq1_mean_pool_cv"))
    import cv_lib as L                                  # the repository's own baseline code
    from sklearn.metrics import roc_auc_score

    P = lambda *p: os.path.join(a.repo, *p)
    full = {}
    with open(P("DeepLoc2/esm2_probe/deeploc_pairs.tsv")) as f:
        next(f)
        for line in f:
            k, s = line.rstrip("\n").split("\t")
            full[k] = s
    raw = P("DeepLoc2", "raw", "Swissprot_Train_Validation_dataset.csv")
    if not os.path.exists(raw):
        sys.exit(f"missing {raw}\nIt is gitignored; see DeepLoc2/raw/README.md for the download.")
    p0seq = {r["ACC"]: r["Sequence"] for r in csv.DictReader(open(raw))}
    clu = {r["ACC"]: r["cluster_id30"] for r in
           csv.DictReader(open(P("homology_audit/v1/cluster_membership.tsv")), delimiter="\t")}

    t = pd.read_csv(a.table, sep="\t", dtype=str, keep_default_na=False)
    t["label"] = t.label.astype(int)
    tr, ev = t[t.split == "train"], t[t.split == "eval"]
    seq_tr = [full[i] for i in tr.id]
    seq_ev = [p0seq[i] for i in ev.id]
    assert len(seq_tr) == 5190 and len(seq_ev) == 2712

    ytr, yev = tr.label.to_numpy(), ev.label.to_numpy()
    folds = L.folds_for(np.array([clu[i] for i in tr.id]))
    Xtr = np.array([L.comp21(s) for s in seq_tr])
    Xev = np.array([L.comp21(s) for s in seq_ev])
    assert Xtr.shape[1] == 21

    rows = []
    for name, cols in (("composition + length", slice(0, 21)),
                       ("composition alone", slice(0, 20)),
                       ("length alone", slice(20, 21))):
        C, grid = L.tune_C(Xtr[:, cols], ytr, folds)
        probe = L.fit(Xtr[:, cols], ytr, C)
        auroc = float(roc_auc_score(yev, L.log_odds(Xev[:, cols], probe)))
        rows.append({"arm": name, "n_features": Xtr[:, cols].shape[1], "C": C,
                     "train_cv_auroc": round([g["cv_mean_auroc"] for g in grid if g["C"] == C][0], 6),
                     "p0_auroc": round(auroc, 6),
                     "esm_l32_p0_auroc": round(a.esm_auroc, 6),
                     "esm_minus_this": round(a.esm_auroc - auroc, 6),
                     "uses_esm_features": False, "fitted_on": "train (P1+P2, n=5190) only"})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(a.out, "p0_comp21_baseline.tsv"), sep="\t", index=False)
    print(f"features: 21 = 20 AA frequencies + ln(length); NO ESM features used")
    print(f"sequences untruncated: train median {int(np.median([len(s) for s in seq_tr]))}, "
          f"P0 median {int(np.median([len(s) for s in seq_ev]))}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
