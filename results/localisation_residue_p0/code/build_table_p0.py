#!/usr/bin/env python3 -B
"""Assemble the P0 held-out evaluation table for experiments.localisation_residue.

    train = P1 + P2 (5,190 in_core proteins)      eval = P0 (2,712 proteins)

P0 is DeepLoc 2.0's Partition 0, reserved as an untouched holdout from the start of
this project. Before this table existed, none of its 2,712 accessions appeared in
inclusion_manifest.tsv, cluster_membership.tsv, concept_pfam_long.tsv,
deeploc_pairs.tsv or rq3_family_parity/_locked_p4_labels_only.tsv, so P0 entered no
training, no selection of C / ridge_alpha, no layer choice and no Pfam-novelty
definition. The reservation was enforced actively: 27 P1-P4 proteins carry
exclusion_reason = E2_p0_base_collision and were dropped from in_core precisely
because their base accession collided with a P0 record.

Two outputs:

  <work>/deeploc_ex_cy_p0.tsv   WITH sequences. Written to the working directory and
                                NOT committed -- see "Sequences" below.
  p0_manifest.tsv               sequence-free (id, split, label, cluster). Committed.

Sequences. DeepLoc2/raw/*.csv is gitignored: the DeepLoc 2.0 data page states no
licence or redistribution grant, so this repository documents the download instead
of carrying the file (DeepLoc2/raw/README.md). P1-P4 sequences do appear in tracked
derived files, but P0 has been deliberately absent from every tracked artifact, so
this script keeps the sequence-bearing table local and commits only the manifest.
Re-running this script regenerates the full table from the local CSV.

Train rows reproduce ~/deeploc_residue_run/build_table.py exactly: same 1,022-residue
truncation, same label rule, group = cluster_id30 from homology_audit, family = Pfam.
Train `group` is preserved verbatim because localisation_residue derives its CV folds
from group_folds(t.group[train]); changing it would move the folds and therefore the
deletion directions, so a P4-vs-P0 comparison would differ in two places at once.

P0 rows get `group` from MMseqs2 clustering of P1+P2+P0 at the frozen homology_audit
settings, prefixed "P0C_" so they cannot collide with train cluster ids (train and
eval groups are never pooled by any statistic). `family` is empty: P0 has no Pfam
annotation here, so STEP 3 (within-family pairs) is skipped by the pipeline.

Needs mmseqs2 on PATH (brew install mmseqs2; the audit used 19-ab57c). Clustering is
entirely local and makes no network call.

Usage:
    python3 -B build_table_p0.py --repo <repo root> --work <scratch dir>
"""
import argparse
import collections
import csv
import hashlib
import os
import subprocess
import sys

sys.dont_write_bytecode = True

MAXR = 1022
N_CORE = 10104
STD = "ACDEFGHIKLMNPQRSTVWY"
# frozen in homology_audit/v1/frozen_specification.json, written before any cluster
# output was examined; reused verbatim so P0 clusters mean the same thing as P1-P4 ones
MMSEQS = ["--min-seq-id", "0.3", "-c", "0.8", "--cov-mode", "0", "--seq-id-mode", "0",
          "--cluster-mode", "0", "--cluster-reassign", "1", "--alignment-mode", "3",
          "-s", "7.5", "-e", "0.001", "--threads", "12"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, help="repository root")
    ap.add_argument("--work", required=True, help="scratch directory for the sequence-bearing table")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir),
                    help="directory for the sequence-free manifest (default: the package directory)")
    a = ap.parse_args()
    P = lambda *p: os.path.join(a.repo, *p)
    os.makedirs(a.work, exist_ok=True)

    # ---- train: P1 + P2, exactly as build_table.py assembles them --------------------
    man = [r for r in csv.DictReader(open(P("discovery_analysis/v1/inclusion_manifest.tsv")), delimiter="\t")
           if r["in_core"] == "1"]
    assert len(man) == N_CORE, len(man)
    assert not any(r["partition"] == "0" for r in man), "P0 must be absent from in_core"
    clu = {r["ACC"]: r["cluster_id30"] for r in
           csv.DictReader(open(P("homology_audit/v1/cluster_membership.tsv")), delimiter="\t")}
    pfam = {}
    for r in csv.DictReader(open(P("concept_table/concept_pfam_long.tsv")), delimiter="\t"):
        pfam.setdefault(r["ACC"], set()).add(r["pfam"])

    keep = {r["ACC"]: r for r in man if r["partition"] in ("1", "2")}
    full = {}
    with open(P("DeepLoc2/esm2_probe/deeploc_pairs.tsv")) as f:
        next(f)
        for line in f:
            k, s = line.rstrip("\n").split("\t")
            if k in keep:
                full[k] = s
    assert set(full) == set(keep), "sequence/manifest mismatch"
    # the frozen per-protein SHA-256 guards against reading a different sequence file
    assert all(hashlib.sha256(full[k].encode()).hexdigest() == keep[k]["frozen_sha256"] for k in keep)

    rows = [{"id": k, "sequence": full[k][:MAXR], "label": str(int(keep[k]["target"])),
             "split": "train", "group": clu[k], "family": ";".join(sorted(pfam.get(k, ())))}
            for k in sorted(keep)]
    assert len(rows) == 5190, len(rows)

    # ---- eval: P0, same exclusive Extracellular-vs-Cytoplasm rule --------------------
    raw = P("DeepLoc2", "raw", "Swissprot_Train_Validation_dataset.csv")
    if not os.path.exists(raw):
        sys.exit(f"missing {raw}\nIt is gitignored; see DeepLoc2/raw/README.md for the download.")
    p0 = []
    for r in csv.DictReader(open(raw)):
        if r["Partition"].strip() not in ("0", "0.0"):
            continue
        ex, cy = float(r["Extracellular"]), float(r["Cytoplasm"])
        if ex == 1 and cy == 0:
            p0.append((r["ACC"], r["Sequence"], 1))
        elif cy == 1 and ex == 0:
            p0.append((r["ACC"], r["Sequence"], 0))
    assert len(p0) == 2712, len(p0)
    assert sum(l for _, _, l in p0) == 643

    tr_ids = {r["id"] for r in rows}
    assert not (tr_ids & {k for k, _, _ in p0}), "P0 must not intersect train"
    ENG = {"H2A0K6", "O13747", "O43447", "O60462-6", "O42873", "K7ZGS2", "O61866", "O43037"}
    assert not (ENG & {k for k, _, _ in p0}), "engineering proteins must not be in P0"

    # ---- cluster P1+P2+P0 together, as the audit clustered its own cohort together ----
    fa = os.path.join(a.work, "p1p2_p0.fasta")
    with open(fa, "w") as f:
        for r in rows:
            f.write(f">{r['id']}\n{full[r['id']]}\n")          # full length, as the audit used
        for k, s, _ in p0:
            f.write(f">{k}\n{s}\n")
    pref = os.path.join(a.work, "mmseqs_id30")
    tmp = os.path.join(a.work, "mmseqs_tmp")
    subprocess.run(["mmseqs", "easy-cluster", fa, pref, tmp] + MMSEQS,
                   check=True, stdout=subprocess.DEVNULL)
    rep = {}
    for line in open(pref + "_cluster.tsv"):
        r_, m_ = line.rstrip("\n").split("\t")
        rep[m_] = r_
    for junk in ("_all_seqs.fasta", "_rep_seq.fasta"):
        if os.path.exists(pref + junk):
            os.remove(pref + junk)

    members = collections.defaultdict(list)
    for m_, r_ in rep.items():
        members[r_].append(m_)
    shared = sum(1 for k, _, _ in p0 if any(m in tr_ids for m in members[rep[k]]))

    for k, s, lab in p0:
        rows.append({"id": k, "sequence": s[:MAXR], "label": str(lab), "split": "eval",
                     "group": f"P0C_{rep[k]}", "family": ""})

    ev = [r for r in rows if r["split"] == "eval"]
    assert len(rows) == 7902 and len({r["id"] for r in rows}) == 7902
    assert len(ev) == 2712 and sum(r["label"] == "1" for r in ev) == 643
    assert all(r["sequence"] and len(r["sequence"]) <= MAXR for r in rows)
    assert not ({r["group"] for r in ev} & {r["group"] for r in rows if r["split"] == "train"}), \
        "group namespaces must not collide"

    cols = ["id", "sequence", "label", "split", "group", "family"]
    out_tsv = os.path.join(a.work, "deeploc_ex_cy_p0.tsv")
    with open(out_tsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    # Two cluster columns, because they are NOT the same partition and the difference
    # matters downstream:
    #   cluster           the `group` the pipeline sees. Train = cluster_id30 from
    #                     homology_audit (preserved verbatim so CV folds are unchanged);
    #                     eval = P0C_<rep> from the joint clustering below.
    #   joint_cluster30   the joint P1+P2+P0 clustering for EVERY row, on one consistent
    #                     set of representatives. Use this when you need train and eval
    #                     family labels that mean the same thing.
    # localisation_residue builds its CV folds from `cluster` on train. If you also use
    # `cluster` as a family label, whole families are held out together and family
    # membership is unpredictable on the held-out fold by construction.
    man_tsv = os.path.join(a.out, "p0_manifest.tsv")
    with open(man_tsv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "split", "label", "cluster", "joint_cluster30"],
                           delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows({"id": r["id"], "split": r["split"], "label": r["label"],
                     "cluster": r["group"], "joint_cluster30": rep[r["id"]]} for r in rows)

    fam_ev = collections.Counter(r["group"] for r in ev)
    print(f"wrote {out_tsv}   (sequences; not committed)")
    print(f"wrote {man_tsv}   (sequence-free; committed)")
    print(f"  rows            {len(rows):,}  (train 5,190 / eval 2,712)")
    print(f"  eval labels     643 EX / 2,069 CY  (prevalence {643/2712:.4f})")
    print(f"  eval families   {len(fam_ev):,}  largest {max(fam_ev.values())}  "
          f"singletons {sum(1 for v in fam_ev.values() if v == 1):,}")
    print(f"  P0 proteins sharing a 30% cluster with train: {shared} ({shared/len(ev):.1%})")


if __name__ == "__main__":
    main()
