"""Fold the residue-attribution proteins with ESMFold and describe every residue's structure.

    python -m experiments.fold_structures            (from nesg_experiments/; GPU; see cluster/fold_structures.sbatch)
    python -m experiments.fold_structures --features-only     (CPU: recompute features from saved PDBs)

Proteins and sequences come from results/residue_attribution/residues.tsv.gz,
so positions line up exactly with c[r].

Folding: ESMFold (facebook/esmfold_v1, Hugging Face transformers), ESM-2 trunk
in float16, chunked attention. One PDB plus per-residue pLDDT per protein in
$NESG_CACHE/esmfold/; proteins already folded are skipped, so a preempted job
resumes.

Per residue (results/residue_attribution/structure/residue_structure.tsv.gz):
    plddt   ESMFold confidence at the C-alpha, 0-100 (< 50 is usually disordered)
    ss      DSSP three-state secondary structure from pydssp: H helix, E strand, L loop
    rsa     relative solvent accessibility: Shrake-Rupley SASA (Biopython) / the
            theoretical maximum for that amino acid (Tien et al. 2013)

The structures are predictions from a model built on ESM-2, the model the
probe reads: they are not an independent measurement.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nesg import paths, runs

# Tien et al. 2013, theoretical maximum ASA (A^2)
MAX_ASA = {"A": 129, "R": 274, "N": 195, "D": 193, "C": 167, "Q": 225, "E": 223, "G": 104, "H": 224, "I": 197,
           "L": 201, "K": 236, "M": 224, "F": 240, "P": 159, "S": 155, "T": 172, "W": 285, "Y": 263, "V": 174}
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
         "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
         "TYR": "Y", "VAL": "V"}


def sequences(residues_path):
    t = pd.read_csv(residues_path, sep="\t", keep_default_na=False).sort_values(["sha256", "position"])
    return t.groupby("sha256", sort=True).aa.apply("".join)


# ------------------------------------------------------------------ folding (GPU)
def fold_all(seqs, folder, chunk_size=64):
    import torch
    from transformers import AutoTokenizer, EsmForProteinFolding

    folder.mkdir(parents=True, exist_ok=True)
    todo = [s for s in seqs.index if not (folder / f"{s}.pdb").exists()]
    print(f"{len(seqs) - len(todo)} already folded, {len(todo)} to fold", flush=True)
    if not todo:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1").to(device).eval()
    if device == "cuda":
        model.esm = model.esm.half()
        torch.backends.cuda.matmul.allow_tf32 = True
    model.trunk.set_chunk_size(chunk_size)
    t0 = time.time()
    for k, sha in enumerate(sorted(todo, key=lambda s: len(seqs[s]))):
        inputs = tok([seqs[sha]], return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            out = model(**inputs)
        plddt = out["plddt"][0, :, 1].float().cpu().numpy()           # C-alpha
        if plddt.max() <= 1.0:
            plddt = plddt * 100
        pdb = model.output_to_pdb(out)[0]
        np.save(folder / f"{sha}.plddt.npy", plddt)
        (folder / f"{sha}.pdb.tmp").write_text(pdb)
        (folder / f"{sha}.pdb.tmp").rename(folder / f"{sha}.pdb")      # written last: marks the protein done
        if k % 25 == 0:
            print(f"  {k + 1}/{len(todo)} (length {len(seqs[sha])}, mean pLDDT {plddt.mean():.1f}, "
                  f"{time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ features (CPU)
def residue_features(pdb_text, plddt, sequence):
    """DataFrame(position, aa, plddt, ss, rsa) for one predicted structure; checks it matches `sequence`."""
    import io

    import pydssp
    from Bio.PDB import PDBParser
    from Bio.PDB.SASA import ShrakeRupley

    structure = PDBParser(QUIET=True).get_structure("p", io.StringIO(pdb_text))
    chain = next(structure[0].get_chains())
    res = [r for r in chain if r.id[0] == " "]
    letters = "".join(THREE.get(r.get_resname(), "X") for r in res)
    if letters != sequence:
        raise ValueError(f"structure sequence differs from the residue table ({len(letters)} vs {len(sequence)})")
    coord = np.array([[r[a].coord for a in ("N", "CA", "C", "O")] for r in res], dtype=float)
    ss = np.asarray(pydssp.assign(coord, out_type="c3"))
    ss = np.where(ss == "-", "L", ss)
    ShrakeRupley().compute(structure[0], level="R")
    rsa = np.array([r.sasa / MAX_ASA[a] for r, a in zip(res, letters)])
    return pd.DataFrame({"position": np.arange(1, len(res) + 1), "aa": list(letters), "plddt": np.asarray(plddt, float),
                         "ss": ss, "rsa": rsa})


def features_all(seqs, folder):
    frames, missing = [], []
    for sha, seq in seqs.items():
        pdb = folder / f"{sha}.pdb"
        if not pdb.exists():
            missing.append(sha)
            continue
        f = residue_features(pdb.read_text(), np.load(folder / f"{sha}.plddt.npy"), seq)
        f.insert(0, "sha256", sha)
        frames.append(f)
    return pd.concat(frames, ignore_index=True), missing


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--residues", default=None, help="default: results/residue_attribution/residues.tsv.gz")
    p.add_argument("--pdb-folder", default=None, help="default: $NESG_CACHE/esmfold")
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--features-only", action="store_true")
    args = p.parse_args(argv)
    base = runs.results_folder("residue_attribution")
    seqs = sequences(args.residues or base / "residues.tsv.gz")
    folder = Path(args.pdb_folder) if args.pdb_folder else paths.CACHE / "esmfold"
    print(f"{len(seqs)} proteins, {seqs.str.len().sum():,} residues, longest {seqs.str.len().max()}", flush=True)
    if not args.features_only:
        fold_all(seqs, folder, args.chunk_size)
    table, missing = features_all(seqs, folder)
    out = base / "structure"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "residue_structure.tsv.gz", sep="\t", index=False, float_format="%.4g")
    print(f"\n{table.sha256.nunique()} proteins with structures ({len(missing)} missing)")
    print("secondary structure:", table.ss.value_counts(normalize=True).round(3).to_dict())
    print(f"pLDDT: median {table.plddt.median():.1f}, share < 50: {(table.plddt < 50).mean():.3f}; "
          f"RSA median {table.rsa.median():.2f}")
    runs.record(out, {"experiment": "fold_structures", "model": "facebook/esmfold_v1", "proteins": int(table.sha256.nunique()),
                      "missing": missing, "pdb_folder": str(folder), "chunk_size": args.chunk_size,
                      "ss_shares": table.ss.value_counts(normalize=True).to_dict()})
    print("written to", paths.rel(out))


if __name__ == "__main__":
    main()
