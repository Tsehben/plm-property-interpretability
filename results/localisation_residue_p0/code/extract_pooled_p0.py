#!/usr/bin/env python3 -B
"""Pooled (mean-over-residues) ESM-2 Layer-32 vectors for the P0 eval proteins.

Same forward-pass convention as every other Layer-32 number in this project:
ESM-2 650M (facebook/esm2_t33_650M_UR50D @ 08e4846e) in float16 on MPS, one sequence
per pass with no padding, hidden_states[32] (output of encoder.layer[31], before
emb_layer_norm_after), residues 1..L with <cls>/<eos> dropped, L = min(len, 1022).

The per-residue tensor is reduced to its mean inside the loop and never written to
disk, so this needs ~14 MB instead of the ~19 GB a full map directory would take.
The output .npz is NOT committed (binary); regenerate it with this script.

Takes about 11 minutes for 2,712 proteins on an M-series Mac.

Usage:
    python3 -B extract_pooled_p0.py --table <work>/deeploc_ex_cy_p0.tsv \
                                    --out <work>/pooled_L32_p0.npz
"""
import argparse
import csv
import os
import sys
import time

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np

sys.dont_write_bytecode = True
CKPT, REV = "facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c"
LAYER, HID, MAXR = 32, 1280, 1022


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="eval")
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(open(a.table), delimiter="\t") if r["split"] == a.split]
    assert rows, f"no rows with split == {a.split!r}"

    import torch
    from transformers import AutoTokenizer, EsmModel
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(CKPT, revision=REV)
    model = EsmModel.from_pretrained(CKPT, revision=REV, add_pooling_layer=False,
                                     torch_dtype=torch.float16).eval().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"device={dev}  layer={LAYER}  proteins={len(rows):,}", flush=True)

    X = np.empty((len(rows), HID), dtype=np.float32)
    t0 = time.time()
    for i, r in enumerate(rows):
        s = r["sequence"]
        assert len(s) <= MAXR
        with torch.no_grad():
            enc = tok([s], return_tensors="pt")
            ids, am = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
            assert ids.shape[1] == len(s) + 2, (ids.shape, len(s))
            out = model(input_ids=ids, attention_mask=am, output_hidden_states=True)
            X[i] = out.hidden_states[LAYER][0, 1:1 + len(s)].float().mean(0).cpu().numpy()
        if (i + 1) % 250 == 0 or i + 1 == len(rows):
            el = time.time() - t0
            rate = (i + 1) / max(el, 1e-9)
            print(f"  {i+1:5d}/{len(rows)}  {el:5.0f}s  {rate:4.1f} prot/s  "
                  f"eta {(len(rows)-i-1)/max(rate,1e-9)/60:4.1f} min", flush=True)
    assert np.isfinite(X).all(), "non-finite pooled vector"

    np.savez(a.out, ids=np.array([r["id"] for r in rows]), X=X)
    print(f"wrote {a.out}  {X.shape} {X.dtype}  ({os.path.getsize(a.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
