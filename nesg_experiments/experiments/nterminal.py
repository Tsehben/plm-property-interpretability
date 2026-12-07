"""N-terminal hydrophobicity: the mechanism tier for subcellular localisation.

Mirrors the solubility track's pair, on the same Kyte-Doolittle scale:

    solubility                       localisation
    hydrophobicity  mean KD,         h_max  max KD over a 9-residue window
                    whole sequence          inside the N-terminal region
    apr_fraction    contiguous       h_len  longest contiguous hydrophobic
                    aggregation-prone              run in that region
                    stretch

Same scale, same two concepts (intensity, extent). What differs is where you
look: solubility is spoiled by hydrophobicity anywhere, secretion needs it
concentrated at the front.

h_len is not redundant with h_max. A signal-peptide h-region runs about 7-15
residues; an N-terminal transmembrane helix runs about 18-25. Both are
hydrophobic, so h_max cannot separate them and h_len can -- which is exactly
the "uncleaved hydrophobic N-terminal segment" case that makes some proteins
look secreted when they are not.

No model, no database lookup, no curation: unlike SignalP, nothing here is
another network's prediction.
"""

from __future__ import annotations
import numpy as np

KD = {"I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
      "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
      "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5}

CHARGE = {"K": 1, "R": 1, "D": -1, "E": -1}
SMALL = set("AGSC")


def nterminal_features(sequence: str, region: int = 40, window: int = 9,
                       smooth_window: int = 5, run_threshold: float = 1.0) -> dict:
    """h_max, h_len and two secondary features for one sequence.

    region  residues searched from the N-terminus (signal peptides are
            almost always inside 40; 30 is the usual quote)
    window  sliding-window width for h_max; 9 suits a 7-15 residue h-region
    smooth_window, run_threshold
            h_len is the longest stretch whose `smooth_window` rolling mean
            KD stays above `run_threshold`. Both are knobs; check them
            against recorded annotations before the tier is load-bearing.
    """
    head = sequence[:region].upper()
    kd = np.array([KD.get(residue, 0.0) for residue in head])      # unknown residues -> 0
    if len(kd) < window:
        kd = np.pad(kd, (0, window - len(kd)))

    means = np.convolve(kd, np.ones(window) / window, mode="valid")
    h_max = float(means.max())
    h_window_start = int(means.argmax()) + 1                        # 1-based

    # Longest stretch whose local average stays hydrophobic. A plain "every
    # residue has KD > 0" run is too strict: real h-regions carry the odd S, G
    # or T (albumin's is MKWVTFISLLFLFSSAYS) and a strict run splits on them.
    smooth = np.convolve(kd, np.ones(smooth_window) / smooth_window, mode="same")
    hydrophobic = smooth > run_threshold
    h_len, h_start, run, start = 0, 0, 0, 0
    for i, flag in enumerate(hydrophobic):
        if flag:
            if run == 0:
                start = i
            run += 1
            if run > h_len:
                h_len, h_start = run, start + 1                     # 1-based
        else:
            run = 0

    after = head[h_start - 1 + h_len: h_start - 1 + h_len + 3] if h_len else ""
    return {"h_max": h_max,
            "h_len": h_len,
            "h_start": h_start,
            "h_window_start": h_window_start,
            "n_charge": sum(CHARGE.get(r, 0) for r in head[:5]),
            "c_small": (sum(r in SMALL for r in after) / len(after)) if after else np.nan}
