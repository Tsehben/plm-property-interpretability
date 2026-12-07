"""experiments.localisation_residue on synthetic data with a planted N-terminal cue."""

import numpy as np
import pandas as pd

from experiments import localisation_residue as lr


def _write(tmp_path, n=240, d=24, seed=0):
    rng = np.random.default_rng(seed)
    cue = rng.normal(size=d)
    cue /= np.linalg.norm(cue)
    maps = tmp_path / "maps"
    maps.mkdir()
    rows = []
    for i in range(n):
        lab = int(i % 2)
        L = int(rng.integers(80, 160))
        seq = "".join(rng.choice(list(lr.AMINO), L))
        if lab:                                    # positives: K-rich N-terminus, and the vectors there carry the cue
            seq = "K" * 15 + seq[15:]
        H = rng.normal(size=(L, d))
        if lab:
            H[:30] += 3 * cue
        np.save(maps / f"p{i}.npy", H.astype(np.float32))
        rows.append({"id": f"p{i}", "sequence": seq, "label": lab, "split": "train" if i < 160 else "eval",
                     "group": f"g{i // 2}", "family": f"PF{i % 10}"})
    pd.DataFrame(rows).to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    return tmp_path / "t.tsv", maps


def test_terminal_enrichment_finds_a_planted_cue():
    rng = np.random.default_rng(1)
    contribs, labels = [], []
    for i in range(200):
        c = rng.normal(size=100)
        if i % 2:
            c[:30] += 2
        contribs.append(c)
        labels.append(i % 2)
    e, share, gap = lr.terminal_enrichment(contribs, labels, 30, "N")
    assert np.isclose(share, 1.0, atol=0.2) and e > 2.5
    assert abs(lr.terminal_enrichment(contribs, labels, 30, "C")[0]) < 1


def test_end_to_end_on_synthetic_maps(tmp_path):
    table, maps = _write(tmp_path)
    out = tmp_path / "out"
    lr.main(["--table", str(table), "--maps", str(maps), "--C", "0.1", "--out", str(out), "--n-shuffled", "2"])
    enr = pd.read_csv(out / "terminal_enrichment.tsv", sep="\t").set_index("end")
    assert enr.enrichment["N"] > 1.5 > enr.enrichment["C"]
    assert (out / "nterminal_deletion.tsv").exists() and (out / "pairs.tsv").exists()
    assert (out / "positional_profile.png").exists()
