"""experiments.localisation_layers on synthetic pooled embeddings."""

import numpy as np
import pandas as pd

from experiments import localisation_layers as ll
from experiments import localisation_residue as lr


def test_layer_sweep_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    n, d, layers = 300, 32, np.array([4, 8, 33])
    rows, E = [], np.zeros((n, len(layers), d), np.float32)
    for i in range(n):
        lab = i % 2
        seq = ("MK" + "LLIVLAFLL" if lab else "MK" + "DEKSTNQRE") + "".join(rng.choice(list(lr.AMINO), int(rng.integers(60, 150))))
        h = ll.nterminal.nterminal_features(seq)["h_max"]
        for j in range(len(layers)):
            E[i, j] = rng.normal(size=d) + (j + 1) * 0.5 * lab + h * np.eye(d)[0]
        rows.append({"id": f"p{i}", "sequence": seq, "label": lab, "split": "train" if i < 200 else "eval",
                     "group": f"g{i // 3}", "family": f"PF{i % 12}" if i < 280 else "PFnew"})
    pd.DataFrame(rows).to_csv(tmp_path / "t.tsv", sep="\t", index=False)
    np.savez(tmp_path / "e.npz", ids=np.array([r["id"] for r in rows]), layers=layers, embeddings=E)
    out = tmp_path / "out"
    ll.main(["--table", str(tmp_path / "t.tsv"), "--embeddings", str(tmp_path / "e.npz"), "--out", str(out)])
    auc = pd.read_csv(out / "01_auroc_by_layer.tsv", sep="\t")
    assert list(auc.layer) == [4, 8, 33] and (auc.all_eval > 0.9).all()
    mae = pd.read_csv(out / "02_property_mae.tsv", sep="\t")
    assert mae[mae.target == "h_max"].eval_r2.min() > 0.6
    within = pd.read_csv(out / "03_within_family_auroc.tsv", sep="\t")
    assert set(within.population) == {"All eval proteins", "Unseen-family eval subset"}
    assert within[within.population == "Unseen-family eval subset"].n_proteins.iloc[0] == 20
    for f in ("01_auroc_by_layer.png", "02_property_mae.png", "03_within_family_auroc.png"):
        assert (out / f).exists()
