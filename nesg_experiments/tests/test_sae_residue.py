"""experiments.sae_residue: exact feature split and streaming statistics against brute force."""

import numpy as np
import torch

from experiments import sae_residue as sr
from nesg import sae as sae_module


def _sae(d=32, F=64, k=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return sae_module.SAE(33, torch.randn(d, F, generator=g) / 4, torch.randn(F, d, generator=g) / 4,
                          torch.randn(F, generator=g) / 10, torch.randn(d, generator=g) / 10, k=k)


def test_feature_terms_plus_other_terms_reconstruct_c_exactly():
    sae = _sae()
    rng = np.random.default_rng(0)
    H = rng.normal(size=(50, 32)).astype(np.float32) * 2 + 1
    w = rng.normal(size=32)
    idx, val, std, mu = sr.encode_protein(sae, torch.from_numpy(H), sae.k)
    w_dec, b_pre = sae.w_dec.numpy().astype(float), sae.b_pre.numpy().astype(float)
    recon = (val[:, :, None] * w_dec[idx]).sum(1) + std[:, None] * b_pre + mu[:, None]
    lat, mu_t, std_t = sae_module.encode(sae, torch.from_numpy(H))
    assert np.allclose(recon, sae_module.decode(sae, lat, mu_t, std_t).numpy(), atol=1e-4)
    c = H.astype(float) @ w
    acc = sr.Accumulator(64, 1)
    err = acc.add(idx, val, std, mu, c, w_dec @ w, float(b_pre @ w), float(w.sum()), np.array([c * 0 + 1.0]),
                  np.zeros(50, int), np.zeros(50, bool), np.zeros(50, bool))
    assert np.allclose(err, (H - recon) @ w, atol=1e-4)
    feat, other = acc.variance_shares()
    assert np.isclose(feat.sum() + sum(other.values()), 1.0)


def test_streaming_correlations_match_dense():
    sae = _sae(seed=1)
    rng = np.random.default_rng(1)
    acc = sr.Accumulator(64, 2)
    dense_a, dense_p = [], []
    for _ in range(5):
        H = rng.normal(size=(30, 32)).astype(np.float32)
        idx, val, std, mu = sr.encode_protein(sae, torch.from_numpy(H), sae.k)
        p = rng.normal(size=(2, 30))
        acc.add(idx, val, std, mu, rng.normal(size=30), np.zeros(64), 0.0, 0.0, p, np.zeros(30, int),
                np.zeros(30, bool), np.zeros(30, bool))
        A = np.zeros((30, 64))
        np.add.at(A, (np.repeat(np.arange(30), idx.shape[1]), idx.ravel()), val.ravel())
        dense_a.append(A)
        dense_p.append(p)
    A, P = np.concatenate(dense_a), np.concatenate(dense_p, axis=1)
    got = acc.correlations()
    for k in range(2):
        for f in np.flatnonzero(A.std(0) > 0)[:10]:
            assert np.isclose(got[k, f], np.corrcoef(A[:, f], P[k])[0, 1], atol=1e-6)


def test_ridge_and_alpha_choice():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 10))
    y = X @ rng.normal(size=10) + 0.1 * rng.normal(size=400)
    a = sr.choose_alpha(X, y, sr.RESIDUE_ALPHAS)
    assert sr.r2(y, sr.ridge_fit(X, y, a)(X)) > 0.95


def test_judge_reads_the_key():
    import pandas as pd
    rows = [("a", 5, "selected", 0.2)] + [("a", 5, "random", v) for v in (0.5, 0.55, 0.6)]
    t = pd.DataFrame(rows, columns=["arm", "n", "kind", "m"])
    assert sr.judge(t, "a", 5, "m", 0.1)[0]
    t.loc[0, "m"] = 0.52
    assert not sr.judge(t, "a", 5, "m", 0.1)[0]
