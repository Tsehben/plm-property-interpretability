"""Per-protein SAE feature statistics, computed once per layer and cached.

Every experiment downstream (selection, ablation, steering) works on these
per-protein summaries, never on the residue maps, so the slow part (streaming
about 3,000 maps, 10 to 15 minutes per layer) happens once.

For protein p with residues r and feature f:

    S[p, f]     mean over r of  std_r * latent_rf    the feature's share of the
                                                     mean-pooled reconstruction
    Lmax[p, f]  max over r of latent_rf              "does it fire anywhere"
    Lhit[p, f]  fraction of residues with latent > 0
    mean_std[p], mean_mu[p]   mean over r of the normalisation constants
    pooled[p]   mean over r of the raw residue vectors (the probe's input)

The mean-pooled SAE reconstruction of every protein is then exactly

    S @ w_dec + b_pre * mean_std + mean_mu

Cache: `<paths.CACHE>/sae_stats/layerLL_<convention>.npz` (with the protein
IDs inside) plus a small `.json` describing how it was made.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import paths, sae as sae_module

ARRAYS = ("S", "Lmax", "Lhit", "mean_std", "mean_mu", "pooled")


@dataclass
class FeatureStats:
    layer: int
    sha256: np.ndarray    # (n,)
    S: np.ndarray         # (n, features)
    Lmax: np.ndarray      # (n, features)
    Lhit: np.ndarray      # (n, features)
    mean_std: np.ndarray  # (n,)
    mean_mu: np.ndarray   # (n,)
    pooled: np.ndarray    # (n, 1280)

    def reconstruction(self, sae) -> np.ndarray:
        """Mean-pooled SAE reconstruction of every protein, shape (n, 1280)."""
        w_dec, b_pre = sae.w_dec.cpu().numpy(), sae.b_pre.cpu().numpy()
        return self.S @ w_dec + b_pre[None, :] * self.mean_std[:, None] + self.mean_mu[:, None]


def protein_stats(sae, x: torch.Tensor, convention: str = "reference") -> dict:
    """The six summaries for one protein; x is (residues, 1280)."""
    latents, mu, std = sae_module.encode(sae, x, convention)
    return {
        "S": (std * latents).mean(0).cpu().numpy(),
        "Lmax": latents.max(0).values.cpu().numpy(),
        "Lhit": (latents > 0).float().mean(0).cpu().numpy(),
        "mean_std": float(std.mean()),
        "mean_mu": float(mu.mean()),
        "pooled": x.mean(0).cpu().numpy(),
    }


def cache_file(layer: int, convention: str) -> Path:
    return paths.CACHE / "sae_stats" / f"layer{layer:02d}_{convention}.npz"


def _load(file: Path, layer: int, sha256) -> FeatureStats:
    with np.load(file) as z:
        saved = z["sha256"].astype(str)
        if list(saved) != list(sha256):
            raise ValueError(f"{file.name} was built for a different protein list; delete it to rebuild")
        return FeatureStats(layer, saved, *(z[name] for name in ARRAYS))


def layer_stats(layer: int, sha256, store=None, sae=None, convention: str = "reference",
                workers: int = 6, device=None, progress: bool = True) -> FeatureStats:
    """Statistics for every protein in `sha256` at one ESM-2 layer (cached).

    store    a `maps.MapStore` (created if omitted); needs the HF token.
    sae      a loaded `sae.SAE` (downloaded if omitted).
    workers  parallel downloads; Hugging Face rate-limits above about 6.
    """
    sha256 = np.asarray(sha256).astype(str)
    file = cache_file(layer, convention)
    if file.exists():
        if progress:
            print(f"layer {layer}: using cached statistics")
        return _load(file, layer, sha256)

    if store is None:
        from . import maps

        store = maps.MapStore()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sae = (sae or sae_module.load(layer)).to(device)

    n = len(sha256)
    out = {name: np.zeros((n, sae.n_features), np.float32) for name in ("S", "Lmax", "Lhit")}
    out.update(mean_std=np.zeros(n, np.float32), mean_mu=np.zeros(n, np.float32),
               pooled=np.zeros((n, sae.w_dec.shape[1]), np.float32))
    started = time.time()
    # Worker threads only download. The SAE runs in the main thread: PyTorch called from several
    # threads at once crashed on the cluster's many-core nodes (a silent exit, then a segmentation
    # fault), and encoding one protein takes milliseconds, so there is nothing to gain from it.
    # Downloads go in batches so that only one batch of maps is held in memory at a time.
    batch = 16 * max(workers, 1)
    with ThreadPoolExecutor(workers) as pool:
        for first in range(0, n, batch):
            proteins = sha256[first:first + batch]
            for i, x in enumerate(pool.map(lambda protein: store.read_layer(protein, layer), proteins), start=first):
                result = protein_stats(sae, torch.from_numpy(x).to(device), convention)
                for name in ARRAYS:
                    out[name][i] = result[name]
                if progress and i and i % 500 == 0:
                    print(f"  layer {layer}: {i}/{n} proteins, {(time.time() - started) / 60:.1f} min", flush=True)
    if hasattr(store, "save_index"):
        store.save_index()

    # Write to a temporary file first, then move it into place in one step, so
    # an interrupted job never leaves a half-written cache behind.
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        local = Path(scratch) / file.name
        np.savez_compressed(local, sha256=sha256, **out)
        # One name per process: two jobs building the same layer at once (a build job and an experiment
        # that found no cache) would otherwise share this file, and the second replace would fail.
        partial = file.with_suffix(f".{os.getpid()}.partial")
        shutil.copyfile(local, partial)
        os.replace(partial, file)
    file.with_suffix(".json").write_text(json.dumps({
        "layer": layer, "convention": convention, "proteins": n, "k": sae.k,
        "hf_dataset_revision": getattr(store, "revision", None), "sae_revision": paths.SAE_REVISION,
        "minutes": round((time.time() - started) / 60, 1),
    }, indent=2) + "\n")
    if progress:
        print(f"layer {layer}: computed in {(time.time() - started) / 60:.1f} min -> {paths.rel(file)}")
    return FeatureStats(layer, sha256, *(out[name] for name in ARRAYS))
