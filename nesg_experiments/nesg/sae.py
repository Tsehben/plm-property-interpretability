"""InterProt sparse autoencoders for ESM-2 650M (Adams et al.; top-k, 4,096 features).

For one residue vector x (1280 numbers) the SAE does:

    mu, std   = mean and standard deviation of x over its 1280 entries
    z         = (x - mu) / (std + 1e-5) - b_pre
    latents   = keep the 128 largest entries of z @ w_enc + b_enc, ReLU, zero the rest
    x_hat     = (latents @ w_dec + b_pre) * std + mu

So each feature f adds  latents[f] * std * w_dec[f]  to the reconstruction.
That per-feature contribution is what ablation removes and steering adds.

Normalisation convention. The authors' code (`interprot_ref/raw/sae_model.py`)
uses the unbiased standard deviation (divide by 1279). The first ablation
notebook used the biased one (divide by 1280). They differ by a factor of
0.9996; "reference" is the default and "biased" reproduces the old notebook.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import paths

EPS = 1e-5


@dataclass
class SAE:
    layer: int
    w_enc: torch.Tensor  # (1280, features)
    w_dec: torch.Tensor  # (features, 1280)
    b_enc: torch.Tensor  # (features,)
    b_pre: torch.Tensor  # (1280,)
    k: int = 128

    @property
    def n_features(self) -> int:
        return self.w_enc.shape[1]

    def to(self, device) -> "SAE":
        return SAE(self.layer, *(t.to(device) for t in (self.w_enc, self.w_dec, self.b_enc, self.b_pre)), k=self.k)


def load(layer: int, device="cpu") -> SAE:
    """Download (once; cached by huggingface_hub) and load the SAE for one layer."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    if layer not in paths.LAYERS:
        raise ValueError(f"no InterProt SAE for layer {layer}; available: {paths.LAYERS}")
    file = hf_hub_download(paths.SAE_REPO, paths.SAE_FILE.format(layer=layer), revision=paths.SAE_REVISION)
    weights = {name: tensor.float() for name, tensor in load_file(file).items()}
    assert weights["w_enc"].shape[0] == 1280 and weights["w_dec"].shape == weights["w_enc"].T.shape
    return SAE(layer, weights["w_enc"], weights["w_dec"], weights["b_enc"], weights["b_pre"]).to(device)


def encode(sae: SAE, x: torch.Tensor, convention: str = "reference"):
    """Latents for residue vectors x of shape (residues, 1280).

    Returns (latents, mu, std): latents is (residues, features) with at most
    `sae.k` non-zero entries per row; mu and std are (residues, 1).
    """
    if convention not in ("reference", "biased"):
        raise ValueError("convention must be 'reference' or 'biased'")
    mu = x.mean(-1, keepdim=True)
    std = x.std(-1, keepdim=True, unbiased=(convention == "reference"))
    pre = ((x - mu) / (std + EPS) - sae.b_pre) @ sae.w_enc + sae.b_enc
    top = torch.topk(pre, k=sae.k, dim=-1, sorted=False)
    latents = torch.zeros_like(pre).scatter_(-1, top.indices, torch.relu(top.values))
    return latents, mu, std


def decode(sae: SAE, latents: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Reconstruct residue vectors from latents."""
    return (latents @ sae.w_dec + sae.b_pre) * std + mu
