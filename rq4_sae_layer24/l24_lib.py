"""Shared helpers for RQ4 Stage 2: mid-network Layer-24 SAE ablations read out by the frozen
Layer-32 probe.

Guardrails enforced here:
  * P0 is never read (absent from the in_core manifest; rq4_lib.cohort() asserts it).
  * SignalP 6.0 is never loaded: no module in rq4_sae_layer24/ opens any path under
    signalp_analysis/ or signalp6_predictions/, and no SignalP column name is referenced.
    In particular sae_ablation_layer24_fullseq/discovery_cache is NOT read: it lacks max_act
    and was produced by a SignalP-reading script.
  * Nothing outside rq4_sae_layer24/ is written. rq4_sae_layer32/ is imported read-only with
    bytecode writing disabled, so no __pycache__ appears there.
  * No per-residue tensor ever reaches disk; only per-protein 4,096-d summaries and scalars.

Conventions are inherited verbatim from rq4_sae_layer32/rq4_lib.py (cohort, probe scoring,
cluster bootstrap, Pfam pair construction, AUROC helpers).
"""
import os
import sys

sys.dont_write_bytecode = True       # must precede the rq4_lib import: keeps Stage 1 clean

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STAGE1 = os.path.join(REPO, 'rq4_sae_layer32')
sys.path.insert(0, STAGE1)
import rq4_lib as R                   # noqa: E402  (Stage 1 helpers, read-only)

OUT = HERE
CACHE_FIT = os.path.join(OUT, 'cache_p1p2')
CACHE_P4 = os.path.join(OUT, 'cache_p4')
P = R.P

# ---- Layer-24 specifics -----------------------------------------------------------------
LAYER = 24                            # hidden_states[24] == output of encoder.layer[23]
HOOK_IDX = LAYER - 1
READOUT = 32                          # hidden_states[32] == output of encoder.layer[31]
SAE_FILE = P('interprot_ref/raw/esm2_plm1280_l24_sae4096.safetensors')
PROBE_PATH = os.path.join(STAGE1, 'probe_L32.npz')
SEL_PATH = os.path.join(OUT, 'selected_features_l24.json')

# inherited constants
N, HID, NF, SAE_K = R.N, R.HID, R.NF, R.SAE_K
MAXR, NTERM = R.MAXR, R.NTERM
CKPT, CKPT_REV = R.CKPT, R.CKPT_REV
MIN_LIVE_PROTEINS = R.MIN_LIVE_PROTEINS
PRIMARY_N = R.PRIMARY_N
CONTROL_SEED = R.CONTROL_SEED
B, BOOT_SEED = R.B, R.BOOT_SEED
MIN_FAMILY_MEMBERS = 10
N_CONTROL_SETS = 3
CRITERIA = ('body_ex_cy', 'nterm_ex_cy', 'family_auroc')
ARMS = ('clean', 'body_ex_cy_all', 'nterm_ex_cy_all', 'nterm_ex_cy_pos1_30',
        'family_auroc_all', 'matched_ctrl_1', 'matched_ctrl_2', 'matched_ctrl_3')
N_FIT = 5190
N_P4 = 2366

sha256_file = R.sha256_file
cohort = R.cohort
sequences = R.sequences
log_odds = R.log_odds
build_pairs = R.build_pairs
concord = R.concord
cluster_weights = R.cluster_weights
wauc = R.wauc
pair_wauc = R.pair_wauc
ci95 = R.ci95
avg_ranks = R.avg_ranks
auroc_from_ranks = R.auroc_from_ranks
auroc_groups_from_ranks = R.auroc_groups_from_ranks
write_json = R.write_json

INPUTS = dict(R.INPUTS)
INPUTS['sae_l24'] = 'interprot_ref/raw/esm2_plm1280_l24_sae4096.safetensors'
INPUTS.pop('emb_store_l32', None)      # Stage 2 recomputes everything through the runner


def load_probe():
    return R.load_probe(PROBE_PATH)


def load_sae(device='cpu'):
    """InterProt SparseAutoencoder with the LAYER-24 checkpoint, float32, eval, frozen."""
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, P('interprot_ref/raw'))
    from sae_model import SparseAutoencoder
    sae = SparseAutoencoder(HID, NF, k=SAE_K)
    sae.load_state_dict(load_file(SAE_FILE))
    sae.eval().to(device)
    for p_ in sae.parameters():
        p_.requires_grad_(False)
    assert sae.k == SAE_K
    return sae


# ---- P1+P2 discovery cache (per-protein summaries only) ---------------------------------
CACHE_SPEC = [
    ('s_mean', 'float16', NF),        # mean over residues 1..L
    ('s_nterm', 'float16', NF),       # mean over residues 1..min(30, L)
    ('s_body', 'float16', NF),        # mean over residues 31..L (0 if L <= 30)
    ('max_act', 'float16', NF),       # max over residues 1..L
    ('scalars', 'float32', 1),        # [L]
]


def cache_path(name, cdir=CACHE_FIT):
    dt = dict((n, d) for n, d, _ in CACHE_SPEC)[name]
    return os.path.join(cdir, f'{name}.{dt}')


def open_cache(name, mode='r', rows=N_FIT, cdir=CACHE_FIT):
    dt, w = dict((n, (d, k)) for n, d, k in CACHE_SPEC)[name]
    return np.memmap(cache_path(name, cdir), dtype=dt, mode=mode, shape=(rows, w))


def cache_bytes(rows=N_FIT):
    return sum(rows * w * np.dtype(d).itemsize for _, d, w in CACHE_SPEC)


# ---- model runner -------------------------------------------------------------------------
class Runner:
    """Split ESM-2 forward pass: embeddings -> layers 1..24 -> (edit) -> layers 25..32.

    Verified bit-exact against a standard EsmModel forward pass when the encoder's extended
    attention mask is passed to every layer (see the step-2 gate). Sequences are run one at a
    time with no padding; the only batching is across ABLATION ARMS of the same protein, which
    share one length, so every arm sees an identical compute path and arm differences carry no
    batching or dtype drift.
    """

    def __init__(self, device=None):
        import torch
        from transformers import AutoTokenizer, EsmModel
        self.torch = torch
        self.dev = torch.device(device or ('mps' if torch.backends.mps.is_available() else 'cpu'))
        self.tok = AutoTokenizer.from_pretrained(CKPT, revision=CKPT_REV)
        self.model = EsmModel.from_pretrained(CKPT, revision=CKPT_REV, add_pooling_layer=False,
                                              torch_dtype=torch.float16).eval().to(self.dev)
        for p_ in self.model.parameters():
            p_.requires_grad_(False)
        self.sae = load_sae(self.dev)
        self.w_dec = self.sae.w_dec.detach()          # (4096, 1280) float32
        self.b_pre = self.sae.b_pre.detach()

    def encode(self, seq):
        s = seq[:MAXR]
        enc = self.tok([s], return_tensors='pt')
        ids = enc['input_ids'].to(self.dev)
        am = enc['attention_mask'].to(self.dev)
        assert ids.shape[1] == len(s) + 2, (ids.shape, len(s))
        return ids, am, len(s)

    def to_h24(self, ids, am):
        """embeddings + encoder.layer[0..23] -> hidden_states[24], with the extended mask."""
        t = self.torch
        ext = self.model.get_extended_attention_mask(am, ids.shape)
        h = self.model.embeddings(input_ids=ids, attention_mask=am)
        for i in range(HOOK_IDX + 1):
            r = self.model.encoder.layer[i](h, attention_mask=ext)
            h = r[0] if isinstance(r, tuple) else r
        return h, ext

    def to_h32(self, h, am, batch):
        """encoder.layer[24..31] -> hidden_states[32] for a batch of `batch` arms."""
        ext = self.model.get_extended_attention_mask(am.repeat(batch, 1), (batch, h.shape[1]))
        for i in range(HOOK_IDX + 1, READOUT):
            r = self.model.encoder.layer[i](h, attention_mask=ext)
            h = r[0] if isinstance(r, tuple) else r
        return h

    def sae_acts(self, h24, L):
        """Top-k SAE activations at the residue positions of hidden_states[24].

        Returns a (L, 4096) float32, std (L, 1), mu (L, 1). No tensor leaves the device.
        """
        x = h24[0, 1:1 + L].float()
        xn, mu, std = self.sae.LN(x)
        pre = (xn - self.sae.b_pre) @ self.sae.w_enc + self.sae.b_enc
        a = self.sae.topK_activation(pre, self.sae.k)
        return a, mu, std

    def edit_term(self, a, std, S, upto=None):
        """Error-preserving edit: the pooled decoder contribution of feature set S.

        edit[p] = (a[p, S] @ w_dec[S]) * std[p], restricted to positions p < upto when given.
        Subtracting it leaves the SAE error term (and b_pre, mu) untouched, which is what makes
        the edit error-preserving.
        """
        t = self.torch
        E = t.zeros((a.shape[0], HID), dtype=t.float32, device=a.device)
        if len(S) == 0:
            return E
        n = a.shape[0] if upto is None else min(int(upto), a.shape[0])
        if n > 0:
            E[:n] = (a[:n][:, S] @ self.w_dec[S]) * std[:n]
        return E

    def summarise(self, a, L):
        """Per-protein 4,096-d summaries used for discovery (device tensors)."""
        t = self.torch
        n1 = min(NTERM, L)
        body = (a[NTERM:].mean(0) if L > NTERM
                else t.zeros(NF, device=a.device, dtype=a.dtype))
        return dict(s_mean=a.mean(0), s_nterm=a[:n1].mean(0), s_body=body, max_act=a.amax(0))


def largest_remainder(vals, total):
    """Round a real-valued decile profile to non-negative integers summing to `total`."""
    vals = np.asarray(vals, dtype=np.float64)
    base = np.floor(vals).astype(int)
    rem = int(total - base.sum())
    if rem > 0:
        order = np.argsort(-(vals - base), kind='mergesort')
        base[order[:rem]] += 1
    elif rem < 0:
        order = np.argsort(vals - base, kind='mergesort')
        cut = 0
        for i in order:
            if base[i] > 0 and cut < -rem:
                base[i] -= 1
                cut += 1
    assert base.sum() == total and (base >= 0).all()
    return base


def matched_sets(want, live, strata, exclude, n_sets, rng):
    """Draw `n_sets` live-feature sets with the given per-decile counts, excluding `exclude`.

    Same decile-matching and shortfall-borrowing rule as rq4_sae_layer32/step3_ablate.py.
    """
    want = np.asarray(want).astype(int).copy()
    total = int(want.sum())
    pool = [live[(strata == d) & ~np.isin(live, exclude)] for d in range(10)]
    short = {}
    for d in range(10):
        if want[d] > len(pool[d]):
            short[d] = int(want[d] - len(pool[d]))
            want[d] = len(pool[d])
    for d, s in sorted(short.items()):
        while s > 0:
            spare = [(abs(q - d), q) for q in range(10) if len(pool[q]) - want[q] > 0]
            assert spare, 'live pool cannot supply a disjoint matched control'
            q = min(spare)[1]
            take = min(len(pool[q]) - want[q], s)
            want[q] += take
            s -= take
    assert want.sum() == total
    sets = [np.sort(np.concatenate([rng.choice(pool[d], size=want[d], replace=False)
                                    for d in range(10) if want[d]])) for _ in range(n_sets)]
    return sets, short
