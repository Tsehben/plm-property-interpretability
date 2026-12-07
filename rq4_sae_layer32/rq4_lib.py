"""Shared, read-only helpers for RQ4 Stage 1 (Layer-32 SAE set ablations).

Guardrails enforced here:
  * P0 is never read (absent from the in_core manifest; `cohort()` asserts it).
  * SignalP 6.0 is never loaded: no module in rq4_sae_layer32/ opens any path under
    signalp_analysis/ or signalp6_predictions/, and no SignalP column name is referenced.
  * Nothing outside rq4_sae_layer32/ is written. The one approved exception is the
    Layer-32 SAE checkpoint downloaded into interprot_ref/raw/ before this runs.

Conventions are inherited verbatim from rq1_mean_pool_cv/cv_lib.py (cohort, probe fit,
log-odds, cluster bootstrap draws) and rq3_family_parity/parity_lib.py (Pfam family sets,
within-family pair construction, pair-weighted AUROC).
"""
import csv
import hashlib
import json
import os
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'rq4_sae_layer32')
CACHE = os.path.join(OUT, 'cache')
P = lambda *a: os.path.join(REPO, *a)
STORE = P('layer_sweep/v1/emb_store')

# ---- cohort / model constants (all inherited, none new) --------------------------------
N, HID, NF = 10104, 1280, 4096
LAYER = 32
MAXR, NTERM = 1022, 30
SAE_K = 128
CKPT = 'facebook/esm2_t33_650M_UR50D'
CKPT_REV = '08e4846e537177426273712802403f7ba8261b6c'
SAE_FILE = P('interprot_ref/raw/esm2_plm1280_l32_sae4096.safetensors')

# probe: rq1_mean_pool_cv "esm_cv_L32" arm
PROBE_C, SEED, MAXIT = 1e-4, 42, 5000
P4_AUROC_REFERENCE = 0.989064          # rq1_mean_pool_cv/p4_summary.json arms.esm_cv_L32.auroc.value
P4_AUROC_TOL = 1e-6

# discovery / ablation
MIN_LIVE_PROTEINS = 10                 # live filter: active in >= 10 annotated P1+P2 proteins
TOP_NS = (25, 50, 100, 200)
PRIMARY_N = 200
N_CONTROLS, CONTROL_SEED = 200, 1031
B, BOOT_SEED = 10000, 42

INPUTS = {
    'manifest': 'discovery_analysis/v1/inclusion_manifest.tsv',
    'clusters': 'homology_audit/v1/cluster_membership.tsv',
    'sequences': 'DeepLoc2/esm2_probe/deeploc_pairs.tsv',
    'pfam_long': 'concept_table/concept_pfam_long.tsv',
    'emb_store_l32': 'layer_sweep/v1/emb_store/layer_32.float16',
    'rq1cv_summary': 'rq1_mean_pool_cv/p4_summary.json',
    'rq3_config': 'rq3_family_parity/config.json',
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''):
            h.update(c)
    return h.hexdigest()


# ---- cohort ----------------------------------------------------------------------------
def cohort():
    """in_core == 1 cohort in manifest order. Identical to cv_lib.cohort() plus Pfam sets."""
    man = [r for r in csv.DictReader(open(P(INPUTS['manifest'])), delimiter='\t')
           if r['in_core'] == '1']
    assert len(man) == N
    acc = np.array([r['ACC'] for r in man])
    y = np.array([int(r['target']) for r in man])
    part = np.array([r['partition'] for r in man])
    assert not (part == '0').any(), 'P0 must never enter this cohort'
    cmap = {r['ACC']: r['cluster_id30'] for r in
            csv.DictReader(open(P(INPUTS['clusters'])), delimiter='\t')}
    clu = np.array([cmap[a] for a in acc])
    sha = {r['ACC']: r['frozen_sha256'] for r in man}
    m = dict(fit=np.isin(part, ['1', '2']), p3=part == '3', p4=part == '4')
    assert (m['fit'].sum(), m['p3'].sum(), m['p4'].sum()) == (5190, 2548, 2366)
    assert len(set(clu[m['p4']])) == 1547

    pfam = {}
    with open(P(INPUTS['pfam_long'])) as f:
        rd = csv.DictReader(f, delimiter='\t')
        for r in rd:
            pfam.setdefault(r['ACC'], set()).add(r['pfam'])
    pfam_sets = [frozenset(pfam.get(a, ())) for a in acc]
    return dict(acc=acc, y=y, part=part, clu=clu, sha=sha, pfam=pfam_sets, **m)


def sequences(acc_needed, sha):
    seqs = {}
    with open(P(INPUTS['sequences'])) as f:   # 10,139 rows; contains no P0
        next(f)
        for line in f:
            k, s = line.rstrip('\n').split('\t')
            if k in acc_needed:
                seqs[k] = s
    assert all(hashlib.sha256(seqs[a].encode()).hexdigest() == sha[a] for a in acc_needed)
    return seqs


def store_l32():
    """Full-sequence mean pool at layer 32, float16 store cast to float64 (cv_lib.store)."""
    mm = np.memmap(P(INPUTS['emb_store_l32']), dtype='float16', mode='r', shape=(N, 2 * HID))
    return np.asarray(mm[:, :HID]).astype(np.float64)


# ---- probe (verbatim recipe from cv_lib.fit / cv_lib.log_odds) --------------------------
def fit_probe(X, y, C=PROBE_C):
    sc = StandardScaler().fit(X)
    with warnings.catch_warnings(record=True) as cw:
        warnings.simplefilter('always', ConvergenceWarning)
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        clf = LogisticRegression(penalty='l2', C=C, solver='lbfgs', max_iter=MAXIT,
                                 random_state=SEED).fit(sc.transform(X), y)
    return dict(mean=sc.mean_.copy(), scale=sc.scale_.copy(), coef=clf.coef_[0].copy(),
                intercept=float(clf.intercept_[0]), C=float(C), n_iter=int(clf.n_iter_[0]),
                converged=not any(issubclass(w.category, ConvergenceWarning) for w in cw))


def log_odds(X, p):
    with warnings.catch_warnings():
        # benign macOS Accelerate matmul warnings, filtered exactly as cv_lib does
        warnings.filterwarnings('ignore', category=RuntimeWarning)
        return ((X - p['mean']) / p['scale']) @ p['coef'] + p['intercept']


def load_probe(path=None):
    z = np.load(path or os.path.join(OUT, 'probe_L32.npz'), allow_pickle=False)
    return dict(mean=z['scaler_mean'], scale=z['scaler_scale'], coef=z['coef'],
                intercept=float(z['intercept'][0]), C=float(z['C'][0]))


# ---- metrics ---------------------------------------------------------------------------
def avg_ranks(X):
    """Column-wise average ranks (1-based, ties averaged). X: (n, f) -> (n, f) float64.

    scipy's C implementation; a Python tie-run loop over 4,096 columns is far too slow.
    """
    from scipy.stats import rankdata
    return rankdata(X, method='average', axis=0).astype(np.float64)


def auroc_from_ranks(R, pos_mask):
    """AUROC per column for one binary grouping, from average ranks."""
    npos = int(pos_mask.sum())
    nneg = R.shape[0] - npos
    if npos == 0 or nneg == 0:
        return np.full(R.shape[1], np.nan)
    return (R[pos_mask].sum(0) - npos * (npos + 1) / 2.0) / (npos * nneg)


def auroc_groups_from_ranks(R, group_rows, n_total):
    """AUROC per column for many binary groupings at once.

    group_rows: list of index arrays (members of each group, positives).
    Returns (n_groups, n_features).
    """
    out = np.empty((len(group_rows), R.shape[1]))
    for g, rows in enumerate(group_rows):
        npos = len(rows)
        nneg = n_total - npos
        out[g] = ((R[rows].sum(0) - npos * (npos + 1) / 2.0) / (npos * nneg)
                  if npos and nneg else np.nan)
    return out


def build_pairs(y, sets):
    """Unique (EX, CY) row pairs sharing >= 1 family. Verbatim rq3 parity_lib.build_pairs."""
    members = {}
    for i, s in enumerate(sets):
        for f in s:
            members.setdefault(f, []).append(i)
    pairs = set()
    for rows in members.values():
        rows = np.asarray(rows)
        for a in rows[y[rows] == 1]:
            for b in rows[y[rows] == 0]:
                pairs.add((int(a), int(b)))
    pr = np.array(sorted(pairs), dtype=int).reshape(-1, 2)
    I, J = pr[:, 0], pr[:, 1]
    index = {(a, b): k for k, (a, b) in enumerate(pr)}
    fam_pairs = {}
    for f, rows in members.items():
        rows = np.asarray(rows)
        ex, cy = rows[y[rows] == 1], rows[y[rows] == 0]
        if len(ex) and len(cy):
            fam_pairs[f] = np.array(sorted(index[(int(a), int(b))] for a in ex for b in cy))
    return I, J, fam_pairs


def concord(score, I, J):
    return (score[I] > score[J]) + 0.5 * (score[I] == score[J])


def cluster_weights(clu_eval, b=B, seed=BOOT_SEED):
    """Identical draws to rq1_mean_pool / rq1_mean_pool_cv / rq3_family_parity."""
    gs = sorted(set(clu_eval))
    gi = {c: i for i, c in enumerate(gs)}
    idx = np.array([gi[c] for c in clu_eval])
    rng = np.random.default_rng(seed)
    W = np.empty((b, len(clu_eval)))
    for k in range(b):
        W[k] = np.bincount(rng.choice(len(gs), size=len(gs), replace=True),
                           minlength=len(gs))[idx]
    return W, len(gs)


def wauc(score, y, W, chunk=2500):
    """Weighted AUROC per row of W; ties 1/2. Verbatim cv_lib.wauc."""
    order = np.argsort(score, kind='mergesort')
    s, yy = score[order], y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    out = np.empty(W.shape[0])
    for a in range(0, W.shape[0], chunk):
        Wc = W[a:a + chunk][:, order]
        gp = np.add.reduceat(Wc * yy, starts, axis=1)
        gn = np.add.reduceat(Wc * (1 - yy), starts, axis=1)
        before = np.cumsum(gn, axis=1) - gn
        Pp, Nn = gp.sum(1), gn.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[a:a + chunk] = np.where(Pp * Nn > 0,
                                        (gp * (before + 0.5 * gn)).sum(1) / (Pp * Nn), np.nan)
    return out


def pair_wauc(c, I, J, W, chunk=1000):
    """Pair-weighted within-family AUROC per draw; pair weight w_i * w_j (rq3 convention)."""
    out = np.full(W.shape[0], np.nan)
    for a in range(0, W.shape[0], chunk):
        Wp = W[a:a + chunk][:, I] * W[a:a + chunk][:, J]
        den = Wp.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[a:a + chunk] = np.where(den > 0, Wp @ c / den, np.nan)
    return out


def ci95(v):
    v = np.asarray(v, dtype=float)
    ok = ~np.isnan(v)
    return [round(float(np.percentile(v[ok], 2.5)), 6), round(float(np.percentile(v[ok], 97.5)), 6)]


# ---- SAE summary cache -----------------------------------------------------------------
# Per protein, per feature f (residues 1..L only; <cls>/<eos> excluded, L = min(len, 1022)):
#   s_mean[f]      = mean_p a[p, f]
#   s_mean_std[f]  = mean_p (a[p, f] * std[p])   -> pooled decoder contribution of a set S is
#                                                   s_mean_std[S] @ w_dec[S]
#   s_nterm[f]     = mean over p in 1..min(30, L)
#   s_body[f]      = mean over p in 31..L  (0 if L <= 30)
#   max_act[f]     = max_p a[p, f]
#   fire_frac[f]   = (1/L) * #{p : a[p, f] > 0}
# Plus per protein scalars mean_mu, mean_std and the recomputed float32 mean-pooled x_raw.
CACHE_SPEC = [
    ('s_mean', 'float16', NF),
    ('s_mean_std', 'float32', NF),
    ('s_nterm', 'float16', NF),
    ('s_body', 'float16', NF),
    ('max_act', 'float16', NF),
    ('fire_frac', 'float16', NF),
    ('x_raw_recomputed', 'float32', HID),
    ('scalars', 'float32', 3),          # [mean_mu, mean_std, L]
]


def cache_path(name):
    dt = dict((n, d) for n, d, _ in CACHE_SPEC)[name]
    return os.path.join(CACHE, f'{name}.{dt}')


def open_cache(name, mode='r'):
    dt, w = dict((n, (d, k)) for n, d, k in CACHE_SPEC)[name]
    return np.memmap(cache_path(name), dtype=dt, mode=mode, shape=(N, w))


def cache_bytes():
    return sum(N * w * np.dtype(d).itemsize for _, d, w in CACHE_SPEC)


def load_sae(device='cpu'):
    """InterProt SparseAutoencoder with the Layer-32 checkpoint, float32, eval, frozen."""
    import sys
    import torch
    from safetensors.torch import load_file
    sys.path.insert(0, P('interprot_ref/raw'))
    from sae_model import SparseAutoencoder      # authors' reference implementation
    sae = SparseAutoencoder(HID, NF, k=SAE_K)
    sae.load_state_dict(load_file(SAE_FILE))
    sae.eval().to(device)
    for p_ in sae.parameters():
        p_.requires_grad_(False)
    assert sae.k == SAE_K
    return sae


def write_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
