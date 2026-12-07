"""Shared, read-only loaders for the RQ1 mean-pooling re-run. P0 is never read.

Feature source: layer_sweep/v1/emb_store/layer_{LL}.float16, memmap (10104, 2560), rows in
inclusion_manifest in_core order. Columns [0:1280] = mean over residue tokens h[1:1+L],
L = min(len, 1022) (<cls>, <eos>, padding excluded) -- the full-sequence mean pool used here.
Columns [1280:2560] (first-30 mean) are never read by the new probe.
"""
import csv, hashlib, os, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'rq1_mean_pool')
STORE = os.path.join(REPO, 'layer_sweep/v1/emb_store')
N, HID, LAYERS = 10104, 1280, list(range(1, 34))
C_FIXED, SEED, MAXIT, B = 1.0, 42, 5000, 10000
STD_AA, MAX_RES, NTERM = 'ACDEFGHIKLMNPQRSTVWY', 1022, 30
P = lambda *a: os.path.join(REPO, *a)


def cohort():
    man = [r for r in csv.DictReader(open(P('discovery_analysis/v1/inclusion_manifest.tsv')),
                                     delimiter='\t') if r['in_core'] == '1']
    assert len(man) == N
    acc = np.array([r['ACC'] for r in man])
    y = np.array([int(r['target']) for r in man])
    cls = np.array([r['localisation_class'] for r in man])
    part = np.array([r['partition'] for r in man])
    assert not (part == '0').any(), 'P0 present in cohort'
    assert set(cls[y == 1]) == {'Extracellular'} and set(cls[y == 0]) == {'Cytoplasm'}
    clu_map = {r['ACC']: r['cluster_id30'] for r in csv.DictReader(
        open(P('homology_audit/v1/cluster_membership.tsv')), delimiter='\t')}
    clu = np.array([clu_map[a] for a in acc])
    m = dict(fit=np.isin(part, ['1', '2']), p3=part == '3', p4=part == '4')
    assert (m['fit'].sum(), m['p3'].sum(), m['p4'].sum()) == (5190, 2548, 2366)
    assert len(set(clu[m['p4']])) == 1547
    return dict(man=man, acc=acc, y=y, part=part, clu=clu, **m)


def store(layer, cols=slice(0, HID)):
    mm = np.memmap(os.path.join(STORE, f'layer_{layer:02d}.float16'), dtype='float16', mode='r',
                   shape=(N, 2 * HID))
    return np.asarray(mm[:, cols]).astype(np.float64)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''): h.update(chunk)
    return h.hexdigest()


def fit_probe(X, y, fit_m):
    """Frozen recipe (layer_sweep/v1/frozen_protocol.json): scaler + L2 logistic, C=1, no CV."""
    sc = StandardScaler().fit(X[fit_m])
    with warnings.catch_warnings(record=True) as cw:
        warnings.simplefilter('always', ConvergenceWarning)
        warnings.filterwarnings('ignore', category=RuntimeWarning)  # benign macOS Accelerate matmul warnings
        clf = LogisticRegression(penalty='l2', C=C_FIXED, solver='lbfgs', max_iter=MAXIT,
                                 random_state=SEED).fit(sc.transform(X[fit_m]), y[fit_m])
    conv = not any(issubclass(w.category, ConvergenceWarning) for w in cw)
    return dict(mean=sc.mean_.copy(), scale=sc.scale_.copy(), coef=clf.coef_[0].copy(),
                intercept=float(clf.intercept_[0]), n_iter=int(clf.n_iter_[0]), converged=conv)


def log_odds(X, p):
    return ((X - p['mean']) / p['scale']) @ p['coef'] + p['intercept']


def expit(z):
    """Identical to sklearn binary predict_proba[:, 1]."""
    from scipy.special import expit as _e
    return _e(z)


def bce(y, z):
    """Per-protein binary cross-entropy from log-odds (exact; no probability clipping)."""
    return np.logaddexp(0.0, -(2 * y - 1) * z)


def cluster_weights(clu_eval, b=B, seed=SEED):
    """Same draws as layer_sweep/run_sweep_v2.py pboot(): sorted clusters, default_rng(seed),
    one rng.choice(n_clusters, n_clusters, replace=True) per resample. Returns integer
    multiplicities per protein (equivalent to concatenating drawn clusters' members)."""
    gs = sorted(set(clu_eval)); gi = {c: i for i, c in enumerate(gs)}
    idx = np.array([gi[c] for c in clu_eval])
    rng = np.random.default_rng(seed)
    W = np.empty((b, len(clu_eval)), dtype=np.float64)
    for k in range(b):
        W[k] = np.bincount(rng.choice(len(gs), size=len(gs), replace=True), minlength=len(gs))[idx]
    return W, len(gs)
