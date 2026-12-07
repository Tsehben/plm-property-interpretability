"""Shared helpers for the parity-aligned RQ1 refit (grouped-CV C). Read-only on all inputs;
P0 is absent from the in_core cohort; SignalP columns are never loaded."""
import collections, csv, hashlib, os, warnings
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'rq1_mean_pool_cv')
P = lambda *a: os.path.join(REPO, *a)
STORE = P('layer_sweep/v1/emb_store')
# RQ1 C=1 reference artifacts. They are committed at deeploc f7b6601 (rq1_mean_pool/). While the
# working tree was mid-restore they were read from byte-identical blobs extracted with
# `git cat-file blob f7b6601:rq1_mean_pool/<file>`; RQ1_REF overrides the location.
RQ1_REF = os.environ.get('RQ1_REF', P('rq1_mean_pool'))
R1 = lambda f: os.path.join(RQ1_REF, f)
N, HID, LAYERS = 10104, 1280, list(range(1, 34))
C_GRID = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0)
N_FOLDS, FOLD_SALT = 5, 'rq1-mean-pool-cv-v1:'
SEED, MAXIT, B = 42, 5000, 10000
STD_AA = 'ACDEFGHIKLMNPQRSTVWY'


def cohort():
    man = [r for r in csv.DictReader(open(P('discovery_analysis/v1/inclusion_manifest.tsv')), delimiter='\t')
           if r['in_core'] == '1']
    assert len(man) == N
    acc = np.array([r['ACC'] for r in man]); y = np.array([int(r['target']) for r in man])
    part = np.array([r['partition'] for r in man]); assert not (part == '0').any()
    cmap = {r['ACC']: r['cluster_id30'] for r in csv.DictReader(open(P('homology_audit/v1/cluster_membership.tsv')), delimiter='\t')}
    clu = np.array([cmap[a] for a in acc])
    m = dict(fit=np.isin(part, ['1', '2']), p3=part == '3', p4=part == '4')
    assert (m['fit'].sum(), m['p3'].sum(), m['p4'].sum()) == (5190, 2548, 2366)
    assert len(set(clu[m['p4']])) == 1547
    sha = {r['ACC']: r['frozen_sha256'] for r in man}
    return dict(acc=acc, y=y, part=part, clu=clu, sha=sha, **m)


def folds_for(clusters):
    """Deterministic group-hash folds (NESG convention): SHA256(salt + cluster)[:16] mod 5.
    Whole 30% clusters stay in one fold; no label or score information is used."""
    return np.array([int(hashlib.sha256((FOLD_SALT + c).encode()).hexdigest()[:16], 16) % N_FOLDS for c in clusters])


def store(layer):
    mm = np.memmap(os.path.join(STORE, f'layer_{layer:02d}.float16'), dtype='float16', mode='r', shape=(N, 2 * HID))
    return np.asarray(mm[:, :HID]).astype(np.float64)


def sequences(acc_needed, sha):
    seqs = {}
    with open(P('DeepLoc2/esm2_probe/deeploc_pairs.tsv')) as f:  # 10,139 rows, contains no P0
        next(f)
        for line in f:
            k, s = line.rstrip('\n').split('\t')
            if k in acc_needed: seqs[k] = s
    assert all(hashlib.sha256(seqs[a].encode()).hexdigest() == sha[a] for a in acc_needed)
    return seqs


def comp21(seq):
    """20 standard-AA counts / full original length (non-standard residues in the denominator
    only) + ln(full length). Whole sequence, no 1,022 cap, no first-30 block (NESG baseline)."""
    n = len(seq); c = collections.Counter(seq)
    return [c.get(a, 0) / n for a in STD_AA] + [np.log(n)]


def comp41(seq):
    """Original 41-d baseline, exactly layer_sweep/run_sweep_v2.py COMP."""
    def fr(s):
        n = len(s); c = collections.Counter(s)
        return [c.get(a, 0) / n for a in STD_AA] if n else [0.0] * 20
    return fr(seq[:1022]) + [np.log(min(len(seq), 1022))] + fr(seq[:30])


def fit(X, y, C):
    sc = StandardScaler().fit(X)
    with warnings.catch_warnings(record=True) as cw:
        warnings.simplefilter('always', ConvergenceWarning)
        warnings.filterwarnings('ignore', category=RuntimeWarning)  # benign macOS Accelerate matmul warnings
        clf = LogisticRegression(penalty='l2', C=C, solver='lbfgs', max_iter=MAXIT, random_state=SEED).fit(sc.transform(X), y)
    return dict(mean=sc.mean_.copy(), scale=sc.scale_.copy(), coef=clf.coef_[0].copy(), intercept=float(clf.intercept_[0]),
                C=float(C), n_iter=int(clf.n_iter_[0]),
                converged=not any(issubclass(w.category, ConvergenceWarning) for w in cw))


def log_odds(X, p):
    return ((X - p['mean']) / p['scale']) @ p['coef'] + p['intercept']


def tune_C(X, y, folds):
    """Scaler refit inside every fold; C = highest mean held-out AUROC; ties -> smaller C."""
    rows = []
    for C in C_GRID:
        aucs, nonconv = [], 0
        for k in range(N_FOLDS):
            tr, te = folds != k, folds == k
            p = fit(X[tr], y[tr], C); nonconv += (not p['converged'])
            aucs.append(roc_auc_score(y[te], log_odds(X[te], p)))
        rows.append(dict(C=C, cv_mean_auroc=float(np.mean(aucs)), cv_sd_auroc=float(np.std(aucs)),
                         fold_aurocs=aucs, n_nonconverged_folds=nonconv))
    best = min(rows, key=lambda r: (-r['cv_mean_auroc'], r['C']))
    return best['C'], rows


def bce(y, z):
    return np.logaddexp(0.0, -(2 * y - 1) * z)


def cluster_weights(clu_eval, b=B, seed=SEED):
    """Identical draws to rq1_mean_pool / layer_sweep pboot()."""
    gs = sorted(set(clu_eval)); gi = {c: i for i, c in enumerate(gs)}
    idx = np.array([gi[c] for c in clu_eval]); rng = np.random.default_rng(seed)
    W = np.empty((b, len(clu_eval)))
    for k in range(b):
        W[k] = np.bincount(rng.choice(len(gs), size=len(gs), replace=True), minlength=len(gs))[idx]
    return W, len(gs)


def wauc(score, y, W, chunk=2500):
    """Weighted AUROC per row of W; ties 1/2; equals sklearn roc_auc_score(sample_weight)."""
    order = np.argsort(score, kind='mergesort'); s = score[order]; yy = y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]; out = np.empty(W.shape[0])
    for a in range(0, W.shape[0], chunk):
        Wc = W[a:a + chunk][:, order]
        gp = np.add.reduceat(Wc * yy, starts, axis=1); gn = np.add.reduceat(Wc * (1 - yy), starts, axis=1)
        before = np.cumsum(gn, axis=1) - gn; Pp, Nn = gp.sum(1), gn.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[a:a + chunk] = np.where(Pp * Nn > 0, (gp * (before + 0.5 * gn)).sum(1) / (Pp * Nn), np.nan)
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''): h.update(c)
    return h.hexdigest()
