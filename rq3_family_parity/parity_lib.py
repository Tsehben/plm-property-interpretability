"""Shared helpers for the parity-aligned RQ3 family evaluation. Read-only on all inputs; P0 is
absent from the in_core cohort; SignalP columns are never loaded (explicit usecols)."""
import hashlib, os, re
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'rq3_family_parity')
P = lambda *a: os.path.join(REPO, *a)
B, SEED, A_SMOOTH, CHUNK = 10000, 42, 5.0, 1000
INPUTS = {
    'manifest': 'discovery_analysis/v1/inclusion_manifest.tsv',
    'clusters': 'homology_audit/v1/cluster_membership.tsv',
    'uniprot_family_text': 'annotation_readiness/out/annotation_primary.tsv',
    'pfam_long': 'concept_table/concept_pfam_long.tsv',
    'scores_npz': 'rq1_mean_pool_cv/p4_log_odds_all_arms.npz',
    'scores_tsv': 'rq1_mean_pool_cv/predictions_p3_p4.tsv',
    'rq1cv_summary': 'rq1_mean_pool_cv/p4_summary.json',
}


def sha256(rel):
    h = hashlib.sha256()
    with open(P(rel), 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''): h.update(c)
    return h.hexdigest()


def uniprot_family(text):
    """Identical to rq3_family_matching/rq3_lib.py uniprot_family()."""
    if not text: return None
    segs = [s.strip() for s in re.sub(r'^Belongs to the ', '', text.strip()).rstrip('.').split('. ') if s.strip()]
    fam = [s for s in segs if re.search(r'\bfamily$', s) and not re.search(r'(super|sub)family$', s)]
    return fam[0] if fam else segs[0]


def load_core():
    man = pd.read_csv(P(INPUTS['manifest']), sep='\t', dtype=str, usecols=['ACC', 'partition', 'target', 'in_core'])
    man = man[man.in_core == '1'].drop(columns='in_core').reset_index(drop=True)
    assert len(man) == 10104 and set(man.partition) == {'1', '2', '3', '4'}, 'P0 must be absent'
    man['y'] = man.target.astype(int)
    clu = pd.read_csv(P(INPUTS['clusters']), sep='\t', dtype=str, usecols=['ACC', 'cluster_id30'])
    man = man.merge(clu, on='ACC', how='left', validate='1:1')
    fam = pd.read_csv(P(INPUTS['uniprot_family_text']), sep='\t', dtype=str, usecols=['ACC', 'family_similarity_text']).fillna('')
    man = man.merge(fam, on='ACC', how='left', validate='1:1')
    man['uniprot_family'] = man.family_similarity_text.fillna('').map(uniprot_family)
    pl = pd.read_csv(P(INPUTS['pfam_long']), sep='\t', dtype=str, usecols=['ACC', 'pfam'])
    sets = pl.groupby('ACC').pfam.agg(frozenset).to_dict()
    man['pfam_set'] = man.ACC.map(lambda a: sets.get(a, frozenset()))
    man['uniprot_set'] = man.uniprot_family.map(lambda u: frozenset([u]) if u else frozenset())
    man['split'] = man.partition.map({'1': 'P1+P2', '2': 'P1+P2', '3': 'P3', '4': 'P4'})
    return man


def novelty(fams, ref):
    """NESG four-way rule (nesg_primary Family_Novelty notebook cell 29)."""
    if not fams: return 'unannotated'
    seen = fams & ref
    if not seen: return 'unseen_only'
    if seen == fams: return 'seen_only'
    return 'mixed'


def build_pairs(y, sets):
    """Unique (EX, CY) row pairs sharing >= 1 family (each pair once), plus family -> pair indices.
    Same convention as nesg_experiments/nesg/metrics.py within_family_pairs()."""
    members = {}
    for i, s in enumerate(sets):
        for f in s: members.setdefault(f, []).append(i)
    pairs = set()
    for rows in members.values():
        rows = np.asarray(rows)
        for a in rows[y[rows] == 1]:
            for b in rows[y[rows] == 0]: pairs.add((int(a), int(b)))
    pr = np.array(sorted(pairs), dtype=int).reshape(-1, 2)
    I, J = pr[:, 0], pr[:, 1]
    index = {(a, b): k for k, (a, b) in enumerate(pr)}
    fam_pairs = {}
    for f, rows in members.items():
        rows = np.asarray(rows); ex, cy = rows[y[rows] == 1], rows[y[rows] == 0]
        if len(ex) and len(cy):
            fam_pairs[f] = np.array(sorted(index[(int(a), int(b))] for a in ex for b in cy))
    return I, J, fam_pairs


def cluster_weights(clu_eval, b=B, seed=SEED):
    """Identical draws to rq1_mean_pool / rq1_mean_pool_cv / layer_sweep pboot()."""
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


def concord(score, I, J):
    return (score[I] > score[J]) + 0.5 * (score[I] == score[J])


def pair_draws(c, I, J, W, fam_pairs=None, chunk=CHUNK):
    """Pair-weighted (fam_pairs None) or equal-family macro AUROC per draw; pair weight w_i*w_j.
    Macro: families with zero pair weight in a draw are dropped from that draw's mean."""
    out = np.full(W.shape[0], np.nan); ndef = np.zeros(W.shape[0])
    for a in range(0, W.shape[0], chunk):
        Wp = W[a:a + chunk][:, I] * W[a:a + chunk][:, J]
        if fam_pairs is None:
            den = Wp.sum(1)
            with np.errstate(invalid='ignore', divide='ignore'):
                out[a:a + chunk] = np.where(den > 0, Wp @ c / den, np.nan)
        else:
            vals = []
            for idx in fam_pairs.values():
                d = Wp[:, idx].sum(1)
                with np.errstate(invalid='ignore', divide='ignore'):
                    vals.append(np.where(d > 0, Wp[:, idx] @ c[idx] / d, np.nan))
            V = np.column_stack(vals); ok = ~np.isnan(V)
            ndef[a:a + chunk] = ok.sum(1)
            with np.errstate(invalid='ignore'):
                out[a:a + chunk] = np.where(ok.any(1), np.nansum(V, 1) / np.maximum(ok.sum(1), 1), np.nan)
    return out, ndef


def bce_logit(y, z): return np.logaddexp(0.0, -(2 * y - 1) * z)
def bce_prob(y, p): return -(y * np.log(p) + (1 - y) * np.log1p(-p))
