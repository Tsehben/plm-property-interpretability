"""Shared helpers for RQ3 family matching. Read-only on all inputs; P0 never present (in_core
manifest contains P1-P4 only); SignalP columns are never loaded (explicit usecols everywhere)."""
import hashlib, os, re
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'rq3_family_matching')
P = lambda *a: os.path.join(REPO, *a)
B, SEED, A_SMOOTH = 10000, 42, 5.0
INPUTS = {
    'manifest': 'discovery_analysis/v1/inclusion_manifest.tsv',
    'clusters': 'homology_audit/v1/cluster_membership.tsv',
    'uniprot_family_text': 'annotation_readiness/out/annotation_primary.tsv',
    'pfam_long': 'concept_table/concept_pfam_long.tsv',
    'pfam_check': 'concept_table/concept_table.tsv',
    'rq1_predictions': 'rq1_mean_pool/predictions_p3_p4.tsv',
    'rq1_log_odds': 'rq1_mean_pool/p4_log_odds_all_arms.npz',
    'rq1_summary': 'rq1_mean_pool/p4_summary.json',
}


def sha256(rel):
    h = hashlib.sha256()
    with open(P(rel), 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''): h.update(c)
    return h.hexdigest()


def uniprot_family(text):
    """Audit rule, verbatim: strip 'Belongs to the ', split on '. ', take the first segment whose
    last word is 'family' (not 'superfamily'/'subfamily'); if none, take the first segment
    (typically the superfamily level). No case normalisation."""
    if not text: return None
    segs = [s.strip() for s in re.sub(r'^Belongs to the ', '', text.strip()).rstrip('.').split('. ') if s.strip()]
    fam = [s for s in segs if re.search(r'\bfamily$', s) and not re.search(r'(super|sub)family$', s)]
    return fam[0] if fam else segs[0]


def load_core():
    man = pd.read_csv(P(INPUTS['manifest']), sep='\t', dtype=str,
                      usecols=['ACC', 'partition', 'target', 'localisation_class', 'in_core'])
    man = man[man.in_core == '1'].drop(columns='in_core').reset_index(drop=True)
    assert len(man) == 10104 and set(man.partition) == {'1', '2', '3', '4'}, 'P0 must be absent'
    man['y'] = man.target.astype(int)
    clu = pd.read_csv(P(INPUTS['clusters']), sep='\t', dtype=str, usecols=['ACC', 'cluster_id30'])
    man = man.merge(clu, on='ACC', how='left', validate='1:1')
    fam = pd.read_csv(P(INPUTS['uniprot_family_text']), sep='\t', dtype=str,
                      usecols=['ACC', 'family_similarity_text']).fillna('')
    man = man.merge(fam, on='ACC', how='left', validate='1:1')
    man['uniprot_family'] = man.family_similarity_text.fillna('').map(uniprot_family)
    pl = pd.read_csv(P(INPUTS['pfam_long']), sep='\t', dtype=str, usecols=['ACC', 'pfam'])
    arch = pl.groupby('ACC').pfam.agg(lambda s: '+'.join(sorted(set(s))))
    man['pfam_arch'] = man.ACC.map(arch)
    chk = pd.read_csv(P(INPUTS['pfam_check']), sep='\t', dtype=str, usecols=['ACC', 'pfam_ids']).fillna('')
    chk_arch = chk.set_index('ACC').pfam_ids.map(lambda s: '+'.join(sorted(set(x for x in s.split(';') if x))) or None)
    assert (man.pfam_arch.fillna('') == man.ACC.map(chk_arch).fillna('')).all(), 'pfam_long != concept_table pfam_ids'
    man['uniprot_family'] = man.uniprot_family.where(man.uniprot_family.notna(), None)
    man['pfam_arch'] = man.pfam_arch.where(man.pfam_arch.notna(), None)
    man['split'] = man.partition.map({'1': 'P1+P2', '2': 'P1+P2', '3': 'P3', '4': 'P4'})
    return man


def cluster_weights(clu_eval, b=B, seed=SEED):
    """Identical draws to rq1_mean_pool/rq1_lib.py and layer_sweep/run_sweep_v2.py pboot()."""
    gs = sorted(set(clu_eval)); gi = {c: i for i, c in enumerate(gs)}
    idx = np.array([gi[c] for c in clu_eval])
    rng = np.random.default_rng(seed)
    W = np.empty((b, len(clu_eval)), dtype=np.float64)
    for k in range(b):
        W[k] = np.bincount(rng.choice(len(gs), size=len(gs), replace=True), minlength=len(gs))[idx]
    return W, len(gs)


def wauc(score, y, W, chunk=2500):
    """Weighted AUROC for every row of W (ties count 1/2; equals sklearn roc_auc_score with
    sample_weight). NaN where a class has zero weight."""
    order = np.argsort(score, kind='mergesort'); s = score[order]; yy = y[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    out = np.empty(W.shape[0])
    for a in range(0, W.shape[0], chunk):
        Wc = W[a:a + chunk][:, order]
        gp = np.add.reduceat(Wc * yy, starts, axis=1); gn = np.add.reduceat(Wc * (1 - yy), starts, axis=1)
        before = np.cumsum(gn, axis=1) - gn
        Pp, Nn = gp.sum(1), gn.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[a:a + chunk] = np.where(Pp * Nn > 0, (gp * (before + 0.5 * gn)).sum(1) / (Pp * Nn), np.nan)
    return out


def bce_prob(y, p):
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def bce_logit(y, z):
    return np.logaddexp(0.0, -(2 * y - 1) * z)
