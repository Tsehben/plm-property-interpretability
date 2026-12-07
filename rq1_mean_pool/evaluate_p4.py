#!/usr/bin/env python3
"""RQ1 mean-pool probe: evaluate the P3-frozen layer once on P4 (development evaluation; P4 is
not a fresh test set -- see layer_sweep/v1/frozen_protocol.json). P0 never read.

Arms on P4 (all fit on P1+P2 only, frozen recipe, no refits chosen on P4):
  mean_L{sel}  : NEW 1,280-d full-sequence mean-pool probe at the P3-selected layer (primary)
  comp         : 41-d composition+length baseline, ORIGINAL-RUN parameters
                 (layer_sweep/v1/probe_parameters.npz P4_comp_L26), applied to rebuilt features
  concat_L26   : 2,560-d concat(full mean, first-30 mean) probe, ORIGINAL-RUN parameters
                 (P4_esm_L26), applied to the same float16 store
  mean_L26     : secondary, pooling-only contrast at fixed layer 26 (only if selected != 26)
Comparator reconstruction must reproduce layer_sweep/v1/p4_predictions.npz (|dp| < 1e-6) and the
saved AUROCs 0.969604 / 0.982902. Bootstrap must reproduce the saved P4_all layer26_esm_vs_comp
interval exactly (same draws as run_sweep_v2.py pboot).

Metrics: AUROC; average precision; log-loss = mean binary cross-entropy (natural log) computed
exactly from log-odds; error_rate = 1 - AUROC (as specified for RQ1; NOT a misclassification
rate); misclassification_at_0.5 reported separately and labelled. Paired whole-cluster bootstrap,
30% clusters, B=10,000, seed 42; percentile 95% intervals.
"""
import collections, csv, hashlib, json, os, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq1_lib as R

t0 = time.time()
SEL = json.load(open(os.path.join(R.OUT, 'layer_selection.json')))
assert SEL['frozen_before_any_P4_prediction']
LS = int(SEL['selected_layer'])
C = R.cohort(); acc, y, clu, part = C['acc'], C['y'], C['clu'], C['part']
fit_m, p3_m, p4_m = C['fit'], C['p3'], C['p4']
y3, y4, c4 = y[p3_m], y[p4_m], clu[p4_m]

# ------------------------------------------------------------------ new probe at selected layer
Xs = R.store(LS)
probe = R.fit_probe(Xs, y, fit_m)
z3, z4 = R.log_odds(Xs[p3_m], probe), R.log_odds(Xs[p4_m], probe)
a3 = roc_auc_score(y3, R.expit(z3))
assert abs(a3 - SEL['selected_P3_auroc']) < 5e-7, (a3, SEL['selected_P3_auroc'])
assert probe['converged']
np.savez(os.path.join(R.OUT, f'probe_mean_L{LS}.npz'),
         scaler_mean=probe['mean'], scaler_scale=probe['scale'], coef=probe['coef'],
         intercept=np.array([probe['intercept']]), layer=np.array([LS]),
         fit_accessions=acc[fit_m])
store_path = os.path.join(R.STORE, f'layer_{LS:02d}.float16')
cfg = {
    'artifact': f'frozen 1,280-d full-sequence mean-pool ESM-2 650M probe, block {LS}',
    'selected_layer': LS, 'selection': 'rq1_mean_pool/layer_selection.json (P3 only, frozen before P4)',
    'feature': {'definition': 'mean over residue tokens h[1:1+L] of HF hidden_states[layer], '
                              'L = min(len(seq), 1022); <cls>, <eos>, padding excluded',
                'dims': R.HID, 'source': f'layer_sweep/v1/emb_store/layer_{LS:02d}.float16 columns [0:1280]',
                'source_sha256': R.sha256_file(store_path), 'stored_dtype': 'float16, cast to float64',
                'model': 'facebook/esm2_t33_650M_UR50D (frozen, eval, float16 compute, float32 pooling)'},
    'preprocessing': 'StandardScaler fit on P1+P2 only (scaler_mean, scaler_scale in npz)',
    'classifier': {'estimator': 'sklearn LogisticRegression', 'penalty': 'l2', 'C': R.C_FIXED,
                   'solver': 'lbfgs', 'max_iter': R.MAXIT, 'random_state': R.SEED, 'class_weight': None,
                   'cv': 'none (C fixed, identical to layer_sweep/v1 frozen_protocol.json)',
                   'n_iter': probe['n_iter'], 'converged': probe['converged']},
    'fit_set': {'partitions': ['1', '2'], 'n': int(fit_m.sum())},
    'label_coding': {'1': 'Extracellular', '0': 'Cytoplasm'},
    'scoring': 'log_odds = ((x - scaler_mean) / scaler_scale) @ coef + intercept; prob = expit(log_odds)',
    'P3_auroc': round(a3, 6), 'P0': 'never read',
}
json.dump(cfg, open(os.path.join(R.OUT, f'probe_mean_L{LS}_config.json'), 'w'), indent=1)

with open(os.path.join(R.OUT, 'predictions_p3_p4.tsv'), 'w') as f:
    f.write('protein_id\tpartition\tcluster_id\tlabel\tlog_odds\tprob\n')
    for m, z in ((p3_m, z3), (p4_m, z4)):
        for a, pt, c, lab, zz in zip(acc[m], part[m], clu[m], y[m], z):
            f.write(f'{a}\t{pt}\t{c}\t{lab}\t{zz:.17g}\t{R.expit(zz):.17g}\n')
del Xs

# ------------------------------------------------------------------ comparators (original-run params)
PP = np.load(R.P('layer_sweep/v1/probe_parameters.npz'))
SAVED = np.load(R.P('layer_sweep/v1/p4_predictions.npz'))
assert (SAVED['acc'] == acc[p4_m]).all() and (SAVED['y'] == y4).all() and (SAVED['cluster'] == c4).all()
prm = lambda k: dict(mean=PP[f'scaler_mean__{k}'], scale=PP[f'scaler_scale__{k}'],
                     coef=PP[f'coef__{k}'], intercept=float(PP[f'intercept__{k}'][0]))

want, seqs = set(acc[p4_m]), {}
with open(R.P('DeepLoc2/esm2_probe/deeploc_pairs.tsv')) as f:  # 10,139 rows; contains no P0
    next(f)
    for line in f:
        k, s = line.rstrip('\n').split('\t')
        if k in want: seqs[k] = s
sha = {r['ACC']: r['frozen_sha256'] for r in C['man']}
assert all(hashlib.sha256(seqs[a].encode()).hexdigest() == sha[a] for a in acc[p4_m])
def fracs(s):
    n = len(s); c = collections.Counter(s)
    return [c.get(a, 0) / n for a in R.STD_AA] if n else [0.0] * 20
COMP4 = np.array([fracs(seqs[a][:R.MAX_RES]) + [np.log(min(len(seqs[a]), R.MAX_RES))]
                  + fracs(seqs[a][:R.NTERM]) for a in acc[p4_m]], dtype=np.float64)

Z = {f'mean_L{LS}': z4, 'comp': R.log_odds(COMP4, prm('P4_comp_L26')),
     'concat_L26': R.log_odds(R.store(26, slice(0, 2 * R.HID))[p4_m], prm('P4_esm_L26'))}
for k, sk, ref in (('comp', 'comp_L26', 0.969604), ('concat_L26', 'esm_L26', 0.982902)):
    dp = np.abs(R.expit(Z[k]) - SAVED[sk].astype(np.float64)).max()
    assert dp < 1e-6, (k, dp)
    assert round(roc_auc_score(y4, R.expit(Z[k])), 6) == ref, k
if LS != 26:
    X26 = R.store(26); p26 = R.fit_probe(X26, y, fit_m); Z['mean_L26'] = R.log_odds(X26[p4_m], p26); del X26
np.savez_compressed(os.path.join(R.OUT, 'p4_log_odds_all_arms.npz'), acc=acc[p4_m], y=y4, cluster=c4,
                    **Z)
print(f'arms ready ({time.time() - t0:.0f}s): {list(Z)}', flush=True)

# ------------------------------------------------------------------ metrics + paired bootstrap
W, n_clu = R.cluster_weights(c4)
assert n_clu == 1547
defined = (W[:, y4 == 1].sum(1) > 0) & (W[:, y4 == 0].sum(1) > 0)
n_undef = int((~defined).sum())

def point(z):
    p = R.expit(z); au = roc_auc_score(y4, p)
    return dict(auroc=au, average_precision=average_precision_score(y4, p),
                log_loss=float(R.bce(y4, z).mean()), error_rate=1 - au,
                misclassification_at_0p5=float(((z > 0).astype(int) != y4).mean()))

def boot(z):
    p = R.expit(z); out = collections.defaultdict(list)
    for w in W[defined]:
        out['auroc'].append(roc_auc_score(y4, p, sample_weight=w))
        out['average_precision'].append(average_precision_score(y4, p, sample_weight=w))
    out = {k: np.array(v) for k, v in out.items()}
    Wd = W[defined]; tot = Wd.sum(1)
    out['log_loss'] = Wd @ R.bce(y4, z) / tot
    out['error_rate'] = 1 - out['auroc']
    out['misclassification_at_0p5'] = Wd @ ((z > 0).astype(int) != y4).astype(float) / tot
    return out

PT, BT = {}, {}
for k, z in Z.items():
    PT[k] = point(z); BT[k] = boot(z)
    print(f"  {k:<12} AUROC {PT[k]['auroc']:.6f}  logloss {PT[k]['log_loss']:.6f}  ({time.time() - t0:.0f}s)", flush=True)

ci = lambda v: [round(float(np.percentile(v, 2.5)), 6), round(float(np.percentile(v, 97.5)), 6)]
METRICS = ['auroc', 'average_precision', 'log_loss', 'error_rate', 'misclassification_at_0p5']

# reproduction of saved interval (layer26_esm_vs_comp, P4_all)
d = BT['concat_L26']['auroc'] - BT['comp']['auroc']
dap = BT['concat_L26']['average_precision'] - BT['comp']['average_precision']
repro = {'saved': {'delta_auroc': 0.013298, 'auroc_ci95': [0.004658, 0.023729], 'ap_ci95': [0.020891, 0.086497]},
         'reproduced': {'delta_auroc': round(PT['concat_L26']['auroc'] - PT['comp']['auroc'], 6),
                        'auroc_ci95': ci(d), 'ap_ci95': ci(dap)}}
assert repro['reproduced']['auroc_ci95'] == repro['saved']['auroc_ci95'], repro
assert repro['reproduced']['ap_ci95'] == repro['saved']['ap_ci95'], repro

NEW = f'mean_L{LS}'
CMP = [(NEW, 'comp', 'primary: new mean-pool probe vs composition+length baseline'),
       (NEW, 'concat_L26', 'primary: new mean-pool probe vs previous 2,560-d concat layer-26 probe')]
if LS != 26:
    CMP.append(('mean_L26', 'concat_L26', 'secondary: pooling-only contrast at fixed layer 26 (not selected; not a replacement)'))
comparisons, tsv_rows = [], []
for A, Bk, role in CMP:
    row = {'comparison': f'{A}_minus_{Bk}', 'role': role, 'n': int(p4_m.sum()), 'n_clusters': n_clu}
    for m in METRICS:
        dv = BT[A][m] - BT[Bk][m]; lo, hi = ci(dv)
        row[m] = {'delta': round(PT[A][m] - PT[Bk][m], 6), 'ci95': [lo, hi],
                  'ci95_excludes_zero': bool(lo > 0 or hi < 0)}
        tsv_rows.append([row['comparison'], m, row[m]['delta'], lo, hi, int(row[m]['ci95_excludes_zero'])])
    comparisons.append(row)

summary = {
    'label': 'RQ1 mean-pool re-run. Development evaluation on P4 (P4 is NOT a fresh test set; '
             'it has carried earlier analyses). P0 never read.',
    'selected_layer': LS, 'selected_P3_auroc': SEL['selected_P3_auroc'],
    'P4': {'n': int(p4_m.sum()), 'n_extracellular': int(y4.sum()), 'n_cytoplasm': int((1 - y4).sum()),
           'n_clusters_id30': n_clu},
    'bootstrap': {'type': 'paired whole-cluster, 30% identity clusters, unstratified', 'B': R.B,
                  'seed': R.SEED, 'interval': 'percentile 95%', 'n_undefined_resamples_excluded': n_undef,
                  'draws': 'identical to layer_sweep/run_sweep_v2.py pboot()',
                  'reproduction_check_layer26_esm_vs_comp': repro},
    'metric_notes': {'log_loss': 'mean binary cross-entropy, natural log, exact from log-odds (no clipping)',
                     'error_rate': '1 - AUROC, as specified for RQ1; not a misclassification rate',
                     'misclassification_at_0p5': 'fraction misclassified at prob 0.5; supplementary'},
    'arms': {k: {'description': desc,
                 **{m: {'value': round(PT[k][m], 6), 'ci95': ci(BT[k][m])} for m in METRICS}}
             for k, desc in [(NEW, f'1,280-d full-sequence mean pool, block {LS} (new, P3-selected)'),
                             ('comp', '41-d composition + length baseline (original-run parameters)'),
                             ('concat_L26', '2,560-d concat(full mean, first-30 mean), block 26 (original-run parameters)'),
                             ('mean_L26', '1,280-d full-sequence mean pool, block 26 (secondary)')] if k in Z},
    'comparisons': comparisons,
    'elapsed_s': round(time.time() - t0, 1),
}
json.dump(summary, open(os.path.join(R.OUT, 'p4_summary.json'), 'w'), indent=1)
with open(os.path.join(R.OUT, 'p4_comparisons.tsv'), 'w') as f:
    f.write('comparison\tmetric\tdelta\tci95_lo\tci95_hi\tci95_excludes_zero\n')
    for r in tsv_rows: f.write('\t'.join(str(x) for x in r) + '\n')
print(json.dumps({k: summary[k] for k in ('arms', 'comparisons')}, indent=1))
print(f'done {time.time() - t0:.0f}s')
