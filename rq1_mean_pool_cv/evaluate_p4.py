#!/usr/bin/env python3 -B
"""Step 2: single P4 evaluation of the frozen grouped-CV selection (development evaluation; P4
is not a fresh test set). P0 never read. Arms:
  esm_cv      tuned-C mean-pool probe at the P3-selected layer (new)
  esm_C1_L32  original C=1 layer-32 mean-pool probe (reference; rq1_mean_pool/probe_mean_L32.npz)
  comp21      21-d composition + ln(length), grouped-CV C (new, parity with NESG)
  comp41      41-d composition + first-30 baseline, original-run parameters (reference; RQ1 npz)
  esm_cv_L32  secondary, tuned-C layer 32, only if the selected layer is not 32
Paired whole-cluster bootstrap identical to RQ1 (B=10,000, seed 42, 1,547 clusters)."""
import json, os, sys, time
import numpy as np
from sklearn.metrics import roc_auc_score
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv_lib as L

t0 = time.time()
SEL = json.load(open(os.path.join(L.OUT, 'layer_selection.json'))); assert SEL['frozen_before_any_P4_prediction']
LS, CS, C21 = int(SEL['selected_layer']), float(SEL['selected_C']), float(SEL['comp21']['C'])
C = L.cohort(); acc, y, clu, part = C['acc'], C['y'], C['clu'], C['part']
fit_m, p3_m, p4_m = C['fit'], C['p3'], C['p4']; y3, y4, c4 = y[p3_m], y[p4_m], clu[p4_m]

RQ1 = np.load(L.R1('p4_log_odds_all_arms.npz'))
assert (RQ1['acc'] == acc[p4_m]).all() and (RQ1['y'] == y4).all() and (RQ1['cluster'] == c4).all()

# ---- new tuned-C ESM probe at selected layer
X = L.store(LS); pe = L.fit(X[fit_m], y[fit_m], CS); assert pe['converged']
z3, z4 = L.log_odds(X[p3_m], pe), L.log_odds(X[p4_m], pe)
assert abs(roc_auc_score(y3, L.expit(z3)) - SEL['selected_P3_auroc']) < 5e-7
Z = {'esm_cv': z4}
# ---- reference C=1 layer-32 probe from saved weights
X32 = X if LS == 32 else L.store(32)
ref = np.load(L.R1('probe_mean_L32.npz'))
pr = dict(mean=ref['scaler_mean'], scale=ref['scaler_scale'], coef=ref['coef'], intercept=float(ref['intercept'][0]))
Z['esm_C1_L32'] = L.log_odds(X32[p4_m], pr)
assert np.abs(Z['esm_C1_L32'] - RQ1['mean_L32']).max() < 1e-9
if LS != 32:
    p32 = L.fit(X32[fit_m], y[fit_m], SEL['layer_32_tuned']['C']); Z['esm_cv_L32'] = L.log_odds(X32[p4_m], p32)
del X, X32
# ---- baselines
seqs = L.sequences(set(acc[fit_m | p3_m | p4_m]), C['sha'])
X21 = np.array([L.comp21(seqs[a]) for a in acc])
pc = L.fit(X21[fit_m], y[fit_m], C21); assert pc['converged']
z21_3 = L.log_odds(X21[p3_m], pc); Z['comp21'] = L.log_odds(X21[p4_m], pc)
assert abs(roc_auc_score(y3, L.expit(z21_3)) - SEL['comp21']['P3_auroc']) < 5e-7
Z['comp41'] = RQ1['comp'].astype(np.float64)

# ---- save probes, config, predictions
np.savez(os.path.join(L.OUT, f'probe_esm_L{LS}_cv.npz'), scaler_mean=pe['mean'], scaler_scale=pe['scale'], coef=pe['coef'],
         intercept=np.array([pe['intercept']]), C=np.array([CS]), layer=np.array([LS]), fit_accessions=acc[fit_m])
np.savez(os.path.join(L.OUT, 'probe_comp21_cv.npz'), scaler_mean=pc['mean'], scaler_scale=pc['scale'], coef=pc['coef'],
         intercept=np.array([pc['intercept']]), C=np.array([C21]), feature_names=np.array(list(L.STD_AA) + ['ln_length']),
         fit_accessions=acc[fit_m])
cfg = {'esm_probe': {'layer': LS, 'C': CS, 'n_iter': pe['n_iter'], 'converged': pe['converged'],
                     'feature': 'mean over residue tokens h[1:1+L], L = min(len, 1022); <cls>/<eos>/padding excluded; '
                                f'layer_sweep/v1/emb_store/layer_{LS:02d}.float16 cols [0:1280]',
                     'source_sha256': L.sha256_file(os.path.join(L.STORE, f'layer_{LS:02d}.float16'))},
       'comp21_probe': {'C': C21, 'n_iter': pc['n_iter'], 'definition': SEL['comp21']['definition']},
       'classifier': {'estimator': 'sklearn LogisticRegression', 'penalty': 'l2', 'solver': 'lbfgs', 'max_iter': L.MAXIT,
                      'random_state': L.SEED, 'class_weight': None, 'scaler': 'StandardScaler fit on P1+P2 (and refit inside each CV fold)'},
       'C_selection': SEL['C_selection'], 'fit_set': {'partitions': ['1', '2'], 'n': int(fit_m.sum())},
       'label_coding': {'1': 'Extracellular', '0': 'Cytoplasm'},
       'scoring': 'log_odds = ((x - scaler_mean) / scaler_scale) @ coef + intercept; prob = expit(log_odds)', 'P0': 'never read'}
json.dump(cfg, open(os.path.join(L.OUT, 'probe_config.json'), 'w'), indent=1)
with open(os.path.join(L.OUT, 'predictions_p3_p4.tsv'), 'w') as f:
    f.write('protein_id\tpartition\tcluster_id\tlabel\tlog_odds\tprob\n')
    for m, z in ((p3_m, z3), (p4_m, z4)):
        for a, pt, c, lab, zz in zip(acc[m], part[m], clu[m], y[m], z):
            f.write(f'{a}\t{pt}\t{c}\t{lab}\t{zz:.17g}\t{L.expit(zz):.17g}\n')
np.savez_compressed(os.path.join(L.OUT, 'p4_log_odds_all_arms.npz'), acc=acc[p4_m], y=y4, cluster=c4, **Z)
print(f'arms ready ({time.time()-t0:.0f}s): {list(Z)}', flush=True)

# ---- bootstrap
W, ncl = L.cluster_weights(c4); assert ncl == 1547
ONE = np.ones((1, len(y4))); tot = W.sum(1)
ci = lambda v: [round(float(np.nanpercentile(v, 2.5)), 6), round(float(np.nanpercentile(v, 97.5)), 6)]
PT, BT = {}, {}
for k, z in Z.items():
    p = L.expit(z); l = L.bce(y4, z)
    PT[k] = dict(auroc=float(L.wauc(p, y4, ONE)[0]), log_loss=float(l.mean()), max_abs_log_odds=float(np.abs(z).max()),
                 median_abs_log_odds=float(np.median(np.abs(z))))
    assert abs(PT[k]['auroc'] - roc_auc_score(y4, p)) < 1e-12
    BT[k] = dict(auroc=L.wauc(p, y4, W), log_loss=W @ l / tot)
    for kk in (0, 9999): assert abs(BT[k]['auroc'][kk] - roc_auc_score(y4, p, sample_weight=W[kk])) < 1e-12

# reproduction gate: RQ1 mean_L32 - comp AUROC and log-loss intervals
rq1 = json.load(open(L.R1('p4_summary.json')))
r = next(c for c in rq1['comparisons'] if c['comparison'] == 'mean_L32_minus_comp')
rep = {m: ci(BT['esm_C1_L32'][m] - BT['comp41'][m]) for m in ('auroc', 'log_loss')}
assert rep['auroc'] == r['auroc']['ci95'] and rep['log_loss'] == r['log_loss']['ci95'], (rep, r)
print('RQ1 reproduction OK', rep, flush=True)

DESC = {'esm_cv': f'NEW tuned-C mean-pool ESM-2, layer {LS}, C={CS:g}', 'esm_C1_L32': 'REFERENCE C=1 mean-pool ESM-2, layer 32',
        'esm_cv_L32': f"SECONDARY tuned-C mean-pool ESM-2, layer 32, C={SEL['layer_32_tuned']['C']:g}",
        'comp21': f'NEW 21-d composition + ln(length), C={C21:g}', 'comp41': 'REFERENCE 41-d composition + first-30 (original-run, C=1)'}
arms = {k: {'description': DESC[k], 'auroc': {'value': round(PT[k]['auroc'], 6), 'ci95': ci(BT[k]['auroc'])},
            'error_rate': {'value': round(1 - PT[k]['auroc'], 6), 'ci95': [round(1 - ci(BT[k]['auroc'])[1], 6), round(1 - ci(BT[k]['auroc'])[0], 6)]},
            'log_loss': {'value': round(PT[k]['log_loss'], 6), 'ci95': ci(BT[k]['log_loss'])},
            'max_abs_log_odds': round(PT[k]['max_abs_log_odds'], 3), 'median_abs_log_odds': round(PT[k]['median_abs_log_odds'], 3)}
        for k in Z}
pairs = [(e, b) for e in ('esm_cv', 'esm_C1_L32') for b in ('comp21', 'comp41')] + [('esm_cv', 'esm_C1_L32'), ('comp21', 'comp41')]
if 'esm_cv_L32' in Z: pairs += [('esm_cv_L32', 'comp21'), ('esm_cv_L32', 'esm_C1_L32')]
comps = []
for a, b in pairs:
    row = {'comparison': f'{a}_minus_{b}'}
    for m in ('auroc', 'log_loss'):
        d = BT[a][m] - BT[b][m]; lo, hi = ci(d)
        row[m] = {'delta': round(PT[a][m] - PT[b][m], 6), 'ci95': [lo, hi], 'ci95_excludes_zero': bool(lo > 0 or hi < 0)}
    comps.append(row)
summary = {'label': 'RQ1 parity-aligned refit (grouped-CV C). Development evaluation on P4; P0 never read.',
           'selection': {k: SEL[k] for k in ('selected_layer', 'selected_C', 'selected_P3_auroc', 'layer_32_tuned', 'comp21')},
           'P4': {'n': int(len(y4)), 'n_extracellular': int(y4.sum()), 'n_cytoplasm': int((1 - y4).sum()), 'n_clusters_id30': ncl},
           'bootstrap': {'type': 'paired whole-cluster, 30% identity', 'B': L.B, 'seed': L.SEED, 'draws': 'identical to rq1_mean_pool',
                         'n_undefined': int(np.isnan(BT['esm_cv']['auroc']).sum()), 'reproduction_check_rq1_mean_L32_minus_comp': rep},
           'metric_notes': {'error_rate': '1 - AUROC', 'log_loss': 'mean BCE (natural log), exact from log-odds, no clipping'},
           'arms': arms, 'comparisons': comps, 'elapsed_s': round(time.time() - t0, 1)}
json.dump(summary, open(os.path.join(L.OUT, 'p4_summary.json'), 'w'), indent=1)
with open(os.path.join(L.OUT, 'p4_comparisons.tsv'), 'w') as f:
    f.write('comparison\tmetric\tdelta\tci95_lo\tci95_hi\tci95_excludes_zero\n')
    for c in comps:
        for m in ('auroc', 'log_loss'): f.write(f"{c['comparison']}\t{m}\t{c[m]['delta']}\t{c[m]['ci95'][0]}\t{c[m]['ci95'][1]}\t{int(c[m]['ci95_excludes_zero'])}\n")

print('\n| Arm | AUROC [95% CI] | 1−AUROC | log-loss [95% CI] | max |log-odds| |\n|---|---|---|---|---|')
for k, a in arms.items():
    print(f"| {a['description']} | {a['auroc']['value']:.4f} [{a['auroc']['ci95'][0]:.4f}, {a['auroc']['ci95'][1]:.4f}] | "
          f"{a['error_rate']['value']:.4f} | {a['log_loss']['value']:.4f} [{a['log_loss']['ci95'][0]:.4f}, {a['log_loss']['ci95'][1]:.4f}] | {a['max_abs_log_odds']:.1f} |")
print('\n| Comparison | ΔAUROC [95% CI] | Δlog-loss [95% CI] |\n|---|---|---|')
for c in comps:
    f_ = lambda m: f"{c[m]['delta']:+.4f} [{c[m]['ci95'][0]:+.4f}, {c[m]['ci95'][1]:+.4f}]{' *' if c[m]['ci95_excludes_zero'] else ''}"
    print(f"| {c['comparison']} | {f_('auroc')} | {f_('log_loss')} |")
print(f'\ndone {time.time()-t0:.0f}s')
