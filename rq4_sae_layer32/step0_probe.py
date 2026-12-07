#!/usr/bin/env python3 -B
"""Step 0: deterministically refit the Layer-32 full-sequence mean-pool probe on P1+P2 and
gate on the saved P4 AUROC before any SAE work happens.

Recipe is byte-for-byte the rq1_mean_pool_cv "esm_cv_L32" arm: StandardScaler fit on P1+P2,
L2 logistic regression, C = 1e-4, lbfgs, max_iter 5000, random_state 42, on
layer_sweep/v1/emb_store/layer_32.float16 columns [0:1280] cast to float64.

Writes rq4_sae_layer32/probe_L32.npz and rq4_sae_layer32/config.json. Reads no P0, no SignalP.
"""
import datetime
import json
import os
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq4_lib as L

t0 = time.time()
os.makedirs(L.OUT, exist_ok=True)
os.makedirs(L.CACHE, exist_ok=True)

C = L.cohort()
y, fit_m, p3_m, p4_m = C['y'], C['fit'], C['p3'], C['p4']
X = L.store_l32()

p = L.fit_probe(X[fit_m], y[fit_m], L.PROBE_C)
assert p['converged'], 'probe fit did not converge'

z3, z4 = L.log_odds(X[p3_m], p), L.log_odds(X[p4_m], p)
a4 = roc_auc_score(y[p4_m], z4)
a3 = roc_auc_score(y[p3_m], z3)

ref = json.load(open(L.P(L.INPUTS['rq1cv_summary'])))
saved = ref['arms']['esm_cv_L32']['auroc']['value']
assert saved == L.P4_AUROC_REFERENCE, (saved, L.P4_AUROC_REFERENCE)
delta = abs(a4 - L.P4_AUROC_REFERENCE)
print(f'P4 AUROC refit   = {a4:.9f}')
print(f'P4 AUROC saved   = {L.P4_AUROC_REFERENCE:.9f}   |delta| = {delta:.3e}')
assert delta < L.P4_AUROC_TOL, (
    f'refit P4 AUROC {a4:.9f} does not reproduce the saved {L.P4_AUROC_REFERENCE} '
    f'within {L.P4_AUROC_TOL}; refusing to run ablations')
print(f'P3 AUROC refit   = {a3:.9f}  (saved layer_32_tuned P3 = '
      f"{ref['selection']['layer_32_tuned']['P3_auroc']})")

np.savez(os.path.join(L.OUT, 'probe_L32.npz'),
         scaler_mean=p['mean'], scaler_scale=p['scale'], coef=p['coef'],
         intercept=np.array([p['intercept']]), C=np.array([p['C']]),
         layer=np.array([L.LAYER]), fit_accessions=C['acc'][fit_m])

sae_sha = L.sha256_file(L.SAE_FILE)
cfg = {
    'stage': 'RQ4 Stage 1 - Layer-32 SAE pooled set ablations',
    'written_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'status': 'development evaluation on P3/P4; P4 is not a fresh test set (spec 2.4)',
    'guardrails': {
        'P0': 'never read; absent from the in_core manifest and asserted in rq4_lib.cohort()',
        'SignalP_6': 'never loaded; no file under signalp_analysis/ or signalp6_predictions/ '
                     'is opened by any rq4_sae_layer32 module, and no SignalP column is read',
        'writes': 'only rq4_sae_layer32/ (plus the pre-approved SAE download into '
                  'interprot_ref/raw/)',
        'cached_tensors': 'per-protein 4,096-d SAE summary vectors only; no per-residue '
                          'activation or hidden-state tensor is written to disk',
        'commits': 'none',
    },
    'cohort': {
        'source': L.INPUTS['manifest'], 'in_core': L.N,
        'P1+P2': int(fit_m.sum()), 'P3': int(p3_m.sum()), 'P4': int(p4_m.sum()),
        'P4_clusters_id30': len(set(C['clu'][p4_m])),
    },
    'probe': {
        'arm_reproduced': 'rq1_mean_pool_cv p4_summary.json arms.esm_cv_L32',
        'layer': L.LAYER, 'dims': L.HID, 'C': L.PROBE_C,
        'estimator': 'sklearn LogisticRegression(penalty=l2, solver=lbfgs, max_iter=5000, '
                     'random_state=42, class_weight=None)',
        'scaler': 'StandardScaler fit on P1+P2',
        'feature': 'mean over residue tokens h[1:1+L], L = min(len, 1022); <cls>/<eos>/padding '
                   'excluded; layer_sweep/v1/emb_store/layer_32.float16 cols [0:1280] -> float64',
        'fit_n': int(fit_m.sum()), 'n_iter': p['n_iter'], 'converged': p['converged'],
        'P4_auroc_refit': round(float(a4), 9),
        'P4_auroc_saved': L.P4_AUROC_REFERENCE,
        'P4_auroc_abs_delta': float(delta),
        'P4_auroc_tolerance': L.P4_AUROC_TOL,
        'P3_auroc_refit': round(float(a3), 9),
        'scoring': 'log_odds = ((x - scaler_mean) / scaler_scale) @ coef + intercept',
        'label_coding': {'1': 'Extracellular', '0': 'Cytoplasm'},
    },
    'sae': {
        'repo': 'liambai/InterProt-ESM2-SAEs', 'revision': '3ded2e51641df84d6b89f25430874e3a8eb42c24',
        'file': 'interprot_ref/raw/esm2_plm1280_l32_sae4096.safetensors',
        'bytes': os.path.getsize(L.SAE_FILE), 'sha256': sae_sha,
        'config': f'SparseAutoencoder(d_model={L.HID}, d_hidden={L.NF}, k={L.SAE_K})',
        'implementation': 'interprot_ref/raw/sae_model.py (authors reference, Apache-2.0)',
    },
    'esm2': {'checkpoint': L.CKPT, 'revision': L.CKPT_REV, 'device': 'mps',
             'compute_dtype': 'float16 (ESM-2) / float32 (SAE and pooling)',
             'hook': 'hidden_states[32] = output of encoder.layer[31]',
             'max_residues': L.MAXR, 'batching': 'single sequence, no padding'},
    'discovery': {
        'split': 'P1+P2 only; selections frozen in selected_features.json before P3/P4 scoring',
        'live_filter': f'active (max_act > 0) in >= {L.MIN_LIVE_PROTEINS} P1+P2 proteins that '
                       'carry >= 1 Pfam annotation (NESG live-feature convention)',
        'top_N': list(L.TOP_NS), 'primary_N': L.PRIMARY_N,
        'ranking': 'by |score|, score = criterion statistic - 0.5; ties -> lower feature id',
    },
    'ablation': {
        'raw': 'x_edit = x_raw - s_mean_std[S] @ w_dec[S]  (error-preserving; primary)',
        'recon': 'x_edit = s_mean_std[~S] @ w_dec[~S] + b_pre * mean_std + mean_mu  '
                 '(SAE reconstruction without the error term; NESG parity)',
        'controls': f'{L.N_CONTROLS} random live-feature sets of size N, seed {L.CONTROL_SEED}; '
                    'magnitude-matched (decile strata of mean |s_mean| over P1+P2) and '
                    'unstratified (direct NESG parity)',
        'bootstrap': f'paired whole-cluster, 30% identity, B={L.B}, seed {L.BOOT_SEED}; '
                     'draws identical to rq1_mean_pool / rq1_mean_pool_cv / rq3_family_parity',
        'within_family': 'pfam_any scheme from rq3_family_parity (P4: 40 mixed families, '
                         '448 unique EX-CY pairs)',
    },
    'input_sha256': {k: L.sha256_file(L.P(v)) for k, v in L.INPUTS.items()},
    'cache_bytes_planned': L.cache_bytes(),
}
L.write_json(cfg, os.path.join(L.OUT, 'config.json'))
print(f'wrote probe_L32.npz and config.json   cache plan = {L.cache_bytes()/1e6:.0f} MB '
      f'({time.time() - t0:.0f}s)')
