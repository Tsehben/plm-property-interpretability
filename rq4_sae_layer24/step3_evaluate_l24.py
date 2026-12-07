#!/usr/bin/env python3 -B
"""Stage 2 step 3: evaluate the Layer-24 arm scores on P4 and write the summary tables.

Reads only rq4_sae_layer24/p4_log_odds_l24_arms.npz plus the locked selections and the cohort
labels. No model is run, no probe is refit, P0 is never read, SignalP is never loaded.

Per arm: All-P4 AUROC, dAUROC vs clean and vs the mean of the 3 matched controls (both with a
paired whole-cluster bootstrap, B=10,000, seed 42), share-any-Pfam within-family AUROC over the
rq3_family_parity scheme (40 mixed families / 448 unique EX-CY pairs), median dlog-odds on EX
and CY, and the Layer-24 edit norm vs the resulting Layer-32 pooled shift norm.

Usage: python3 -B rq4_sae_layer24/step3_evaluate_l24.py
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
import l24_lib as L

t0 = time.time()
NPZ = os.path.join(L.OUT, 'p4_log_odds_l24_arms.npz')
d = np.load(NPZ, allow_pickle=True)
arms = [str(a) for a in d['arms']]
assert tuple(arms) == L.ARMS
Z, E24, R24, S32 = d['log_odds'], d['l24_pooled_edit_l2'], d['l24_edit_rms_per_residue'], d['l32_pooled_shift_l2']
acc, y, clu = d['accessions'], d['y'], d['cluster_id30']
assert len(y) == L.N_P4
CTRL = [arms.index(f'matched_ctrl_{q}') for q in (1, 2, 3)]
sel = json.load(open(L.SEL_PATH))

C = L.cohort()
rows4 = np.flatnonzero(C['p4'])
assert list(C['acc'][rows4]) == list(acc)
I, J, fam_pairs = L.build_pairs(y, [C['pfam'][i] for i in rows4])
rq3 = json.load(open(L.P(L.INPUTS['rq3_config'])))['label_derived_facts']['pfam_any']
assert len(fam_pairs) == rq3['n_mixed_families_P4'] == 40, len(fam_pairs)
assert len(I) == rq3['n_unique_pairs_P4'] == 448, len(I)
W, ncl = L.cluster_weights(clu)
assert ncl == 1547
ex, cy = y == 1, y == 0
print(f'P4 n={len(y)} EX={int(y.sum())} clusters={ncl}; within-family scheme matches '
      f'rq3_family_parity exactly (40 families, 448 pairs)', flush=True)

# ---- bootstrap per arm --------------------------------------------------------------------
BA, BW = {}, {}
for j, a in enumerate(arms):
    BA[a] = L.wauc(Z[:, j], y, W)
    BW[a] = L.pair_wauc(L.concord(Z[:, j], I, J), I, J, W)
    print(f'  bootstrap {a} done ({time.time()-t0:.0f}s)', flush=True)
ctl_a = np.nanmean(np.column_stack([BA[arms[j]] for j in CTRL]), axis=1)
ctl_w = np.nanmean(np.column_stack([BW[arms[j]] for j in CTRL]), axis=1)
ctl_auroc_pt = float(np.mean([roc_auc_score(y, Z[:, j]) for j in CTRL]))
ctl_within_pt = float(np.mean([L.concord(Z[:, j], I, J).mean() for j in CTRL]))

clean = arms.index('clean')
rows = []
for j, a in enumerate(arms):
    dz = Z[:, j] - Z[:, clean]
    pooled_edit = E24[:, j]
    shift = S32[:, j]
    nz = pooled_edit > 0
    r = dict(
        arm=a, n_features=len(json.loads(str(d['feature_sets'][j]))),
        positions='1..L' if int(d['position_limits'][j]) < 0 else f"1..{int(d['position_limits'][j])}",
        auroc=float(roc_auc_score(y, Z[:, j])),
        d_auroc_vs_clean=float(roc_auc_score(y, Z[:, j]) - roc_auc_score(y, Z[:, clean])),
        ci_d_auroc_vs_clean=L.ci95(BA[a] - BA['clean']),
        d_auroc_vs_ctrl_mean=float(roc_auc_score(y, Z[:, j]) - ctl_auroc_pt),
        ci_d_auroc_vs_ctrl_mean=L.ci95(BA[a] - ctl_a),
        within_family_auroc=float(L.concord(Z[:, j], I, J).mean()),
        d_within_vs_clean=float(L.concord(Z[:, j], I, J).mean()
                                - L.concord(Z[:, clean], I, J).mean()),
        ci_d_within_vs_clean=L.ci95(BW[a] - BW['clean']),
        d_within_vs_ctrl_mean=float(L.concord(Z[:, j], I, J).mean() - ctl_within_pt),
        ci_d_within_vs_ctrl_mean=L.ci95(BW[a] - ctl_w),
        med_d_log_odds_EX=float(np.median(dz[ex])), med_d_log_odds_CY=float(np.median(dz[cy])),
        mean_d_log_odds_EX=float(dz[ex].mean()), mean_d_log_odds_CY=float(dz[cy].mean()),
        n_label_flips=int(((Z[:, j] > 0) != (Z[:, clean] > 0)).sum()),
        mean_l24_pooled_edit_l2=float(pooled_edit.mean()),
        median_l24_pooled_edit_l2=float(np.median(pooled_edit)),
        mean_l24_edit_rms_per_residue=float(R24[:, j].mean()),
        median_l24_edit_rms_per_residue=float(np.median(R24[:, j])),
        mean_l32_pooled_shift_l2=float(shift.mean()),
        median_l32_pooled_shift_l2=float(np.median(shift)),
        median_amplification_l32_over_l24=float(np.median(shift[nz] / pooled_edit[nz])) if nz.any() else 0.0,
        mean_amplification_l32_over_l24=float(np.mean(shift[nz] / pooled_edit[nz])) if nz.any() else 0.0,
        median_d_log_odds_per_unit_l32_shift=float(np.median(np.abs(dz[shift > 0]) / shift[shift > 0])) if (shift > 0).any() else 0.0,
    )
    rows.append(r)

# ---- contrasts of interest -------------------------------------------------------------
def contrast(a, b, label, note):
    return dict(contrast=label, arm_a=a, arm_b=b,
                d_auroc=rows[arms.index(a)]['auroc'] - rows[arms.index(b)]['auroc'],
                ci=L.ci95(BA[a] - BA[b]),
                d_within=rows[arms.index(a)]['within_family_auroc'] - rows[arms.index(b)]['within_family_auroc'],
                ci_within=L.ci95(BW[a] - BW[b]), note=note)


CON = [
    contrast('nterm_ex_cy_pos1_30', 'nterm_ex_cy_all', 'positional localisation of the N-terminal set',
             'same 200 features; difference isolates the contribution of residues 31..L'),
    contrast('body_ex_cy_all', 'nterm_ex_cy_all', 'body vs N-terminal set',
             'different feature sets, both ablated at every residue'),
    contrast('family_auroc_all', 'matched_ctrl_1', 'ancestry proxy vs a matched control',
             'tests whether sharp Pfam-family detectors carry more probe weight than magnitude-matched random features'),
]

summary = {
    'label': 'RQ4 Stage 2: Layer-24 mid-network SAE ablations, read out by the frozen Layer-32 '
             'mean-pool probe. Development evaluation on P4; P4 is not a fresh test set. '
             'P0 never read; SignalP 6.0 never loaded.',
    'written_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'edit_layer': L.LAYER, 'readout_layer': L.READOUT,
    'probe': {'frozen': 'rq4_sae_layer32/probe_L32.npz', 'sha256': L.sha256_file(L.PROBE_PATH)},
    'split': {'name': 'P4', 'n': int(len(y)), 'n_ex': int(y.sum()), 'clusters_id30': int(ncl),
              'mixed_families': len(fam_pairs), 'within_family_pairs': int(len(I))},
    'clean_auroc_runner': rows[clean]['auroc'],
    'clean_auroc_stage1_stored_embeddings': 0.989064,
    'clean_note': 'the runner recomputes every embedding in a single-sequence float16 pass, so '
                  'its clean AUROC differs from the stored-embedding reference by float16 compute '
                  'noise only; all deltas are taken against this runner clean arm',
    'control_mean': {'arms': [arms[j] for j in CTRL], 'auroc': ctl_auroc_pt,
                     'within_family_auroc': ctl_within_pt},
    'bootstrap': {'type': 'paired whole-cluster, 30% identity', 'B': L.B, 'seed': L.BOOT_SEED,
                  'draws': 'identical to rq1_mean_pool_cv / rq3_family_parity / rq4_sae_layer32'},
    'within_family_scheme': 'pfam_any from rq3_family_parity (share >= 1 Pfam ID; unique EX-CY '
                            'pairs, pair-weighted AUROC, ties 1/2)',
    'jaccard_top200': sel['jaccard_top200'],
    'controls_rule': sel['controls']['rule'],
    'definitions': {
        'l24_pooled_edit_l2': '|| mean_p edit[p] ||_2, the edit as it appears in a layer-24 mean pool',
        'l24_edit_rms_per_residue': 'sqrt(mean_p ||edit[p]||^2), the per-residue edit magnitude',
        'l32_pooled_shift_l2': '|| pooled32(arm) - pooled32(clean) ||_2',
        'amplification': 'l32_pooled_shift_l2 / l24_pooled_edit_l2 per protein; > 1 means layers '
                         '25..32 amplify the edit, < 1 means they attenuate it',
    },
    'arms': rows, 'contrasts': CON,
}
L.write_json(summary, os.path.join(L.OUT, 'rq4_l24_summary.json'))

cols = list(rows[0])
with open(os.path.join(L.OUT, 'rq4_l24_table.tsv'), 'w') as f:
    f.write('\t'.join(cols) + '\n')
    for r in rows:
        f.write('\t'.join(json.dumps(r[c]) if isinstance(r[c], list) else
                          (f'{r[c]:.8g}' if isinstance(r[c], float) else str(r[c]))
                          for c in cols) + '\n')

# ---- markdown ----------------------------------------------------------------------------
ci = lambda c: f'[{c[0]:+.4f}, {c[1]:+.4f}]'
print(f'\n\n# RQ4 Stage 2 — Layer-24 mid-network SAE ablations (frozen Layer-32 probe)\n')
print(f"Edit at hidden_states[24], layers 25–32 re-run, mean pool 1..L, Layer-32 probe (C=1e-4). "
      f"Clean P4 AUROC {rows[clean]['auroc']:.6f} "
      f"(stored-embedding reference 0.989064). "
      f"Within-family: {len(fam_pairs)} mixed Pfam families, {len(I)} unique EX–CY pairs, "
      f"{ncl} clusters.\n")

print('## All 8 arms on P4\n')
print('|arm|\\|S\\||pos|AUROC|ΔAUROC vs clean [95% CI]|ΔAUROC vs ctrl mean [95% CI]|within-fam|'
      'Δwithin vs clean [95% CI]|med Δlog-odds EX|med Δlog-odds CY|flips|')
print('|---|' + '---|' * 9)
for r in rows:
    print(f"|{r['arm']}|{r['n_features']}|{r['positions']}|{r['auroc']:.6f}|"
          f"{r['d_auroc_vs_clean']:+.6f} {ci(r['ci_d_auroc_vs_clean'])}|"
          f"{r['d_auroc_vs_ctrl_mean']:+.6f} {ci(r['ci_d_auroc_vs_ctrl_mean'])}|"
          f"{r['within_family_auroc']:.6f}|{r['d_within_vs_clean']:+.6f} "
          f"{ci(r['ci_d_within_vs_clean'])}|{r['med_d_log_odds_EX']:+.4f}|"
          f"{r['med_d_log_odds_CY']:+.4f}|{r['n_label_flips']}|")

print('\n## Layer-24 edit → Layer-32 shift (attenuation / amplification)\n')
print('|arm|median ‖edit‖₂ (L24 pooled)|mean|median per-residue edit RMS|median ‖shift‖₂ (L32 pooled)|'
      'mean|median amplification L32/L24|median \\|Δlog-odds\\| per unit L32 shift|')
print('|---|' + '---|' * 7)
for r in rows:
    print(f"|{r['arm']}|{r['median_l24_pooled_edit_l2']:.3f}|{r['mean_l24_pooled_edit_l2']:.3f}|"
          f"{r['median_l24_edit_rms_per_residue']:.3f}|{r['median_l32_pooled_shift_l2']:.3f}|"
          f"{r['mean_l32_pooled_shift_l2']:.3f}|{r['median_amplification_l32_over_l24']:.3f}|"
          f"{r['median_d_log_odds_per_unit_l32_shift']:.4f}|")

print('\n## Contrasts\n')
print('|contrast|arms|ΔAUROC [95% CI]|Δwithin-family [95% CI]|')
print('|---|---|---|---|')
for c in CON:
    print(f"|{c['contrast']}|{c['arm_a']} − {c['arm_b']}|{c['d_auroc']:+.6f} {ci(c['ci'])}|"
          f"{c['d_within']:+.6f} {ci(c['ci_within'])}|")

print('\n## Top-200 selection overlap (Jaccard, Layer 24)\n')
print('| |' + '|'.join(L.CRITERIA) + '|')
print('|---|' + '---|' * len(L.CRITERIA))
for a in L.CRITERIA:
    print(f'|**{a}**|' + '|'.join(f"{sel['jaccard_top200'][a][b]:.3f}" for b in L.CRITERIA) + '|')
print(f'\nwrote rq4_l24_summary.json and rq4_l24_table.tsv ({time.time()-t0:.0f}s)')
