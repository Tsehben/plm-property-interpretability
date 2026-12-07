#!/usr/bin/env python3
"""RQ1 mean-pool layer sweep: fit on P1+P2, compare on P3, freeze the layer. Reads NO P4 scores
and NO P0. Writes p3_layer_sweep.tsv, p3_log_odds_all_layers.npz, layer_selection.json.

Selection rule (fixed before running): highest P3 AUROC of the 1,280-d full-sequence mean-pool
ESM-only probe; exact ties broken by the lower layer index. NOTE: the original sweep selected on
the comp_plus_esm probe; this re-run selects on the mean-pool ESM-only probe, as requested.
Integrity check per layer: the 2,560-d concat probe is refit and must reproduce the saved
layer_sweep/v1/p3_layer_curves.tsv 'esm' AUROC to < 1e-6 (proves row order and store intact).
"""
import csv, json, os, sys, time, datetime
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq1_lib as R

C = R.cohort(); y, fit_m, p3_m = C['y'], C['fit'], C['p3']
y3 = y[p3_m]
saved = {int(r['layer']): float(r['auroc_P3']) for r in csv.DictReader(
    open(R.P('layer_sweep/v1/p3_layer_curves.tsv')), delimiter='\t') if r['feature_set'] == 'esm'}
print(f'fit P1+P2={fit_m.sum()}  P3={p3_m.sum()} ({y3.sum()} EX / {(1 - y3).sum()} CY)', flush=True)

rows, Z3, t0 = [], {}, time.time()
for L in R.LAYERS:
    E = R.store(L, slice(0, 2 * R.HID))
    pc = R.fit_probe(E, y, fit_m)
    a_cat = roc_auc_score(y3, R.expit(R.log_odds(E[p3_m], pc)))
    assert abs(a_cat - saved[L]) < 1e-6, f'L{L}: concat {a_cat} != saved {saved[L]}'
    Xm = E[:, :R.HID]; del E
    pm = R.fit_probe(Xm, y, fit_m)
    z = R.log_odds(Xm[p3_m], pm); p = R.expit(z); Z3[L] = z
    a = roc_auc_score(y3, p)
    rows.append(dict(layer=L, n_features=R.HID, auroc_P3=a, ap_P3=average_precision_score(y3, p),
                     log_loss_P3=float(R.bce(y3, z).mean()), error_rate_P3=1 - a,
                     auroc_P3_concat2560_reproduced=a_cat, auroc_P3_concat2560_saved=saved[L],
                     delta_auroc_mean_minus_concat=a - a_cat,
                     n_iter=pm['n_iter'], converged=pm['converged']))
    print(f"L{L:>2} mean {a:.6f}  concat {a_cat:.6f} (=saved)  d={a - a_cat:+.4f}  "
          f"it={pm['n_iter']} conv={pm['converged']}  {time.time() - t0:,.0f}s", flush=True)

assert all(r['converged'] for r in rows), 'non-converged fit: apply a documented correction to ALL layers'
cols = list(rows[0])
tsv = os.path.join(R.OUT, 'p3_layer_sweep.tsv')
with open(tsv, 'w') as f:
    f.write('\t'.join(cols) + '\n')
    for r in rows:
        f.write('\t'.join(f'{r[c]:.6f}' if isinstance(r[c], float) else str(r[c]) for c in cols) + '\n')
np.savez_compressed(os.path.join(R.OUT, 'p3_log_odds_all_layers.npz'), acc=C['acc'][p3_m], y=y3,
                    cluster=C['clu'][p3_m], **{f'mean_L{L}': Z3[L] for L in R.LAYERS})

best = max(r['auroc_P3'] for r in rows)
sel = min(r['layer'] for r in rows if r['auroc_P3'] == best)
rank = sorted(rows, key=lambda r: (-r['auroc_P3'], r['layer']))
l26 = next(r for r in rows if r['layer'] == 26)
selection = {
    'criterion': 'highest P3 AUROC of the 1,280-d full-sequence mean-pool ESM-only probe; exact ties -> lower layer index',
    'differs_from_original_sweep': 'original layer_sweep/v1 selected on comp_plus_esm (2,601-d) P3 AUROC -> layer 26',
    'selected_layer': sel, 'selected_P3_auroc': round(best, 6),
    'runner_up': {'layer': rank[1]['layer'], 'P3_auroc': round(rank[1]['auroc_P3'], 6),
                  'margin': round(best - rank[1]['auroc_P3'], 6)},
    'top5': [(r['layer'], round(r['auroc_P3'], 6)) for r in rank[:5]],
    'n_layers_within_0.001_of_best': int(sum(r['auroc_P3'] >= best - 1e-3 for r in rows)),
    'layer_26_mean_P3_auroc': round(l26['auroc_P3'], 6),
    'layer_26_concat_P3_auroc': round(l26['auroc_P3_concat2560_reproduced'], 6),
    'all_33_concat_fits_reproduce_saved': True, 'n_nonconverged_fits': 0,
    'max_n_iter': max(r['n_iter'] for r in rows),
    'p3_layer_sweep_tsv_sha256': R.sha256_file(tsv),
    'frozen_before_any_P4_prediction': True,
    'frozen_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
}
with open(os.path.join(R.OUT, 'layer_selection.json'), 'w') as f:
    json.dump(selection, f, indent=1); f.flush(); os.fsync(f.fileno())
print('\n*** SELECTION FROZEN ***\n' + json.dumps(selection, indent=1), flush=True)
