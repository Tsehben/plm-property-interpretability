#!/usr/bin/env python3 -B
"""Step 1 (no P4 scores): grouped-CV C per layer on P1+P2, P3 AUROC per layer, freeze layer;
tune the 21-d composition baseline's C by the same CV. Writes cv_folds.tsv, cv_grid.tsv,
p3_layer_sweep.tsv, p3_log_odds_all_layers.npz, layer_selection.json."""
import json, os, sys, time, datetime
import numpy as np
from sklearn.metrics import roc_auc_score
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv_lib as L

t0 = time.time()
C = L.cohort(); y, fit_m, p3_m = C['y'], C['fit'], C['p3']
yf, y3 = y[fit_m], y[p3_m]
folds = L.folds_for(C['clu'][fit_m])
for k in range(L.N_FOLDS):
    assert len(set(yf[folds == k])) == 2 and len(set(yf[folds != k])) == 2
    assert not set(C['clu'][fit_m][folds == k]) & set(C['clu'][fit_m][folds != k])
with open(os.path.join(L.OUT, 'cv_folds.tsv'), 'w') as f:
    f.write('protein_id\tcluster_id\tlabel\tfold\n')
    for a, c, lab, k in zip(C['acc'][fit_m], C['clu'][fit_m], yf, folds): f.write(f'{a}\t{c}\t{lab}\t{k}\n')
fold_sizes = [dict(fold=k, n=int((folds == k).sum()), ex=int(yf[folds == k].sum()),
                   clusters=int(len(set(C['clu'][fit_m][folds == k])))) for k in range(L.N_FOLDS)]
print('folds', fold_sizes, flush=True)

grid, sweep, Z3 = [], [], {}
for layer in L.LAYERS:
    X = L.store(layer)
    Cbest, rows = L.tune_C(X[fit_m], yf, folds)
    for r in rows:
        grid.append(dict(model=f'esm_L{layer}', **{k: v for k, v in r.items() if k != 'fold_aurocs'},
                         **{f'fold{k}_auroc': v for k, v in enumerate(r['fold_aurocs'])}))
    p = L.fit(X[fit_m], yf, Cbest)
    z = L.log_odds(X[p3_m], p); Z3[layer] = z
    a = roc_auc_score(y3, L.expit(z))
    sweep.append(dict(layer=layer, C=Cbest, cv_mean_auroc=next(r['cv_mean_auroc'] for r in rows if r['C'] == Cbest),
                      auroc_P3=a, log_loss_P3=float(L.bce(y3, z).mean()), max_abs_log_odds_P3=float(np.abs(z).max()),
                      n_iter=p['n_iter'], converged=p['converged'],
                      cv_nonconverged_folds=sum(r['n_nonconverged_folds'] for r in rows)))
    print(f"L{layer:>2} C={Cbest:g} cvAUROC={sweep[-1]['cv_mean_auroc']:.4f} P3={a:.6f} "
          f"max|z|={sweep[-1]['max_abs_log_odds_P3']:.1f} conv={p['converged']} ({time.time()-t0:.0f}s)", flush=True)
assert all(r['converged'] for r in sweep), 'a final fit did not converge'

# 21-d composition baseline, same folds
seqs = L.sequences(set(C['acc']), C['sha'])
X21 = np.array([L.comp21(seqs[a]) for a in C['acc']])
C21, rows21 = L.tune_C(X21[fit_m], yf, folds)
for r in rows21:
    grid.append(dict(model='comp21', **{k: v for k, v in r.items() if k != 'fold_aurocs'},
                     **{f'fold{k}_auroc': v for k, v in enumerate(r['fold_aurocs'])}))
p21 = L.fit(X21[fit_m], yf, C21); z21 = L.log_odds(X21[p3_m], p21)
a21 = roc_auc_score(y3, L.expit(z21)); assert p21['converged']
print(f'comp21 C={C21:g} P3={a21:.6f}', flush=True)

def wtsv(path, rows):
    cols = list(rows[0])
    with open(path, 'w') as f:
        f.write('\t'.join(cols) + '\n')
        for r in rows: f.write('\t'.join(f'{r[c]:.6f}' if isinstance(r[c], float) else str(r[c]) for c in cols) + '\n')
wtsv(os.path.join(L.OUT, 'cv_grid.tsv'), grid)
tsv = os.path.join(L.OUT, 'p3_layer_sweep.tsv'); wtsv(tsv, sweep)
np.savez_compressed(os.path.join(L.OUT, 'p3_log_odds_all_layers.npz'), acc=C['acc'][p3_m], y=y3,
                    cluster=C['clu'][p3_m], comp21=z21, **{f'esm_L{k}': v for k, v in Z3.items()})

best = max(r['auroc_P3'] for r in sweep)
sel = min(r['layer'] for r in sweep if r['auroc_P3'] == best); S = next(r for r in sweep if r['layer'] == sel)
r32 = next(r for r in sweep if r['layer'] == 32)
old = json.load(open(L.R1('layer_selection.json')))
rank = sorted(sweep, key=lambda r: (-r['auroc_P3'], r['layer']))
selection = {
    'criterion': 'highest P3 AUROC of the 1,280-d full-sequence mean-pool ESM-only probe, each layer at its '
                 'grouped-CV C; exact ties -> lower layer',
    'C_selection': f'5-fold grouped CV on P1+P2 (30%-identity clusters, folds = SHA256("{L.FOLD_SALT}"+cluster)[:16] mod 5); '
                   f'grid {list(L.C_GRID)}; StandardScaler refit inside every fold; highest mean fold AUROC '
                   '(decision function); ties -> smaller C',
    'selected_layer': sel, 'selected_C': S['C'], 'selected_P3_auroc': round(best, 6),
    'selected_cv_mean_auroc': round(S['cv_mean_auroc'], 6),
    'runner_up': {'layer': rank[1]['layer'], 'C': rank[1]['C'], 'P3_auroc': round(rank[1]['auroc_P3'], 6)},
    'top5': [(r['layer'], r['C'], round(r['auroc_P3'], 6)) for r in rank[:5]],
    'layer_32_tuned': {'C': r32['C'], 'P3_auroc': round(r32['auroc_P3'], 6)},
    'layer_32_C1_reference_P3_auroc': old['selected_P3_auroc'],
    'C_counts_over_layers': {str(c): int(sum(r['C'] == c for r in sweep)) for c in L.C_GRID},
    'comp21': {'definition': '20 standard-AA counts / full length + ln(full length); whole sequence, no 1,022 cap, '
                             'no first-30 block', 'C': C21, 'P3_auroc': round(a21, 6)},
    'fold_sizes': fold_sizes, 'n_nonconverged_final_fits': 0,
    'n_nonconverged_cv_fits': int(sum(r['cv_nonconverged_folds'] for r in sweep) + sum(r['n_nonconverged_folds'] for r in rows21)),
    'p3_layer_sweep_tsv_sha256': L.sha256_file(tsv),
    'frozen_before_any_P4_prediction': True,
    'frozen_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
}
json.dump(selection, open(os.path.join(L.OUT, 'layer_selection.json'), 'w'), indent=1)
print('\n*** SELECTION FROZEN ***\n' + json.dumps({k: selection[k] for k in
      ('selected_layer', 'selected_C', 'selected_P3_auroc', 'runner_up', 'top5', 'layer_32_tuned',
       'layer_32_C1_reference_P3_auroc', 'C_counts_over_layers', 'comp21', 'n_nonconverged_cv_fits')}, indent=1))
print(f'elapsed {time.time()-t0:.0f}s')
