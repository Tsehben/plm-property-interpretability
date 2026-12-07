#!/usr/bin/env python3 -B
"""Step 2: SignalP-free Layer-32 SAE feature discovery on P1+P2 ONLY.

No P3 or P4 row of the cache is read here, and no SignalP file is opened. Selections are
written to rq4_sae_layer32/selected_features.json and must be frozen before step 3 runs.

Live filter (NESG convention): a feature is live if it is active (max_act > 0) in at least 10
P1+P2 proteins carrying >= 1 Pfam annotation.

Four ranking criteria, each scored as (statistic - 0.5) and ranked by |score|:
  nterm_ex_cy    AUROC of S_nterm   for EX vs CY over P1+P2        (Tier 2, N-terminal proxy)
  body_ex_cy     AUROC of S_body    for EX vs CY over P1+P2        (Tier 3, non-N-terminal)
  within_family  pair-weighted EX vs CY concordance of max_act over unique P1+P2 Pfam-sharing
                 EX-CY pairs                                        (NESG within-family contrast)
  family_auroc   best over P1+P2 Pfam families of the AUROC of max_act for family membership
                 vs all other P1+P2 proteins                        (Tier 1, ancestry proxy)

Usage: python3 -B rq4_sae_layer32/step2_discover.py
"""
import datetime
import json
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq4_lib as L

MIN_FAMILY_MEMBERS = 10          # NESG live threshold, reused for family-AUROC eligibility
OUT_JSON = os.path.join(L.OUT, 'selected_features.json')
OUT_TSV = os.path.join(L.OUT, 'discovery_screen_p1p2.tsv')

t0 = time.time()
C = L.cohort()
fit = C['fit']
y = C['y'][fit].astype(np.int64)
pfam = [C['pfam'][i] for i in np.flatnonzero(fit)]
nfit = int(fit.sum())
assert nfit == 5190

pr = json.load(open(os.path.join(L.CACHE, 'progress.json')))
assert pr['done'] == L.N, f"extraction incomplete: {pr['done']}/{L.N}"

print(f'P1+P2 = {nfit} ({y.sum()} EX / {(1-y).sum()} CY)', flush=True)


def fitrows(name):
    return np.asarray(L.open_cache(name)[fit], dtype=np.float64)


max_act = fitrows('max_act')
s_nterm = fitrows('s_nterm')
s_body = fitrows('s_body')
s_mean = fitrows('s_mean')
scal = np.asarray(L.open_cache('scalars')[fit], dtype=np.float64)
Lres = scal[:, 2]

# ---- live-feature filter ---------------------------------------------------------------
annotated = np.array([len(s) > 0 for s in pfam])
active_annot = (max_act[annotated] > 0).sum(0)
live = np.flatnonzero(active_annot >= L.MIN_LIVE_PROTEINS)
print(f'annotated P1+P2 proteins: {int(annotated.sum())}; '
      f'live features: {len(live)} / {L.NF} '
      f'(active in >= {L.MIN_LIVE_PROTEINS} annotated proteins)', flush=True)
assert len(live) >= max(L.TOP_NS) * 2, 'too few live features to support the control pools'

# ---- criteria --------------------------------------------------------------------------
scores, extra = {}, {}

R_nterm = L.avg_ranks(s_nterm)
scores['nterm_ex_cy'] = L.auroc_from_ranks(R_nterm, y == 1)
del R_nterm
print(f'  nterm_ex_cy done ({time.time()-t0:.0f}s)', flush=True)

R_body = L.avg_ranks(s_body)
scores['body_ex_cy'] = L.auroc_from_ranks(R_body, y == 1)
del R_body
extra['n_p1p2_with_L_le_30'] = int((Lres <= L.NTERM).sum())
print(f'  body_ex_cy done, {extra["n_p1p2_with_L_le_30"]} proteins have L <= 30 '
      f'({time.time()-t0:.0f}s)', flush=True)

# within-family pair contrast on max_act (P1+P2 Pfam-sharing EX-CY pairs)
I, J, fam_pairs = L.build_pairs(y, pfam)
extra['within_family_p1p2'] = {
    'n_unique_pairs': int(len(I)), 'n_mixed_families': int(len(fam_pairs)),
    'n_eligible_proteins': int(len(set(I.tolist()) | set(J.tolist()))),
}
print(f'  P1+P2 mixed Pfam families: {len(fam_pairs)}, unique EX-CY pairs: {len(I)}', flush=True)
wf = np.empty(L.NF)
for a in range(0, L.NF, 256):
    b = min(a + 256, L.NF)
    blk = max_act[:, a:b]
    wf[a:b] = ((blk[I] > blk[J]) + 0.5 * (blk[I] == blk[J])).mean(0)
scores['within_family'] = wf
print(f'  within_family done ({time.time()-t0:.0f}s)', flush=True)

# best-family AUROC on max_act, scored among ANNOTATED P1+P2 proteins only: an unannotated
# protein is not evidence that it lies outside the family, so it cannot serve as a negative.
ann_rows = np.flatnonzero(annotated)
ann_pos = {int(r): i for i, r in enumerate(ann_rows)}
members = {}
for i, s in enumerate(pfam):
    for f in s:
        members.setdefault(f, []).append(ann_pos[i])
n_ann = len(ann_rows)
fams = sorted(f for f, r in members.items()
              if MIN_FAMILY_MEMBERS <= len(r) <= n_ann - MIN_FAMILY_MEMBERS)
R_max = L.avg_ranks(max_act[ann_rows])
A = L.auroc_groups_from_ranks(R_max, [np.array(members[f]) for f in fams], n_ann)
del R_max
best_i = np.nanargmax(np.abs(A - 0.5), axis=0)
scores['family_auroc'] = A[best_i, np.arange(L.NF)]
best_family = [fams[k] for k in best_i]
extra['family_auroc'] = {'n_families_screened': len(fams),
                         'min_members': MIN_FAMILY_MEMBERS,
                         'scored_over': f'{n_ann} annotated P1+P2 proteins only',
                         'rule': 'per feature, the Pfam family maximising |AUROC - 0.5| of '
                                 'max_act for family membership vs the other annotated P1+P2 '
                                 'proteins'}
print(f'  family_auroc done over {len(fams)} families ({time.time()-t0:.0f}s)', flush=True)

# ---- rank and select -------------------------------------------------------------------
CRITERIA = ('nterm_ex_cy', 'body_ex_cy', 'within_family', 'family_auroc')
sel, ranking = {}, {}
for k in CRITERIA:
    s = scores[k][live] - 0.5
    # rank by |score| descending; ties -> lower feature id (live is ascending)
    order = np.lexsort((live, -np.abs(s)))
    ordered = live[order]
    ranking[k] = ordered
    sel[k] = {str(n): ordered[:n].tolist() for n in L.TOP_NS}

def jaccard(a, b):
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if (sa | sb) else float('nan')

J200 = {a: {b: round(jaccard(sel[a][str(L.PRIMARY_N)], sel[b][str(L.PRIMARY_N)]), 4)
            for b in CRITERIA} for a in CRITERIA}

mean_mag = np.abs(s_mean).mean(0)        # control-matching statistic, P1+P2 only

out = {
    'frozen_before_any_P3_or_P4_score': True,
    'frozen_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'split_used': 'P1+P2 only (5,190 proteins); no P3/P4 cache row and no SignalP file was read',
    'live_filter': {
        'rule': f'max_act > 0 in >= {L.MIN_LIVE_PROTEINS} P1+P2 proteins with >= 1 Pfam ID',
        'n_annotated_p1p2': int(annotated.sum()),
        'n_live': int(len(live)), 'n_features_total': L.NF,
        'live_features': live.tolist(),
    },
    'criteria': {k: {'statistic': k, 'score': 'statistic - 0.5', 'ranked_by': '|score|',
                     'top': sel[k],
                     'top_scores': {str(n): [round(float(scores[k][f] - 0.5), 6)
                                             for f in sel[k][str(n)]] for n in L.TOP_NS}}
                 for k in CRITERIA},
    'best_family_for_top200_family_auroc': {str(int(f)): best_family[f]
                                            for f in sel['family_auroc'][str(L.PRIMARY_N)]},
    'jaccard_top200': J200,
    'primary_N': L.PRIMARY_N,
    'control_matching_statistic': 'mean over P1+P2 of |s_mean| per feature',
    'control_mean_magnitude': {str(int(f)): round(float(mean_mag[f]), 8) for f in live},
    'notes': extra,
}
L.write_json(out, OUT_JSON)

with open(OUT_TSV, 'w') as f:
    f.write('feature\tlive\tn_active_annotated_p1p2\tmean_abs_s_mean\t'
            + '\t'.join(CRITERIA) + '\tbest_family\n')
    for i in range(L.NF):
        f.write(f'{i}\t{int(i in set(live.tolist()))}\t{int(active_annot[i])}\t'
                f'{mean_mag[i]:.8f}\t'
                + '\t'.join(f'{scores[k][i]:.6f}' for k in CRITERIA)
                + f'\t{best_family[i]}\n')

print('\n--- top-200 Jaccard overlap ---')
hdr = f"{'':15}" + ''.join(f'{c:>15}' for c in CRITERIA)
print(hdr)
for a in CRITERIA:
    print(f'{a:15}' + ''.join(f'{J200[a][b]:>15.4f}' for b in CRITERIA))
print(f'\nwrote {OUT_JSON} and {OUT_TSV} ({time.time()-t0:.0f}s)')
