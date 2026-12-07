#!/usr/bin/env python3 -B
"""Step 3: pooled Layer-32 SAE set ablations on P3 and P4 with the frozen probe.

Modes
  raw    (primary, error-preserving) x_edit = x_raw - sum_{f in S} s_mean_std[f] * w_dec[f]
  recon  (NESG parity)               x_edit = recon_full - (same term), recon_full being the
                                     pooled SAE reconstruction, so the SAE error is dropped

Both modes subtract the identical term, so the per-protein log-odds SHIFT is the same in each;
only the baseline differs. Because the probe is linear, that shift is a dot product:

  z(x - C) - z(x) = -C @ (coef / scale)
                  = -(s_mean_std[:, S] @ w_dec[S]) @ (coef / scale)
                  = -s_mean_std[:, S] @ u[S],     u = w_dec @ (coef / scale)   (4,096-vector)

so every set costs one gather-and-sum. The identity is verified against the full
1,280-dimensional path before any result is produced.

P0 never read. SignalP never loaded. Selections are read frozen from selected_features.json.

Usage: python3 -B rq4_sae_layer32/step3_ablate.py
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

CRITERIA = ('nterm_ex_cy', 'body_ex_cy', 'within_family', 'family_auroc')
MODES = ('raw', 'recon')
SPLITS = ('P4', 'P3')
BOOT_SPLITS = ('P4', 'P3')          # target-vs-clean CI everywhere
CONTROL_BOOT = ('P4',)              # per-draw control CIs (primary N, raw mode) on P4
t0 = time.time()

SEL = json.load(open(os.path.join(L.OUT, 'selected_features.json')))
assert SEL['frozen_before_any_P3_or_P4_score']
live = np.array(SEL['live_filter']['live_features'])
mean_mag = np.array([SEL['control_mean_magnitude'][str(int(f))] for f in live])

C = L.cohort()
probe = L.load_probe()
sae = L.load_sae('cpu')
w_dec = sae.w_dec.detach().numpy().astype(np.float64)      # (4096, 1280)
b_pre = sae.b_pre.detach().numpy().astype(np.float64)

v = probe['coef'] / probe['scale']                          # (1280,)
u = w_dec @ v                                               # (4096,) log-odds per unit s_mean_std
store = L.store_l32()
sms_all = L.open_cache('s_mean_std')
scal_all = L.open_cache('scalars')

rq3 = json.load(open(L.P(L.INPUTS['rq3_config'])))
RQ3_P4 = rq3['label_derived_facts']['pfam_any']

# ---- per-split state --------------------------------------------------------------------
SP = {}
for sp in SPLITS:
    m = C['p4'] if sp == 'P4' else C['p3']
    rows = np.flatnonzero(m)
    sms = np.asarray(sms_all[rows], dtype=np.float64)
    sc = np.asarray(scal_all[rows], dtype=np.float64)
    x_raw = store[rows]
    recon_full = sms @ w_dec + np.outer(sc[:, 1], b_pre) + sc[:, 0][:, None]
    y = C['y'][rows]
    pf = [C['pfam'][i] for i in rows]
    I, J, fam_pairs = L.build_pairs(y, pf)
    W, ncl = L.cluster_weights(C['clu'][rows])
    SP[sp] = dict(rows=rows, y=y, clu=C['clu'][rows], P=sms * u[None, :], W=W, ncl=ncl,
                  I=I, J=J, n_mixed=len(fam_pairs),
                  z_clean=dict(raw=L.log_odds(x_raw, probe),
                               recon=L.log_odds(recon_full, probe)),
                  x_raw=x_raw, recon_full=recon_full, sms=sms)
    print(f'{sp}: n={len(rows)} EX={int(y.sum())} clusters={ncl} '
          f'mixed_families={len(fam_pairs)} pairs={len(I)}', flush=True)

assert SP['P4']['n_mixed'] == RQ3_P4['n_mixed_families_P4'] == 40, SP['P4']['n_mixed']
assert len(SP['P4']['I']) == RQ3_P4['n_unique_pairs_P4'] == 448, len(SP['P4']['I'])
print('P4 within-family structure matches rq3_family_parity exactly (40 families, 448 pairs)',
      flush=True)

# ---- linearity gate ---------------------------------------------------------------------
_s = SP['P4']
_sel = np.array(SEL['criteria']['nterm_ex_cy']['top'][str(L.PRIMARY_N)])
_full = L.log_odds(_s['x_raw'] - _s['sms'][:, _sel] @ w_dec[_sel], probe)
_fast = _s['z_clean']['raw'] - _s['P'][:, _sel].sum(1)
GATE = float(np.abs(_full - _fast).max())
print(f'linearity gate: max |full-path - dot-product| log-odds = {GATE:.3e}', flush=True)
assert GATE < 1e-6, GATE
del _full, _fast
for sp in SPLITS:          # only needed for the gate; P + z_clean carry the ablation algebra
    for key in ('sms', 'x_raw', 'recon_full'):
        del SP[sp][key]
del store

# ---- control sets -------------------------------------------------------------------------
rng = np.random.default_rng(L.CONTROL_SEED)
deciles = np.quantile(mean_mag, np.linspace(0, 1, 11))
deciles[0], deciles[-1] = -np.inf, np.inf
strata = np.clip(np.digitize(mean_mag, deciles[1:-1]), 0, 9)

controls = {}
for n in L.TOP_NS:
    controls[('unstratified', None, n)] = [
        rng.choice(live, size=n, replace=False) for _ in range(L.N_CONTROLS)]
pos = {int(f): i for i, f in enumerate(live)}
borrowed = {}
for k in CRITERIA:
    for n in L.TOP_NS:
        tgt = np.array(SEL['criteria'][k]['top'][str(n)])
        want = np.bincount(strata[[pos[int(f)] for f in tgt]], minlength=10).astype(int)
        pool = [live[(strata == d) & ~np.isin(live, tgt)] for d in range(10)]
        # a criterion can concentrate its top-N inside one decile, leaving that decile unable
        # to supply a disjoint control; move the shortfall to the nearest decile with spare
        # capacity rather than silently sampling the same feature twice
        short_by_d = {}
        for d in range(10):
            if want[d] > len(pool[d]):
                short_by_d[d] = int(want[d] - len(pool[d]))
                want[d] = len(pool[d])
        for d, s in sorted(short_by_d.items()):
            while s > 0:
                spare = [(abs(q - d), q) for q in range(10) if len(pool[q]) - want[q] > 0]
                assert spare, (k, n, 'live pool cannot supply a disjoint matched control')
                q = min(spare)[1]
                take = min(len(pool[q]) - want[q], s)
                want[q] += take
                s -= take
        if short_by_d:
            borrowed[f'{k}_N{n}'] = short_by_d
        assert want.sum() == n, (k, n, want.sum())
        controls[('matched', k, n)] = [
            np.concatenate([rng.choice(pool[d], size=want[d], replace=False)
                            for d in range(10) if want[d]]) for _ in range(L.N_CONTROLS)]
if borrowed:
    print(f'  magnitude-matching borrowed across deciles for: {borrowed}', flush=True)
print(f'control sets built: {len(controls)} pools x {L.N_CONTROLS} draws '
      f'({time.time()-t0:.0f}s)', flush=True)


def shift(sp, S):
    return SP[sp]['P'][:, S].sum(1)          # z_edit - z_clean = -shift


def point(sp, mode, S):
    s = SP[sp]
    z = s['z_clean'][mode] - shift(sp, S)
    c = L.concord(z, s['I'], s['J'])
    return dict(auroc=float(roc_auc_score(s['y'], z)),
                within=float(c.mean()) if len(s['I']) else float('nan'), z=z)


# ---- point estimates for every arm ----------------------------------------------------
res, boot_cache = {}, {}
for sp in SPLITS:
    s = SP[sp]
    for mode in MODES:
        zc = s['z_clean'][mode]
        cc = L.concord(zc, s['I'], s['J'])
        res[(sp, mode, 'clean', None, None)] = dict(
            auroc=float(roc_auc_score(s['y'], zc)),
            within=float(cc.mean()), med_shift_ex=0.0, med_shift_cy=0.0)

for sp in SPLITS:
    s = SP[sp]
    ex, cy = s['y'] == 1, s['y'] == 0
    for n in L.TOP_NS:
        for k in CRITERIA:
            S = np.array(SEL['criteria'][k]['top'][str(n)])
            d = -shift(sp, S)
            for mode in MODES:
                p = point(sp, mode, S)
                res[(sp, mode, 'target', k, n)] = dict(
                    auroc=p['auroc'], within=p['within'],
                    med_shift_ex=float(np.median(d[ex])),
                    med_shift_cy=float(np.median(d[cy])))
            for scheme in ('matched', 'unstratified'):
                key = (scheme, k if scheme == 'matched' else None, n)
                sets = controls[key]
                for mode in MODES:
                    A = np.empty(len(sets)); Wn = np.empty(len(sets))
                    MEx = np.empty(len(sets)); MCy = np.empty(len(sets))
                    for q, Sc in enumerate(sets):
                        pc = point(sp, mode, Sc)
                        A[q], Wn[q] = pc['auroc'], pc['within']
                        dd = -shift(sp, Sc)
                        MEx[q], MCy[q] = np.median(dd[ex]), np.median(dd[cy])
                    res[(sp, mode, scheme, k, n)] = dict(
                        auroc=float(A.mean()), auroc_sd=float(A.std(ddof=1)),
                        within=float(np.nanmean(Wn)), within_sd=float(np.nanstd(Wn, ddof=1)),
                        med_shift_ex=float(MEx.mean()), med_shift_cy=float(MCy.mean()),
                        auroc_all=A, within_all=Wn)
        print(f'  {sp} N={n} point estimates done ({time.time()-t0:.0f}s)', flush=True)

# ---- bootstrap ---------------------------------------------------------------------------
def boot(sp, mode, S):
    s = SP[sp]
    z = s['z_clean'][mode] - shift(sp, S)
    return (L.wauc(z, s['y'], s['W']),
            L.pair_wauc(L.concord(z, s['I'], s['J']), s['I'], s['J'], s['W']))


BOOT = {}
for sp in BOOT_SPLITS:
    for mode in MODES:
        BOOT[(sp, mode, 'clean', None, None)] = boot(sp, mode, np.array([], dtype=int))
    print(f'  {sp} clean bootstrap done ({time.time()-t0:.0f}s)', flush=True)
for sp in BOOT_SPLITS:
    for mode in MODES:
        for n in L.TOP_NS:
            for k in CRITERIA:
                BOOT[(sp, mode, 'target', k, n)] = boot(
                    sp, mode, np.array(SEL['criteria'][k]['top'][str(n)]))
        print(f'  {sp}/{mode} target bootstrap done ({time.time()-t0:.0f}s)', flush=True)

# per-draw control means: primary N, raw mode, P4 only
CBOOT = {}
for sp in CONTROL_BOOT:
    for scheme in ('matched', 'unstratified'):
        keys = ([(scheme, k, L.PRIMARY_N) for k in CRITERIA] if scheme == 'matched'
                else [(scheme, None, L.PRIMARY_N)])
        for key in keys:
            acc_a = np.zeros(L.B); acc_w = np.zeros(L.B)
            cnt_a = np.zeros(L.B); cnt_w = np.zeros(L.B)
            for Sc in controls[key]:
                a, w = boot(sp, 'raw', Sc)
                oa, ow = ~np.isnan(a), ~np.isnan(w)
                acc_a[oa] += a[oa]; cnt_a += oa
                acc_w[ow] += w[ow]; cnt_w += ow
            with np.errstate(invalid='ignore', divide='ignore'):
                CBOOT[(sp, 'raw') + key] = (np.where(cnt_a > 0, acc_a / cnt_a, np.nan),
                                            np.where(cnt_w > 0, acc_w / cnt_w, np.nan))
            print(f'  {sp} control bootstrap {key} done ({time.time()-t0:.0f}s)', flush=True)

# ---- assemble ------------------------------------------------------------------------------
rows = []
for sp in SPLITS:
    for mode in MODES:
        cl = res[(sp, mode, 'clean', None, None)]
        for n in L.TOP_NS:
            for k in CRITERIA:
                t = res[(sp, mode, 'target', k, n)]
                r = dict(split=sp, mode=mode, criterion=k, N=n,
                         clean_auroc=cl['auroc'], target_auroc=t['auroc'],
                         d_auroc_vs_clean=t['auroc'] - cl['auroc'],
                         clean_within=cl['within'], target_within=t['within'],
                         d_within_vs_clean=t['within'] - cl['within'],
                         med_log_odds_shift_EX=t['med_shift_ex'],
                         med_log_odds_shift_CY=t['med_shift_cy'])
                for scheme, tag in (('matched', 'mctl'), ('unstratified', 'uctl')):
                    c = res[(sp, mode, scheme, k, n)]
                    sd = c['auroc_sd']
                    r[f'{tag}_auroc_mean'] = c['auroc']
                    r[f'{tag}_auroc_sd'] = sd
                    r[f'd_auroc_vs_{tag}'] = t['auroc'] - c['auroc']
                    r[f'z_vs_{tag}'] = (t['auroc'] - c['auroc']) / sd if sd > 0 else float('nan')
                    r[f'{tag}_within_mean'] = c['within']
                    r[f'd_within_vs_{tag}'] = t['within'] - c['within']
                    r[f'{tag}_med_shift_EX'] = c['med_shift_ex']
                    r[f'{tag}_med_shift_CY'] = c['med_shift_cy']
                if (sp, mode, 'target', k, n) in BOOT:
                    ta, tw = BOOT[(sp, mode, 'target', k, n)]
                    ca, cw = BOOT[(sp, mode, 'clean', None, None)]
                    r['ci_d_auroc_vs_clean'] = L.ci95(ta - ca)
                    r['ci_d_within_vs_clean'] = L.ci95(tw - cw)
                for scheme, tag in (('matched', 'mctl'), ('unstratified', 'uctl')):
                    ck = (sp, mode, scheme, k if scheme == 'matched' else None, n)
                    if ck in CBOOT and (sp, mode, 'target', k, n) in BOOT:
                        ta, tw = BOOT[(sp, mode, 'target', k, n)]
                        ca, cw = CBOOT[ck]
                        r[f'ci_d_auroc_vs_{tag}'] = L.ci95(ta - ca)
                        r[f'ci_d_within_vs_{tag}'] = L.ci95(tw - cw)
                rows.append(r)

cols = list(rows[0])
for r in rows:
    for c in cols:
        r.setdefault(c, None)
with open(os.path.join(L.OUT, 'rq4_l32_table.tsv'), 'w') as f:
    f.write('\t'.join(cols) + '\n')
    for r in rows:
        f.write('\t'.join('' if r[c] is None else
                          (json.dumps(r[c]) if isinstance(r[c], list) else
                           (f'{r[c]:.6f}' if isinstance(r[c], float) else str(r[c])))
                          for c in cols) + '\n')

summary = {
    'label': 'RQ4 Stage 1: Layer-32 SAE pooled set ablations. Development evaluation on P3/P4; '
             'P4 is not a fresh test set. P0 never read; SignalP 6.0 never loaded.',
    'written_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'probe': {'layer': L.LAYER, 'C': L.PROBE_C,
              'P4_auroc_clean_raw': res[('P4', 'raw', 'clean', None, None)]['auroc'],
              'P4_auroc_reference': L.P4_AUROC_REFERENCE},
    'linearity_gate_max_abs_log_odds_error': GATE,
    'splits': {sp: {'n': int(len(SP[sp]['rows'])), 'n_ex': int(SP[sp]['y'].sum()),
                    'clusters_id30': SP[sp]['ncl'], 'mixed_families': SP[sp]['n_mixed'],
                    'within_family_pairs': int(len(SP[sp]['I']))} for sp in SPLITS},
    'within_family_scheme': 'pfam_any from rq3_family_parity (share >= 1 Pfam ID; unique EX-CY '
                            'pairs, pair-weighted AUROC, ties 1/2)',
    'controls': {
        'n_per_pool': L.N_CONTROLS, 'seed': L.CONTROL_SEED,
        'matched': 'same per-decile counts as the target set over deciles of the P1+P2 mean '
                   '|s_mean|; drawn from live features excluding the target set',
        'unstratified': 'uniform over all live features (direct NESG parity); shared across '
                        'criteria, not disjoint from the target',
    },
    'bootstrap': {'type': 'paired whole-cluster, 30% identity', 'B': L.B, 'seed': L.BOOT_SEED,
                  'draws': 'identical to rq1_mean_pool / rq1_mean_pool_cv / rq3_family_parity',
                  'target_vs_clean': 'all criteria, N, modes and splits',
                  'target_vs_control_mean': f'N={L.PRIMARY_N}, raw mode, P4 only '
                                            '(per-draw mean over the 200 control sets)'},
    'notes': {
        'identical_shift': 'raw and recon subtract the same pooled decoder term, so the '
                           'per-protein log-odds shift is identical; only the baseline differs',
        'jaccard_top200': SEL['jaccard_top200'],
        'live_features': SEL['live_filter']['n_live'],
    },
    'rows': [{k: v for k, v in r.items()} for r in rows],
}
L.write_json(summary, os.path.join(L.OUT, 'rq4_l32_summary.json'))

# ---- markdown ------------------------------------------------------------------------------
CR = {c: c for c in CRITERIA}
print('\n\n# RQ4 Stage 1 — Layer-32 SAE pooled set ablations\n')
print(f"Probe: layer 32 mean pool, C=1e-4, refit on P1+P2; clean P4 AUROC "
      f"{res[('P4','raw','clean',None,None)]['auroc']:.6f} "
      f"(saved reference {L.P4_AUROC_REFERENCE}).  "
      f"Live features: {SEL['live_filter']['n_live']} / {L.NF}.  "
      f"Linearity gate: {GATE:.1e} log-odds.\n")

print('## Top-200 selection overlap (Jaccard)\n')
J = SEL['jaccard_top200']
print('| |' + '|'.join(CRITERIA) + '|')
print('|---|' + '---|' * len(CRITERIA))
for a in CRITERIA:
    print(f'|**{a}**|' + '|'.join(f'{J[a][b]:.3f}' for b in CRITERIA) + '|')

print(f'\n## Headline: N=200, raw (error-preserving), P4  '
      f"(clean AUROC {res[('P4','raw','clean',None,None)]['auroc']:.6f}, "
      f"clean within-family {res[('P4','raw','clean',None,None)]['within']:.6f})\n")
print('|criterion|AUROC|ΔAUROC vs clean [95% CI]|ΔAUROC vs matched ctl|z|ΔAUROC vs unstrat ctl|z|'
      'within-fam|Δwithin vs clean|med Δlog-odds EX|med Δlog-odds CY|')
print('|---|' + '---|' * 10)
for k in CRITERIA:
    r = next(r for r in rows if r['split'] == 'P4' and r['mode'] == 'raw'
             and r['criterion'] == k and r['N'] == L.PRIMARY_N)
    ci = r.get('ci_d_auroc_vs_clean')
    print(f"|{k}|{r['target_auroc']:.6f}|{r['d_auroc_vs_clean']:+.6f} "
          f"[{ci[0]:+.4f}, {ci[1]:+.4f}]|{r['d_auroc_vs_mctl']:+.6f}|{r['z_vs_mctl']:+.2f}|"
          f"{r['d_auroc_vs_uctl']:+.6f}|{r['z_vs_uctl']:+.2f}|{r['target_within']:.6f}|"
          f"{r['d_within_vs_clean']:+.6f}|{r['med_log_odds_shift_EX']:+.4f}|"
          f"{r['med_log_odds_shift_CY']:+.4f}|")

print('\n### Control neutrality check (N=200, raw, P4) — controls should sit near zero\n')
print('|criterion|matched ctl ΔAUROC|matched ctl med Δz EX|matched ctl med Δz CY|'
      'unstrat ctl ΔAUROC|unstrat ctl med Δz EX|unstrat ctl med Δz CY|')
print('|---|' + '---|' * 6)
for k in CRITERIA:
    r = next(r for r in rows if r['split'] == 'P4' and r['mode'] == 'raw'
             and r['criterion'] == k and r['N'] == L.PRIMARY_N)
    cl = res[('P4', 'raw', 'clean', None, None)]['auroc']
    print(f"|{k}|{r['mctl_auroc_mean']-cl:+.6f}|{r['mctl_med_shift_EX']:+.4f}|"
          f"{r['mctl_med_shift_CY']:+.4f}|{r['uctl_auroc_mean']-cl:+.6f}|"
          f"{r['uctl_med_shift_EX']:+.4f}|{r['uctl_med_shift_CY']:+.4f}|")

for sp in SPLITS:
    for mode in MODES:
        cl = res[(sp, mode, 'clean', None, None)]
        print(f'\n## {sp} / {mode} (clean AUROC {cl["auroc"]:.6f})\n')
        print('|N|' + '|'.join(CRITERIA) + '| (ΔAUROC vs clean)')
        print('|---|' + '---|' * len(CRITERIA))
        for n in L.TOP_NS:
            cells = []
            for k in CRITERIA:
                r = next(r for r in rows if r['split'] == sp and r['mode'] == mode
                         and r['criterion'] == k and r['N'] == n)
                cells.append(f"{r['d_auroc_vs_clean']:+.5f}")
            print(f'|{n}|' + '|'.join(cells) + '|')

print(f'\nwrote rq4_l32_summary.json and rq4_l32_table.tsv ({time.time()-t0:.0f}s)')
