#!/usr/bin/env python3 -B
"""Step 4: follow-up diagnostics on the Stage 1 Layer-32 SAE set ablations.

Inputs (read-only): rq4_sae_layer32/cache (s_mean_std, scalars), selected_features.json,
probe_L32.npz, layer_sweep/v1/emb_store/layer_32.float16 (stored x_raw), the Layer-32 SAE
decoder weights. No ESM-2 forward pass, no probe refit, no P0, no SignalP. Stage 1 result
files are not modified; outputs go to rq4_l32_followup.{json,tsv} only.

Check 1  joint ablation of body_ex_cy U nterm_ex_cy (top-200 each) vs the individual sets,
         vs 200 magnitude-matched random live-feature sets of size K, plus an additivity test.
Check 2  edit L2 norm and probe alignment of each top-200 set and the union on P4, against the
         same sets' magnitude-matched controls (Stage 1 controls replayed exactly).

Usage: python3 -B rq4_sae_layer32/step4_followup.py
"""
import datetime
import json
import os
import sys
import time
import warnings

import numpy as np
from sklearn.metrics import roc_auc_score

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq4_lib as L

# spurious macOS Accelerate matmul warnings (filtered identically in cv_lib); every derived
# array is asserted finite below, so a genuine overflow cannot pass silently
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*encountered in matmul')

CRITERIA = ('nterm_ex_cy', 'body_ex_cy', 'within_family', 'family_auroc')
MODES = ('raw', 'recon')
SPLITS = ('P4', 'P3')
N = L.PRIMARY_N
OUT_JSON = os.path.join(L.OUT, 'rq4_l32_followup.json')
OUT_TSV = os.path.join(L.OUT, 'rq4_l32_followup.tsv')
t0 = time.time()


def finite(a, what):
    assert np.all(np.isfinite(a)), f'non-finite values in {what}'
    return a


SEL = json.load(open(os.path.join(L.OUT, 'selected_features.json')))
assert SEL['frozen_before_any_P3_or_P4_score']
STAGE1 = json.load(open(os.path.join(L.OUT, 'rq4_l32_summary.json')))
live = np.array(SEL['live_filter']['live_features'])
mean_mag = np.array([SEL['control_mean_magnitude'][str(int(f))] for f in live])
pos = {int(f): i for i, f in enumerate(live)}

C = L.cohort()
probe = L.load_probe()
sae = L.load_sae('cpu')
w_dec = finite(sae.w_dec.detach().numpy().astype(np.float64), 'w_dec')   # (4096, 1280)
b_pre = sae.b_pre.detach().numpy().astype(np.float64)
coef, scale = probe['coef'], probe['scale']
u = finite(w_dec @ (coef / scale), 'u')                                   # log-odds per unit s_mean_std
coef_norm = float(np.linalg.norm(coef))

TOP = {k: np.array(SEL['criteria'][k]['top'][str(N)]) for k in CRITERIA}
UNION = np.union1d(TOP['body_ex_cy'], TOP['nterm_ex_cy'])
INTER = np.intersect1d(TOP['body_ex_cy'], TOP['nterm_ex_cy'])
K = len(UNION)
assert K == 2 * N - len(INTER)
SETS = dict(TOP, union=UNION, intersection=INTER)
print(f'union K = {K}  (|body| = |nterm| = {N}, intersection = {len(INTER)})', flush=True)

# ---- control sets: replay Stage 1's RNG stream exactly, then draw the union's ------------
deciles = np.quantile(mean_mag, np.linspace(0, 1, 11))
deciles[0], deciles[-1] = -np.inf, np.inf
strata = np.clip(np.digitize(mean_mag, deciles[1:-1]), 0, 9)


def matched_sets(tgt, rng):
    """Verbatim step3_ablate.py matched-control construction, generalised to |tgt| = n."""
    n = len(tgt)
    want = np.bincount(strata[[pos[int(f)] for f in tgt]], minlength=10).astype(int)
    pool = [live[(strata == d) & ~np.isin(live, tgt)] for d in range(10)]
    short_by_d = {}
    for d in range(10):
        if want[d] > len(pool[d]):
            short_by_d[d] = int(want[d] - len(pool[d]))
            want[d] = len(pool[d])
    for d, s in sorted(short_by_d.items()):
        while s > 0:
            spare = [(abs(q - d), q) for q in range(10) if len(pool[q]) - want[q] > 0]
            assert spare, 'live pool cannot supply a disjoint matched control'
            q = min(spare)[1]
            take = min(len(pool[q]) - want[q], s)
            want[q] += take
            s -= take
    assert want.sum() == n
    sets = [np.concatenate([rng.choice(pool[d], size=want[d], replace=False)
                            for d in range(10) if want[d]]) for _ in range(L.N_CONTROLS)]
    return sets, short_by_d


rng = np.random.default_rng(L.CONTROL_SEED)
for n in L.TOP_NS:                                   # Stage 1 drew unstratified pools first
    for _ in range(L.N_CONTROLS):
        rng.choice(live, size=n, replace=False)
CTL, BORROW = {}, {}
for k in CRITERIA:
    for n in L.TOP_NS:
        sets, sb = matched_sets(np.array(SEL['criteria'][k]['top'][str(n)]), rng)
        if n == N:
            CTL[k] = sets
            BORROW[k] = sb
CTL['union'], BORROW['union'] = matched_sets(UNION, np.random.default_rng(L.CONTROL_SEED))
print(f'controls: Stage 1 pools replayed; union pool drawn (borrowing: '
      f'{ {k: v for k, v in BORROW.items() if v} or "none"})', flush=True)

# ---- per-split state ---------------------------------------------------------------------
store = L.store_l32()
sms_all, scal_all = L.open_cache('s_mean_std'), L.open_cache('scalars')
SP = {}
for sp in SPLITS:
    rows = np.flatnonzero(C['p4'] if sp == 'P4' else C['p3'])
    sms = finite(np.asarray(sms_all[rows], dtype=np.float64), 's_mean_std')
    sc = np.asarray(scal_all[rows], dtype=np.float64)
    x_raw = store[rows]
    recon_full = finite(sms @ w_dec + np.outer(sc[:, 1], b_pre) + sc[:, 0][:, None], 'recon_full')
    y = C['y'][rows]
    I, J, _ = L.build_pairs(y, [C['pfam'][i] for i in rows])
    W, ncl = L.cluster_weights(C['clu'][rows])
    SP[sp] = dict(y=y, sms=sms, x_raw=x_raw, P=finite(sms * u[None, :], 'P'), I=I, J=J, W=W,
                  ncl=ncl, zc=dict(raw=L.log_odds(x_raw, probe), recon=L.log_odds(recon_full, probe)))
del store


def dz(sp, S):
    return -SP[sp]['P'][:, S].sum(1)                  # log-odds change from ablating S


def point(sp, mode, S):
    s = SP[sp]
    d = dz(sp, S)
    z = s['zc'][mode] + d
    ex = s['y'] == 1
    return dict(auroc=float(roc_auc_score(s['y'], z)),
                within=float(L.concord(z, s['I'], s['J']).mean()),
                med_dz_EX=float(np.median(d[ex])), med_dz_CY=float(np.median(d[~ex])))


def boot(sp, mode, S):
    s = SP[sp]
    z = s['zc'][mode] + dz(sp, S)
    return L.wauc(z, s['y'], s['W']), L.pair_wauc(L.concord(z, s['I'], s['J']), s['I'], s['J'], s['W'])


# ---- reproduction gate against Stage 1 ---------------------------------------------------
gate = {}
for k in CRITERIA:
    r1 = next(r for r in STAGE1['rows'] if r['split'] == 'P4' and r['mode'] == 'raw'
              and r['criterion'] == k and r['N'] == N)
    gate[f'{k}_target_auroc_abs_diff'] = abs(point('P4', 'raw', TOP[k])['auroc'] - r1['target_auroc'])
    gate[f'{k}_matched_ctl_mean_auroc_abs_diff'] = abs(
        np.mean([point('P4', 'raw', S)['auroc'] for S in CTL[k]]) - r1['mctl_auroc_mean'])
gate['max_abs_diff'] = max(gate.values())
print(f"reproduction gate vs Stage 1 (targets + replayed matched controls): "
      f"max |diff| = {gate['max_abs_diff']:.2e}", flush=True)
assert gate['max_abs_diff'] < 1e-12, gate

# log-odds additivity is exact for a linear probe (inclusion-exclusion over the overlap)
ident = max(float(np.abs(dz(sp, UNION) - (dz(sp, TOP['body_ex_cy']) + dz(sp, TOP['nterm_ex_cy'])
                                         - dz(sp, INTER))).max()) for sp in SPLITS)
print(f'log-odds identity dz(union) = dz(body) + dz(nterm) - dz(inter): max err {ident:.2e}', flush=True)
assert ident < 1e-9

# ---- Check 1: joint ablation -------------------------------------------------------------
TSV, C1 = [], {}
for sp in SPLITS:
    for mode in MODES:
        clean = point(sp, mode, np.array([], dtype=int))
        bc = boot(sp, mode, np.array([], dtype=int))
        pts = {nm: point(sp, mode, SETS[nm]) for nm in ('body_ex_cy', 'nterm_ex_cy', 'intersection', 'union')}
        bs = {nm: boot(sp, mode, SETS[nm]) for nm in pts}
        d = {nm: pts[nm]['auroc'] - clean['auroc'] for nm in pts}
        db = {nm: bs[nm][0] - bc[0] for nm in pts}
        dw = {nm: bs[nm][1] - bc[1] for nm in pts}

        ca = [point(sp, mode, S) for S in CTL['union']]
        ctl_auroc = np.array([c['auroc'] for c in ca])
        rec = dict(
            check='joint_ablation', split=sp, mode=mode, K=K, n_intersection=len(INTER),
            clean_auroc=clean['auroc'], clean_within=clean['within'],
            union_auroc=pts['union']['auroc'],
            d_auroc_union=d['union'], ci_d_auroc_union=L.ci95(db['union']),
            union_within=pts['union']['within'],
            d_within_union=pts['union']['within'] - clean['within'],
            ci_d_within_union=L.ci95(dw['union']),
            union_med_dz_EX=pts['union']['med_dz_EX'], union_med_dz_CY=pts['union']['med_dz_CY'],
            d_auroc_body=d['body_ex_cy'], d_auroc_nterm=d['nterm_ex_cy'],
            d_auroc_intersection=d['intersection'],
            sum_individual=d['body_ex_cy'] + d['nterm_ex_cy'],
            interaction=d['union'] - (d['body_ex_cy'] + d['nterm_ex_cy']),
            ci_interaction=L.ci95(db['union'] - (db['body_ex_cy'] + db['nterm_ex_cy'])),
            ratio_joint_to_sum=d['union'] / (d['body_ex_cy'] + d['nterm_ex_cy']),
            incl_excl_sum=d['body_ex_cy'] + d['nterm_ex_cy'] - d['intersection'],
            interaction_incl_excl=d['union'] - (d['body_ex_cy'] + d['nterm_ex_cy'] - d['intersection']),
            ci_interaction_incl_excl=L.ci95(db['union'] - (db['body_ex_cy'] + db['nterm_ex_cy']
                                                         - db['intersection'])),
            d_auroc_union_minus_body=d['union'] - d['body_ex_cy'],
            ci_d_auroc_union_minus_body=L.ci95(db['union'] - db['body_ex_cy']),
            mctl_auroc_mean=float(ctl_auroc.mean()), mctl_auroc_sd=float(ctl_auroc.std(ddof=1)),
            mctl_within_mean=float(np.mean([c['within'] for c in ca])),
            mctl_med_dz_EX=float(np.mean([c['med_dz_EX'] for c in ca])),
            mctl_med_dz_CY=float(np.mean([c['med_dz_CY'] for c in ca])),
            d_auroc_vs_mctl=pts['union']['auroc'] - float(ctl_auroc.mean()),
            z_vs_mctl=(pts['union']['auroc'] - float(ctl_auroc.mean())) / float(ctl_auroc.std(ddof=1)),
        )
        if mode == 'raw':          # per-draw control mean -> CI of target - control (both splits)
            acc_a, acc_w = np.zeros(L.B), np.zeros(L.B)
            cnt_a, cnt_w = np.zeros(L.B), np.zeros(L.B)
            for S in CTL['union']:
                a, w = boot(sp, 'raw', S)
                oa, ow = ~np.isnan(a), ~np.isnan(w)
                acc_a[oa] += a[oa]; cnt_a += oa
                acc_w[ow] += w[ow]; cnt_w += ow
            rec['ci_d_auroc_vs_mctl'] = L.ci95(bs['union'][0] - acc_a / cnt_a)
            rec['ci_d_within_vs_mctl'] = L.ci95(bs['union'][1] - acc_w / cnt_w)
        C1[(sp, mode)] = rec
        TSV.append(rec)
        print(f'  check 1 {sp}/{mode} done ({time.time()-t0:.0f}s)', flush=True)

# ---- Check 2: edit norm and probe alignment on P4 ------------------------------------------
s4 = SP['P4']
ex4 = s4['y'] == 1
xnorm = np.linalg.norm(s4['x_raw'], axis=1)


def edit_stats(S):
    E = s4['sms'][:, S] @ w_dec[S]                     # subtracted pooled edit, raw space
    Es = E / scale                                     # same edit in the probe's standardized space
    nr, ns = np.linalg.norm(E, axis=1), np.linalg.norm(Es, axis=1)
    toward_ex = -(Es @ coef) / (ns * coef_norm)        # cosine of the APPLIED edit (-Es) with w
    assert np.allclose(-(Es @ coef), dz('P4', S), atol=1e-8)
    return dict(norm=nr, ratio=nr / xnorm, norm_std=ns, cos=toward_ex)


C2 = {}
for nm in CRITERIA + ('union',):
    S = SETS[nm]
    st = edit_stats(S)
    cs = [edit_stats(Sc) for Sc in CTL[nm]]
    ctl = {m: float(np.mean([np.median(c[m]) for c in cs])) for m in ('norm', 'ratio', 'norm_std')}
    ctl['abs_cos'] = float(np.mean([np.median(np.abs(c['cos'])) for c in cs]))
    ctl['cos_EX'] = float(np.mean([np.median(c['cos'][ex4]) for c in cs]))
    ctl['cos_CY'] = float(np.mean([np.median(c['cos'][~ex4]) for c in cs]))
    dr = point('P4', 'raw', S)['auroc'] - point('P4', 'raw', np.array([], dtype=int))['auroc']
    dc = point('P4', 'recon', S)['auroc'] - point('P4', 'recon', np.array([], dtype=int))['auroc']
    dctl = float(np.mean([point('P4', 'raw', Sc)['auroc'] for Sc in CTL[nm]])) \
        - point('P4', 'raw', np.array([], dtype=int))['auroc']
    med_norm = float(np.median(st['norm']))
    rec = dict(
        check='edit_norm_alignment', split='P4', set=nm, set_size=int(len(S)),
        mean_edit_L2=float(st['norm'].mean()), median_edit_L2=med_norm,
        mean_ratio_to_x_raw=float(st['ratio'].mean()), median_ratio_to_x_raw=float(np.median(st['ratio'])),
        median_edit_L2_std_space=float(np.median(st['norm_std'])),
        median_abs_cos_probe=float(np.median(np.abs(st['cos']))),
        mean_abs_cos_probe=float(np.mean(np.abs(st['cos']))),
        median_cos_toward_EX_on_EX=float(np.median(st['cos'][ex4])),
        median_cos_toward_EX_on_CY=float(np.median(st['cos'][~ex4])),
        d_auroc_raw=dr, d_auroc_recon=dc,
        d_auroc_raw_per_unit_median_L2=dr / med_norm,
        d_auroc_recon_per_unit_median_L2=dc / med_norm,
        mctl_median_edit_L2=ctl['norm'], mctl_median_ratio_to_x_raw=ctl['ratio'],
        mctl_median_edit_L2_std_space=ctl['norm_std'],
        mctl_median_abs_cos_probe=ctl['abs_cos'],
        mctl_median_cos_toward_EX_on_EX=ctl['cos_EX'], mctl_median_cos_toward_EX_on_CY=ctl['cos_CY'],
        mctl_d_auroc_raw=dctl,
        mctl_d_auroc_raw_per_unit_median_L2=dctl / ctl['norm'],
        norm_ratio_target_over_ctl=float(np.median(st['norm_std'])) / ctl['norm_std'],
        alignment_ratio_target_over_ctl=float(np.median(np.abs(st['cos']))) / ctl['abs_cos'],
    )
    C2[nm] = rec
    TSV.append(rec)
print(f'  check 2 done ({time.time()-t0:.0f}s)', flush=True)

# ---- write -------------------------------------------------------------------------------
cols = []
for r in TSV:
    for c in r:
        if c not in cols:
            cols.append(c)
with open(OUT_TSV, 'w') as f:
    f.write('\t'.join(cols) + '\n')
    for r in TSV:
        f.write('\t'.join('' if r.get(c) is None else
                          (json.dumps(r[c]) if isinstance(r[c], list) else
                           (f'{r[c]:.8g}' if isinstance(r[c], float) else str(r[c]))) for c in cols) + '\n')

L.write_json({
    'label': 'RQ4 Stage 1 follow-up diagnostics (Layer-32 SAE, pooled set ablations). Cached SAE '
             'summaries + stored embeddings only: no ESM-2 pass, no probe refit, P0 never read, '
             'SignalP never loaded. P4 is a development split, not a fresh test set.',
    'written_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'union': {'K': K, 'n_intersection': len(INTER), 'intersection_features': INTER.tolist(),
              'union_features': UNION.tolist()},
    'controls': {'criteria': 'Stage 1 magnitude-matched N=200 pools, replayed bit-for-bit from the '
                             'seed-1031 stream of step3_ablate.py (verified by the reproduction gate)',
                 'union': f'200 magnitude-matched live-feature sets of size K={K}, disjoint from the '
                          'union, fresh default_rng(1031), same decile matching as Stage 1',
                 'borrowing': {k: v for k, v in BORROW.items() if v}},
    'bootstrap': {'type': 'paired whole-cluster, 30% identity', 'B': L.B, 'seed': L.BOOT_SEED},
    'reproduction_gate': gate,
    'log_odds_identity_max_err': ident,
    'definitions': {
        'interaction': 'dAUROC(union) - (dAUROC(body) + dAUROC(nterm)); negative = more than '
                       'additive. Paired bootstrap CI.',
        'interaction_incl_excl': 'dAUROC(union) - (dAUROC(body) + dAUROC(nterm) - dAUROC(intersection)), '
                                 'which removes the double-counted shared features',
        'edit': 'E = s_mean_std[:, S] @ w_dec[S], the pooled vector subtracted from x_raw (raw space)',
        'std_space': 'E / scaler_scale, the edit as the probe sees it',
        'cos_toward_EX': 'cos(-E/scale, coef): alignment of the applied edit with the probe weight; '
                         '|cos| is the fraction of the standardized edit norm on the probe direction; '
                         'dlog-odds = |E/scale| * |coef| * cos',
        'ratios': 'norm_ratio = target / control median standardized edit norm (magnitude); '
                  'alignment_ratio = target / control median |cos| (specificity)',
    },
    'check1_joint_ablation': {f'{sp}/{mode}': r for (sp, mode), r in C1.items()},
    'check2_edit_norm_alignment_P4': C2,
}, OUT_JSON)

# ---- markdown ----------------------------------------------------------------------------
f4 = lambda v: f'{v:+.4f}'
ci = lambda c: f'[{c[0]:+.4f}, {c[1]:+.4f}]'
print(f'\n# RQ4 follow-up — Layer-32 SAE, cached summaries only\n')
print(f'Union K = {K} (top-200 body_ex_cy ∪ top-200 nterm_ex_cy; {len(INTER)} shared). '
      f'Reproduction gate vs Stage 1: {gate["max_abs_diff"]:.1e}. '
      f'Log-odds additivity identity: {ident:.1e}.\n')
print('## Check 1 — joint ablation\n')
print('|split/mode|clean AUROC|union AUROC|ΔAUROC [95% CI]|Δbody|Δnterm|Δbody+Δnterm|interaction [95% CI]|'
      'joint/sum|ΔAUROC vs matched ctl (z) [CI]|within-fam union (Δ [CI])|med Δz EX / CY|')
print('|---|' + '---|' * 11)
for (sp, mode), r in C1.items():
    cctl = f" {ci(r['ci_d_auroc_vs_mctl'])}" if 'ci_d_auroc_vs_mctl' in r else ''
    print(f"|{sp}/{mode}|{r['clean_auroc']:.4f}|{r['union_auroc']:.4f}|{f4(r['d_auroc_union'])} "
          f"{ci(r['ci_d_auroc_union'])}|{f4(r['d_auroc_body'])}|{f4(r['d_auroc_nterm'])}|"
          f"{f4(r['sum_individual'])}|{f4(r['interaction'])} {ci(r['ci_interaction'])}|"
          f"{r['ratio_joint_to_sum']:.2f}|{f4(r['d_auroc_vs_mctl'])} ({r['z_vs_mctl']:+.1f}){cctl}|"
          f"{r['union_within']:.4f} ({f4(r['d_within_union'])} {ci(r['ci_d_within_union'])})|"
          f"{r['union_med_dz_EX']:+.2f} / {r['union_med_dz_CY']:+.2f}|")
print('\nInclusion–exclusion view (shared features counted once):\n')
print('|split/mode|Δintersection|Δbody+Δnterm−Δinter|interaction (incl-excl) [95% CI]|Δunion−Δbody [95% CI]|'
      'matched ctl med Δz EX / CY|')
print('|---|---|---|---|---|---|')
for (sp, mode), r in C1.items():
    print(f"|{sp}/{mode}|{f4(r['d_auroc_intersection'])}|{f4(r['incl_excl_sum'])}|"
          f"{f4(r['interaction_incl_excl'])} {ci(r['ci_interaction_incl_excl'])}|"
          f"{f4(r['d_auroc_union_minus_body'])} {ci(r['ci_d_auroc_union_minus_body'])}|"
          f"{r['mctl_med_dz_EX']:+.3f} / {r['mctl_med_dz_CY']:+.3f}|")

print('\n## Check 2 — edit norm and probe alignment (P4, raw)\n')
print('|set|size|median ‖edit‖₂ (ctl)|mean ‖edit‖₂|median ‖edit‖/‖x_raw‖ (ctl)|median |cos| with probe (ctl)|'
      'median cos→EX on EX / CY|norm ratio|alignment ratio|ΔAUROC raw (ctl)|ΔAUROC per unit median L2 (ctl)|')
print('|---|' + '---|' * 10)
for nm, r in C2.items():
    print(f"|{nm}|{r['set_size']}|{r['median_edit_L2']:.2f} ({r['mctl_median_edit_L2']:.2f})|"
          f"{r['mean_edit_L2']:.2f}|{r['median_ratio_to_x_raw']:.4f} ({r['mctl_median_ratio_to_x_raw']:.4f})|"
          f"{r['median_abs_cos_probe']:.4f} ({r['mctl_median_abs_cos_probe']:.4f})|"
          f"{r['median_cos_toward_EX_on_EX']:+.4f} / {r['median_cos_toward_EX_on_CY']:+.4f}|"
          f"{r['norm_ratio_target_over_ctl']:.2f}|{r['alignment_ratio_target_over_ctl']:.2f}|"
          f"{r['d_auroc_raw']:+.5f} ({r['mctl_d_auroc_raw']:+.5f})|"
          f"{r['d_auroc_raw_per_unit_median_L2']:+.2e} ({r['mctl_d_auroc_raw_per_unit_median_L2']:+.2e})|")
print(f'\nwrote {OUT_JSON} and {OUT_TSV} ({time.time()-t0:.0f}s)')
