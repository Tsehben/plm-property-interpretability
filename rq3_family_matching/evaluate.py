#!/usr/bin/env python3 -B
"""Step 2: RQ3 family-first data-level evaluation on P4 only, using saved RQ1 scores and the
frozen config.json. No refits; P1+P2 enter only via the frozen family sets / family prior."""
import csv, json, os, sys, time
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq3_lib as R

t0 = time.time()
CFG = json.load(open(os.path.join(R.OUT, 'config.json')))
assert CFG['frozen_before_P4_scoring']
assert all(R.sha256(v) == CFG['input_sha256'][k] for k, v in R.INPUTS.items()), 'inputs changed since config'
core = R.load_core()
fit = core[core.split == 'P1+P2']

# ------------------------------------------------------------------ scores, aligned + checked
npz = np.load(R.P(R.INPUTS['rq1_log_odds']))
p4 = core[core.split == 'P4'].set_index('ACC').loc[npz['acc']].reset_index()
assert (p4.y.values == npz['y']).all() and (p4.cluster_id30.values == npz['cluster']).all()
pred = pd.read_csv(R.P(R.INPUTS['rq1_predictions']), sep='\t', dtype={'partition': str, 'protein_id': str})
pred4 = pred[pred.partition == '4'].set_index('protein_id').loc[npz['acc']]
assert np.abs(pred4.log_odds.values - npz['mean_L32']).max() < 1e-9
y = p4.y.values.astype(int); clu = p4.cluster_id30.values
Z = {'esm': npz['mean_L32'].astype(np.float64), 'comp': npz['comp'].astype(np.float64)}
PR = {k: expit(v) for k, v in Z.items()}
LL = {k: R.bce_logit(y, v) for k, v in Z.items()}

pi = CFG['strata']['d_family_prior']['global_prior_P1P2_EX_fraction']
prior = pd.read_csv(os.path.join(R.OUT, 'family_prior_p1p2.tsv'), sep='\t', keep_default_na=False)
SCH = {'uniprot_family': 'UniProt family (primary)', 'pfam_arch': 'Pfam architecture (sensitivity)'}
fam, seen = {}, {}
for s in SCH:
    fam[s] = p4[s].values
    fitset = set(fit[s].dropna())
    seen[s] = np.array([None if f is None or (isinstance(f, float) and np.isnan(f)) else (f in fitset) for f in fam[s]], dtype=object)
    tab = prior[prior.scheme == s].set_index('family')
    for kind in ('smoothed', 'unsmoothed'):
        r = tab[f'rate_{kind}']
        PR[f'prior_{kind}_{s}'] = np.array([r[f] if seen[s][i] else pi for i, f in enumerate(fam[s])], dtype=np.float64)
    LL[f'prior_smoothed_{s}'] = R.bce_prob(y, PR[f'prior_smoothed_{s}'])

W, ncl = R.cluster_weights(clu)
assert ncl == 1547 and ncl == CFG['bootstrap']['n_clusters']
ONE = np.ones((1, len(y)))
ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))

# reproduction gate against RQ1
rq1 = json.load(open(R.P(R.INPUTS['rq1_summary'])))
a_e, a_c = R.wauc(PR['esm'], y, ONE)[0], R.wauc(PR['comp'], y, ONE)[0]
assert abs(a_e - roc_auc_score(y, PR['esm'])) < 1e-12 and abs(a_c - roc_auc_score(y, PR['comp'])) < 1e-12
assert round(a_e, 6) == rq1['arms']['mean_L32']['auroc']['value'] and round(a_c, 6) == rq1['arms']['comp']['auroc']['value']
D_e, D_c = R.wauc(PR['esm'], y, W), R.wauc(PR['comp'], y, W)
for k in (0, 1, 9999):
    assert abs(D_e[k] - roc_auc_score(y, PR['esm'], sample_weight=W[k])) < 1e-12
rep = [round(x, 6) for x in ci(D_e - D_c)]
assert rep == next(c for c in rq1['comparisons'] if c['comparison'] == 'mean_L32_minus_comp')['auroc']['ci95'], rep
print(f'RQ1 reproduction OK: esm {a_e:.6f} comp {a_c:.6f} delta CI {rep}  ({time.time()-t0:.0f}s)', flush=True)

ROWS, CACHE = [], {}

def add(scheme, stratum, score, counts, auc_pt, auc_d, ll=None, note=''):
    lo, hi = ci(auc_d)
    r = dict(scheme=scheme, stratum=stratum, score=score, **counts,
             auroc=auc_pt, auroc_lo=lo, auroc_hi=hi,
             error_rate=(1 - auc_pt) if not score.startswith(('delta', 'contrast')) else -auc_pt,
             error_rate_lo=(1 - hi) if not score.startswith(('delta', 'contrast')) else -hi,
             error_rate_hi=(1 - lo) if not score.startswith(('delta', 'contrast')) else -lo,
             log_loss=np.nan, log_loss_lo=np.nan, log_loss_hi=np.nan,
             n_undefined_draws=int(np.isnan(auc_d).sum()), note=note)
    if ll is not None:
        r['log_loss'], (r['log_loss_lo'], r['log_loss_hi']) = ll[0], ci(ll[1])
    ROWS.append(r); return r

def set_counts(m, scheme):
    fams = {f for f in (fam[scheme][m] if scheme else []) if f is not None and not (isinstance(f, float) and np.isnan(f))}
    ne, nc = int(y[m].sum()), int((1 - y[m]).sum())
    return dict(n_ex=ne, n_cy=nc, ex_frac=ne / (ne + nc), n_pairs=ne * nc,
                n_families=len(fams) if scheme else np.nan, n_clusters=int(len(set(clu[m]))))

def set_stratum(scheme, stratum, m, scores=('esm', 'comp')):
    cnt = set_counts(m, scheme if scheme in SCH else None); Wm = W[:, m]; yy = y[m]; d = {}
    for s in scores:
        pt = R.wauc(PR[s][m], yy, ONE[:, m])[0]; dr = R.wauc(PR[s][m], yy, Wm)
        ll = None
        if s in LL:
            ll = (float(LL[s][m].mean()), (Wm @ LL[s][m]) / Wm.sum(1))
        add(scheme, stratum, s, cnt, pt, dr, ll); d[s] = (pt, dr)
    add(scheme, stratum, 'delta_esm_minus_comp', cnt, d['esm'][0] - d['comp'][0], d['esm'][1] - d['comp'][1])
    for s in scores[2:]:
        add(scheme, stratum, f'delta_esm_minus_{s}', cnt, d['esm'][0] - d[s][0], d['esm'][1] - d[s][1])
        add(scheme, stratum, f'delta_comp_minus_{s}', cnt, d['comp'][0] - d[s][0], d['comp'][1] - d[s][1])
    CACHE[(scheme, stratum)] = d
    return d

def pair_stratum(scheme, stratum, I, J, F, mode='pair'):
    fams = sorted(set(F)); fi = {f: k for k, f in enumerate(fams)}; Fi = np.array([fi[f] for f in F])
    M = np.zeros((len(I), len(fams))); M[np.arange(len(I)), Fi] = 1.0
    cnt = dict(n_ex=len(set(I)), n_cy=len(set(J)), ex_frac=len(set(I)) / (len(set(I)) + len(set(J))),
               n_pairs=len(I), n_families=len(fams), n_clusters=len(set(clu[I]) | set(clu[J])))
    d = {}
    for s in ('esm', 'comp'):
        c = (PR[s][I] > PR[s][J]) + 0.5 * (PR[s][I] == PR[s][J])
        def stat(Wp):
            if mode == 'pair':
                den = Wp.sum(1)
                with np.errstate(invalid='ignore', divide='ignore'): return np.where(den > 0, Wp @ c / den, np.nan)
            num, den = Wp @ (M * c[:, None]), Wp @ M
            with np.errstate(invalid='ignore', divide='ignore'):
                f = np.where(den > 0, num / den, np.nan)
            out = np.full(len(Wp), np.nan); ok = (~np.isnan(f)).any(1)
            out[ok] = np.nanmean(f[ok], axis=1); return out
        pt = stat(np.ones((1, len(I))))[0]; dr = stat(W[:, I] * W[:, J])
        add(scheme, stratum, s, cnt, pt, dr, note=f'{mode}-weighted within-family'); d[s] = (pt, dr)
    add(scheme, stratum, 'delta_esm_minus_comp', cnt, d['esm'][0] - d['comp'][0], d['esm'][1] - d['comp'][1])
    if mode == 'macro':
        den = (W[:, I] * W[:, J]) @ M
        for r in ROWS[-3:]:
            r['note'] = f'macro within-family; mean families defined per draw {np.mean((den > 0).sum(1)):.2f} of {len(fams)}'
    return d

for s, sname in SCH.items():
    # (a)
    set_stratum(s, 'a_all_P4', np.ones(len(y), bool), ('esm', 'comp', f'prior_smoothed_{s}', f'prior_unsmoothed_{s}'))
    # (b)
    lab = fam[s]; ok = np.array([f is not None and not (isinstance(f, float) and np.isnan(f)) for f in lab])
    ex_i, cy_i = np.flatnonzero(ok & (y == 1)), np.flatnonzero(ok & (y == 0))
    by = {}
    for i in cy_i: by.setdefault(lab[i], []).append(i)
    I, J = [], []
    for i in ex_i:
        for j in by.get(lab[i], []): I.append(i); J.append(j)
    I, J = np.array(I), np.array(J); F = lab[I]
    assert len(I) == sum(r[3] for r in CFG['label_derived_facts'][s]['P4_mixed_families'])
    largest = CFG['label_derived_facts'][s]['largest_mixed_family_P4']
    pair_stratum(s, 'b1_within_family_pair_weighted', I, J, F)
    pair_stratum(s, 'b2_within_family_macro', I, J, F, mode='macro')
    k = F != largest; pair_stratum(s, f'b3_leave_largest_out ({largest})', I[k], J[k], F[k])
    k = clu[I] != clu[J]; pair_stratum(s, 'b4_cross_cluster_only', I[k], J[k], F[k])
    if s == 'uniprot_family':
        for f in CFG['label_derived_facts'][s]['top5_mixed_families_P4']:
            k = F == f; pair_stratum(s, f'b5_family: {f}', I[k], J[k], F[k])
    # (c) + (d on seen)
    sv = seen[s]
    msee = np.array([v is True for v in sv]); muns = np.array([v is False for v in sv]); mnone = np.array([v is None for v in sv])
    assert (msee.sum(), muns.sum(), mnone.sum()) == tuple(CFG['label_derived_facts'][s][k] for k in ('P4_seen_n', 'P4_unseen_n', 'P4_no_id_n'))
    ds = set_stratum(s, 'c1_seen_family', msee, ('esm', 'comp', f'prior_smoothed_{s}', f'prior_unsmoothed_{s}'))
    du = set_stratum(s, 'c2_unseen_family', muns)
    set_stratum(s, 'c3_no_family_id', mnone)
    cs, cu = set_counts(msee, s), set_counts(muns, s)
    cnt = {k: f'{cs[k]} vs {cu[k]}' if not isinstance(cs[k], float) else np.nan for k in cs}
    for m in ('esm', 'comp'):
        add(s, 'c4_seen_minus_unseen', f'contrast_{m}', cnt, ds[m][0] - du[m][0], ds[m][1] - du[m][1])
    print(f'{sname} done ({time.time()-t0:.0f}s)', flush=True)

# ------------------------------------------------------------------ outputs
tab = pd.DataFrame(ROWS)
tab.to_csv(os.path.join(R.OUT, 'rq3_family_table.tsv'), sep='\t', index=False, float_format='%.6f')
pt = pd.DataFrame({'protein_id': p4.ACC, 'cluster_id': clu,
                   'uniprot_family': p4.uniprot_family.fillna(''),
                   'seen_uniprot': [('' if v is None else int(v)) for v in seen['uniprot_family']],
                   'pfam_arch': p4.pfam_arch.fillna(''),
                   'seen_pfam': [('' if v is None else int(v)) for v in seen['pfam_arch']],
                   'label': y, 'log_odds': Z['esm'], 'prob': PR['esm'],
                   'comp_log_odds': Z['comp'], 'comp_prob': PR['comp'],
                   'family_prior_uniprot_smoothed': PR['prior_smoothed_uniprot_family'],
                   'family_prior_pfam_smoothed': PR['prior_smoothed_pfam_arch']})
pt.to_csv(os.path.join(R.OUT, 'p4_family_table.tsv'), sep='\t', index=False, float_format='%.17g')

def rnd(v): return round(v, 6) if isinstance(v, float) and not np.isnan(v) else (None if isinstance(v, float) else v)
summary = {'label': 'RQ3 family-first data-level evaluation. P4 development evaluation only; P0 never read; '
                    'SignalP not used; scores are saved RQ1 mean-pool layer-32 (esm) and composition+length (comp).',
           'config': 'rq3_family_matching/config.json',
           'reproduction_check': {'esm_auroc': round(a_e, 6), 'comp_auroc': round(a_c, 6), 'delta_ci95': rep},
           'rows': [{k: rnd(v) if not isinstance(v, (np.integer,)) else int(v) for k, v in r.items()} for r in ROWS],
           'elapsed_s': round(time.time() - t0, 1)}
json.dump(summary, open(os.path.join(R.OUT, 'rq3_family_summary.json'), 'w'), indent=1)

# ------------------------------------------------------------------ stdout markdown
f3 = lambda r: f"{r['auroc']:.4f} [{r['auroc_lo']:.4f}, {r['auroc_hi']:.4f}]"
fd = lambda r: f"{r['auroc']:+.4f} [{r['auroc_lo']:+.4f}, {r['auroc_hi']:+.4f}]"
for s, sname in SCH.items():
    print(f'\n### {sname}\n')
    print('| Stratum | EX | CY | pairs | fams | clusters | ESM-2 L32 AUROC [CI] | 1−AUROC | Comp AUROC [CI] | ESM−Comp [CI] | ESM / Comp log-loss |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    T = tab[tab.scheme == s]
    for st in T.stratum.unique():
        if st.startswith('c4'): continue
        e = T[(T.stratum == st) & (T.score == 'esm')].iloc[0]; c = T[(T.stratum == st) & (T.score == 'comp')].iloc[0]
        d = T[(T.stratum == st) & (T.score == 'delta_esm_minus_comp')].iloc[0]
        ll = '—' if np.isnan(e.log_loss) else f'{e.log_loss:.3f} / {c.log_loss:.3f}'
        nf = '—' if pd.isna(e.n_families) else int(e.n_families)
        print(f"| {st} | {e.n_ex} | {e.n_cy} | {int(e.n_pairs):,} | {nf} | {e.n_clusters} | {f3(e)} | {e.error_rate:.4f} | {f3(c)} | {fd(d)} | {ll} |")
    print('\n| Contrast | AUROC difference [CI] |\n|---|---|')
    for _, r in T[T.stratum == 'c4_seen_minus_unseen'].iterrows(): print(f"| seen − unseen, {r.score.split('_')[1]} | {fd(r)} |")
    for st in ('a_all_P4', 'c1_seen_family'):
        for kind in ('smoothed', 'unsmoothed'):
            p_ = T[(T.stratum == st) & (T.score == f'prior_{kind}_{s}')].iloc[0]
            de = T[(T.stratum == st) & (T.score == f'delta_esm_minus_prior_{kind}_{s}')].iloc[0]
            dc = T[(T.stratum == st) & (T.score == f'delta_comp_minus_prior_{kind}_{s}')].iloc[0]
            ll = '' if np.isnan(p_.log_loss) else f', log-loss {p_.log_loss:.3f}'
            print(f"| family prior ({kind}) on {st}: AUROC {f3(p_)}{ll} | ESM − prior {fd(de)}; Comp − prior {fd(dc)} |")
print(f'\ndone {time.time()-t0:.0f}s')
