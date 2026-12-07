#!/usr/bin/env python3 -B
"""Step 2: parity-aligned RQ3 evaluation on P4 with the frozen config and saved rq1_mean_pool_cv
scores. Headline per scheme: All / Matched / Within / Matched - Within, for ESM-2 and baselines."""
import json, os, sys, time
import numpy as np, pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parity_lib as R

t0 = time.time()
CFG = json.load(open(os.path.join(R.OUT, 'config.json'))); assert CFG['frozen_before_P4_scoring']
assert all(R.sha256(v) == CFG['input_sha256'][k] for k, v in R.INPUTS.items()), 'inputs changed since config'
core = R.load_core()
npz = np.load(R.P(R.INPUTS['scores_npz']))
p4 = core[core.split == 'P4'].set_index('ACC').loc[npz['acc']].reset_index()
LOCK = pd.read_csv(os.path.join(R.OUT, '_locked_p4_labels_only.tsv'), sep='\t').set_index('ACC').loc[npz['acc']].reset_index()
y = p4.y.values.astype(int); clu = p4.cluster_id30.values
assert (y == npz['y']).all() and (clu == npz['cluster']).all()
pred = pd.read_csv(R.P(R.INPUTS['scores_tsv']), sep='\t', dtype={'partition': str})
assert np.abs(pred[pred.partition == '4'].set_index('protein_id').loc[npz['acc']].log_odds.values - npz['esm_cv']).max() < 1e-9

SC = ['esm', 'comp21', 'comp41', 'prior']
Z = {'esm': npz['esm_cv'].astype(float), 'comp21': npz['comp21'].astype(float), 'comp41': npz['comp41'].astype(float)}
SCH = {'pfam_any': ('pfam_set', 'Share-any Pfam ID (primary, parity)'), 'uniprot_family': ('uniprot_set', 'UniProt family (secondary)')}

W, ncl = R.cluster_weights(clu); assert ncl == 1547
ONE = np.ones((1, len(y)))
ci = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
# reproduction gate vs rq1_mean_pool_cv
rq = json.load(open(R.P(R.INPUTS['rq1cv_summary'])))
d = R.wauc(expit(Z['esm']), y, W) - R.wauc(expit(Z['comp21']), y, W)
assert [round(x, 6) for x in ci(d)] == next(c for c in rq['comparisons'] if c['comparison'] == 'esm_cv_minus_comp21')['auroc']['ci95']
print(f'rq1_mean_pool_cv reproduction OK ({time.time()-t0:.0f}s)', flush=True)

ROWS = []
def row(scheme, stratum, score, cnt, pt, dr, ll=None, note=''):
    lo, hi = ci(dr)
    r = dict(scheme=scheme, stratum=stratum, score=score, **cnt, value=pt, ci_lo=lo, ci_hi=hi,
             log_loss=np.nan, log_loss_lo=np.nan, log_loss_hi=np.nan, n_undefined_draws=int(np.isnan(dr).sum()), note=note)
    if ll is not None: r['log_loss'], (r['log_loss_lo'], r['log_loss_hi']) = ll[0], ci(ll[1])
    ROWS.append(r); return r

def counts(m, scheme_col=None, n_pairs=None, n_fam=None):
    ne, nc = int(y[m].sum()), int((1 - y[m]).sum())
    return dict(n_ex=ne, n_cy=nc, n_pairs=int(n_pairs if n_pairs is not None else ne * nc),
                n_families=(n_fam if n_fam is not None else (len(frozenset().union(*p4[scheme_col][m])) if scheme_col else np.nan)),
                n_clusters=int(len(set(clu[m]))))

def setmetrics(m):
    """AUROC (and log-loss where defined) point + draws for every score on protein set m."""
    out, Wm = {}, W[:, m]
    for s in SC:
        p = PR[s][m]; pt = float(R.wauc(p, y[m], ONE[:, m])[0]); dr = R.wauc(p, y[m], Wm)
        l = LL[s][m]; ll = (float(l.mean()), Wm @ l / Wm.sum(1))
        out[s] = (pt, dr, ll)
    return out

def emit_set(scheme, stratum, m, cnt, note=''):
    M = setmetrics(m)
    for s in SC: row(scheme, stratum, s, cnt, M[s][0], M[s][1], M[s][2], note)
    for b in ('comp21', 'comp41', 'prior'):
        row(scheme, stratum, f'delta_esm_minus_{b}', cnt, M['esm'][0] - M[b][0], M['esm'][1] - M[b][1],
            (M['esm'][2][0] - M[b][2][0], M['esm'][2][1] - M[b][2][1]), 'AUROC delta; log_loss columns = log-loss delta')
    return M

def headline(scheme, label, sets, popmask=None):
    """All / matched / within / matched - within for every score, plus ESM - baseline deltas."""
    I, J, fp = R.build_pairs(y, sets)
    if popmask is not None:
        k = popmask[I] & popmask[J]; I, J = I[k], J[k]
        keep = set(np.flatnonzero(k)); remap = {old: new for new, old in enumerate(np.flatnonzero(k))}
        fp = {f: np.array([remap[i] for i in ix if i in keep]) for f, ix in fp.items()}
        fp = {f: ix for f, ix in fp.items() if len(ix)}
    elig = np.zeros(len(y), bool); elig[np.unique(np.r_[I, J])] = True
    cnt = counts(elig, n_pairs=len(I), n_fam=len(fp))
    M = setmetrics(elig); res = {}
    for s in SC:
        c = R.concord(PR[s], I, J)
        wpt = float(c.mean()); wdr, _ = R.pair_draws(c, I, J, W)
        res[s] = dict(matched=(M[s][0], M[s][1]), within=(wpt, wdr), drop=(M[s][0] - wpt, M[s][1] - wdr))
        row(scheme, f'{label}:matched', s, cnt, M[s][0], M[s][1], M[s][2], 'eligible proteins, all EX-CY pairs')
        row(scheme, f'{label}:within', s, cnt, wpt, wdr, note='pair-weighted unique within-family pairs')
        row(scheme, f'{label}:matched_minus_within', s, cnt, M[s][0] - wpt, M[s][1] - wdr, note='headline family effect')
    for b in ('comp21', 'comp41', 'prior'):
        for part in ('matched', 'within', 'drop'):
            row(scheme, f'{label}:{ "matched_minus_within" if part == "drop" else part}', f'delta_esm_minus_{b}', cnt,
                res['esm'][part][0] - res[b][part][0], res['esm'][part][1] - res[b][part][1])
    return I, J, fp, cnt, res

for scheme, (col, title) in SCH.items():
    PR = {k: expit(v) for k, v in Z.items()}; PR['prior'] = LOCK[f'prior_{scheme}'].values.astype(float)
    LL = {k: R.bce_logit(y, v) for k, v in Z.items()}; LL['prior'] = R.bce_prob(y, PR['prior'])
    sets = list(p4[col])
    emit_set(scheme, 'a_all_P4', np.ones(len(y), bool), counts(np.ones(len(y), bool), col))
    I, J, fp, cnt, _ = headline(scheme, 'b1_headline', sets)
    # macro and leave-largest-out
    for s in ('esm', 'comp21', 'comp41'):
        c = R.concord(PR[s], I, J); per = [c[ix].mean() for ix in fp.values()]
        dr, ndef = R.pair_draws(c, I, J, W, fp)
        row(scheme, 'b2_macro_within', s, cnt, float(np.mean(per)), dr, note=f'mean families defined per draw {ndef.mean():.2f} of {len(fp)}')
        if s == 'esm': dE = dr; pE = float(np.mean(per))
        else: row(scheme, 'b2_macro_within', f'delta_esm_minus_{s}', cnt, pE - float(np.mean(per)), dE - dr)
    largest = CFG['label_derived_facts'][scheme]['largest_mixed_family']
    headline(scheme, f'b3_leave_largest_out({largest})', [fs - {largest} for fs in sets])
    # novelty
    for ref in ('P123', 'P12'):
        nov = LOCK[f'novelty_{scheme}_{ref}'].values
        Ms = {}
        for cat in ('seen_only', 'unseen_only', 'mixed', 'unannotated'):
            m = nov == cat
            if m.sum() == 0 or len(set(y[m])) < 2:
                ROWS.append(dict(scheme=scheme, stratum=f'c_{ref}:{cat}', score='esm', **counts(m, col) if m.sum() else dict(n_ex=0, n_cy=0, n_pairs=0, n_families=0, n_clusters=0),
                                 value=np.nan, note='empty or single-class category')); continue
            Ms[cat] = emit_set(scheme, f'c_{ref}:{cat}', m, counts(m, col))
        cs, cu = (nov == 'seen_only'), (nov == 'unseen_only')
        cnt2 = {k: f'{a} vs {b}' for k, a, b in zip(['n_ex', 'n_cy', 'n_pairs', 'n_families', 'n_clusters'],
                                                     counts(cs, col).values(), counts(cu, col).values())}
        for s in SC:
            row(scheme, f'c_{ref}:seen_only_minus_unseen_only', f'contrast_{s}', cnt2,
                Ms['seen_only'][s][0] - Ms['unseen_only'][s][0], Ms['seen_only'][s][1] - Ms['unseen_only'][s][1])
        if ref == 'P123':
            headline(scheme, 'b4_unseen_only_population_headline', sets, popmask=cu)
    print(f'{title} done ({time.time()-t0:.0f}s)', flush=True)

# ------------------------------------------------------------------ outputs
tab = pd.DataFrame(ROWS)
tab.to_csv(os.path.join(R.OUT, 'rq3_parity_table.tsv'), sep='\t', index=False, float_format='%.6f')
pp = pd.DataFrame({'protein_id': p4.ACC, 'cluster_id': clu, 'label': y,
                   'pfam_ids': p4.pfam_set.map(lambda s: ';'.join(sorted(s))), 'uniprot_family': p4.uniprot_family.fillna(''),
                   'novelty_pfam_P123': LOCK.novelty_pfam_any_P123, 'novelty_pfam_P12': LOCK.novelty_pfam_any_P12,
                   'novelty_uniprot_P123': LOCK.novelty_uniprot_family_P123, 'novelty_uniprot_P12': LOCK.novelty_uniprot_family_P12,
                   'log_odds': Z['esm'], 'prob': expit(Z['esm']), 'comp21_log_odds': Z['comp21'], 'comp41_log_odds': Z['comp41'],
                   'family_prior_pfam': LOCK.prior_pfam_any, 'family_prior_uniprot': LOCK.prior_uniprot_family})
for scheme, (col, _) in SCH.items():
    I, J, _ = R.build_pairs(y, list(p4[col])); e = np.zeros(len(y), int); e[np.unique(np.r_[I, J])] = 1
    pp[f'eligible_{scheme}'] = e
pp.to_csv(os.path.join(R.OUT, 'p4_parity_table.tsv'), sep='\t', index=False, float_format='%.17g')
def clean(v):
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (float, np.floating)): return None if np.isnan(v) else round(float(v), 6)
    return v
json.dump({'label': 'RQ3 parity-aligned family evaluation (P4 development evaluation; P0 never read; SignalP not used).',
           'config': 'rq3_family_parity/config.json', 'scores': CFG['scores'],
           'reproduction_check': 'rq1_mean_pool_cv esm_cv - comp21 AUROC interval reproduced exactly',
           'rows': [{k: clean(v) for k, v in r.items()} for r in ROWS], 'elapsed_s': round(time.time() - t0, 1)},
          open(os.path.join(R.OUT, 'rq3_parity_summary.json'), 'w'), indent=1)

# ------------------------------------------------------------------ stdout
T = tab
g = lambda sc, st, s: T[(T.scheme == sc) & (T.stratum == st) & (T.score == s)].iloc[0]
f3 = lambda r: f"{r.value:.4f} [{r.ci_lo:.4f}, {r.ci_hi:.4f}]"
fd = lambda r: f"{r.value:+.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"
for scheme, (col, title) in SCH.items():
    print(f'\n### {title}: headline within-family contrast\n')
    for st in ('b1_headline', f"b3_leave_largest_out({CFG['label_derived_facts'][scheme]['largest_mixed_family']})", 'b4_unseen_only_population_headline'):
        m = g(scheme, f'{st}:matched', 'esm')
        print(f"**{st}** — eligible {int(m.n_ex)} EX / {int(m.n_cy)} CY, {int(m.n_pairs)} unique pairs, {m.n_families} families, {int(m.n_clusters)} clusters\n")
        print('| Score | All P4 | Matched | Within | Matched − Within |\n|---|---|---|---|---|')
        for s in SC:
            a = g(scheme, 'a_all_P4', s)
            print(f"| {s} | {a.value:.4f} | {f3(g(scheme, f'{st}:matched', s))} | {f3(g(scheme, f'{st}:within', s))} | {fd(g(scheme, f'{st}:matched_minus_within', s))} |")
        for b in ('comp21', 'comp41'):
            print(f"| ESM − {b} | {fd(g(scheme, 'a_all_P4', f'delta_esm_minus_{b}'))} | {fd(g(scheme, f'{st}:matched', f'delta_esm_minus_{b}'))} | "
                  f"{fd(g(scheme, f'{st}:within', f'delta_esm_minus_{b}'))} | {fd(g(scheme, f'{st}:matched_minus_within', f'delta_esm_minus_{b}'))} |")
        print()
    mac = T[(T.scheme == scheme) & (T.stratum == 'b2_macro_within')]
    print('Macro within-family: ' + '; '.join(f"{r.score} {fd(r) if r.score.startswith('delta') else f3(r)}" for _, r in mac.iterrows())
          + f"  ({mac.iloc[0].note})\n")
    for ref in ('P123', 'P12'):
        print(f"**Novelty vs {ref.replace('P123', 'P1+P2+P3').replace('P12', 'P1+P2')}**\n")
        print('| Category | EX / CY | clusters | ESM-2 AUROC [CI] | Comp21 AUROC | Comp41 AUROC | Prior AUROC | ESM − Comp21 [CI] | ESM / Comp21 log-loss | ESM − Comp21 log-loss [CI] |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for cat in ('seen_only', 'unseen_only', 'mixed', 'unannotated'):
            sub = T[(T.scheme == scheme) & (T.stratum == f'c_{ref}:{cat}')]
            if sub.empty or sub.value.isna().all():
                print(f'| {cat} | 0 | — | — | — | — | — | — | — | — |'); continue
            e, c21, c41, pr, d = (sub[sub.score == k].iloc[0] for k in ('esm', 'comp21', 'comp41', 'prior', 'delta_esm_minus_comp21'))
            print(f"| {cat} | {int(e.n_ex)} / {int(e.n_cy)} | {int(e.n_clusters)} | {f3(e)} | {c21.value:.4f} | {c41.value:.4f} | {pr.value:.4f} | {fd(d)} | "
                  f"{e.log_loss:.3f} / {c21.log_loss:.3f} | {d.log_loss:+.3f} [{d.log_loss_lo:+.3f}, {d.log_loss_hi:+.3f}] |")
        cs = T[(T.scheme == scheme) & (T.stratum == f'c_{ref}:seen_only_minus_unseen_only')]
        print('\nseen_only − unseen_only: ' + '; '.join(f"{r.score.split('_', 1)[1]} {fd(r)}" for _, r in cs.iterrows()) + '\n')
print(f'done {time.time()-t0:.0f}s')
