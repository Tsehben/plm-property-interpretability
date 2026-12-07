#!/usr/bin/env python3 -B
"""Step 1: lock family taxonomy rules, strata definitions and the P1+P2 family prior BEFORE any
P4 score is read. Uses labels only (P1+P2 labels to fit the prior; P4 labels only to define
mixed-label families and the largest mixed family). No score file is opened here."""
import json, os, sys, datetime
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq3_lib as R

core = R.load_core()
fit, p4 = core[core.split == 'P1+P2'], core[core.split == 'P4']
assert len(fit) == 5190 and len(p4) == 2366 and p4.cluster_id30.nunique() == 1547
pi = float(fit.y.mean())

schemes, prior_rows = {}, []
for key, col in (('uniprot_family', 'uniprot_family'), ('pfam_arch', 'pfam_arch')):
    g = fit.dropna(subset=[col]).groupby(col).y.agg(ex='sum', n='size')
    g['rate_unsmoothed'] = g.ex / g.n
    g['rate_smoothed'] = (g.ex + R.A_SMOOTH * pi) / (g.n + R.A_SMOOTH)
    for f, r in g.iterrows():
        prior_rows.append((key, f, int(r.n), int(r.ex), r.rate_unsmoothed, r.rate_smoothed))
    d = p4.dropna(subset=[col]); m = d.groupby(col).y.agg(ex='sum', n='size'); m['cy'] = m.n - m.ex
    mixed = m[(m.ex > 0) & (m.cy > 0)].copy(); mixed['pairs'] = mixed.ex * mixed.cy
    mixed = mixed.sort_values(['pairs', 'n'], ascending=False, kind='mergesort')
    mixed = mixed.loc[sorted(mixed.index, key=lambda f: (-mixed.loc[f, 'pairs'], -mixed.loc[f, 'n'], f))]
    schemes[key] = {
        'n_families_P1P2': int(len(g)),
        'P4_seen_n': int(d[col].isin(g.index).sum()), 'P4_unseen_n': int((~d[col].isin(g.index)).sum()),
        'P4_no_id_n': int(p4[col].isna().sum()),
        'P4_mixed_families': [[f, int(r.ex), int(r.cy), int(r.pairs)] for f, r in mixed.iterrows()],
        'largest_mixed_family_P4': mixed.index[0],
        'top5_mixed_families_P4': list(mixed.index[:5]),
    }
fb = core.family_similarity_text.fillna('').ne('') & core.uniprot_family.map(
    lambda u: bool(u) and u.endswith(' family') and not u.endswith(('superfamily', 'subfamily')))
lower_collisions = int(core.uniprot_family.dropna().nunique() - core.uniprot_family.dropna().str.lower().nunique())

pd.DataFrame(prior_rows, columns=['scheme', 'family', 'n_P1P2', 'ex_P1P2', 'rate_unsmoothed', 'rate_smoothed']) \
    .to_csv(os.path.join(R.OUT, 'family_prior_p1p2.tsv'), sep='\t', index=False, float_format='%.10g')

cfg = {
    'frozen_before_P4_scoring': True,
    'frozen_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'scope': 'P4 evaluation only (2,366 proteins, 1,547 30%-identity clusters). P1+P2 used ONLY to define seen '
             'families and fit the family prior. P0 never read (absent from in_core manifest). SignalP 6.0 never '
             'loaded. No probe refit; scores are the saved RQ1 mean-pool layer-32 and composition log-odds.',
    'scores': {'esm': 'rq1_mean_pool/p4_log_odds_all_arms.npz key mean_L32 (1,280-d full-sequence mean pool, block 32)',
               'comp': 'same npz, key comp (41-d composition + length, original-run parameters)',
               'ranking': 'AUROC computed on prob = expit(log_odds), identical to RQ1 (sklearn predict_proba convention)',
               'consistency_check': 'npz mean_L32 must equal predictions_p3_p4.tsv P4 log_odds; RQ1 P4 AUROCs and '
                                    'mean_L32-minus-comp AUROC interval must reproduce exactly'},
    'family_definitions': {
        'primary_uniprot_family': {
            'source': R.INPUTS['uniprot_family_text'] + ' column family_similarity_text (UniProt SIMILARITY comment)',
            'rule': "strip 'Belongs to the ', split on '. ', take the first segment ending in the word 'family' that is "
                    "not 'superfamily'/'subfamily'; if none, take the first segment (typically superfamily). "
                    "No case normalisation. Empty text -> no family ID.",
            'n_core_fallback_to_first_segment': int((core.family_similarity_text.fillna('').ne('') & ~fb).sum()),
            'n_label_pairs_differing_only_by_case': lower_collisions},
        'sensitivity_pfam_architecture': {
            'source': R.INPUTS['pfam_long'] + ' (asserted identical to concept_table.tsv pfam_ids for all 10,104)',
            'rule': "sorted set of distinct Pfam accessions joined by '+'; all entry types; no Pfam -> no family ID. "
                    "domain_annotation_applies_to is not used to filter (matches the audit)."}},
    'strata': {
        'a_uncontrolled': 'all 2,366 P4 proteins pooled',
        'b_within_family': {
            'unit': 'valid pair = one EX and one CY P4 protein with the same family ID',
            'pair_weighted': 'fraction of all within-family pairs ordered correctly (ties 1/2)',
            'macro': 'unweighted mean of per-family AUROC over mixed-label families; in a bootstrap draw, families '
                     'lacking either class are dropped from that draw\'s mean',
            'leave_largest_out': 'pair-weighted, excluding the mixed family with most EX x CY pairs on P4 '
                                 '(ties: more proteins, then alphabetical) -- label-only rule',
            'cross_cluster_only': 'pair-weighted over pairs whose two proteins are in different 30%-identity clusters',
            'per_family': 'top 5 mixed families by pair count, descriptive only'},
        'c_novelty': {'seen': 'family ID present among P1+P2 proteins (any label)', 'unseen': 'family ID never in P1+P2',
                      'no_id': 'no family ID under the scheme', 'contrast': 'paired seen minus unseen AUROC'},
        'd_family_prior': {
            'fit_on': 'P1+P2 labels only (5,190 proteins)', 'global_prior_P1P2_EX_fraction': pi,
            'unsmoothed': 'family EX fraction in P1+P2; unseen / no-ID -> global prior',
            'smoothed': f'(ex + A * pi) / (n + A), A = {R.A_SMOOTH} pseudo-proteins at the global prior; unseen / no-ID -> pi',
            'log_loss': 'reported for the smoothed prior only (unsmoothed rates of exactly 0 or 1 give infinite loss)',
            'table': 'rq3_family_matching/family_prior_p1p2.tsv'}},
    'bootstrap': {'type': 'paired whole-cluster, 30% identity, unstratified, same draws as RQ1', 'B': R.B, 'seed': R.SEED,
                  'n_clusters': 1547, 'interval': 'percentile 95%',
                  'pair_weight_in_draw': 'w_i * w_j (cluster multiplicities)',
                  'undefined': 'draws with a class absent are excluded per metric and counted'},
    'metrics': {'primary': ['AUROC [95% CI]', 'error_rate = 1 - AUROC'],
                'secondary': 'log-loss (mean BCE, natural log, exact from log-odds); depends on class prevalence, '
                             'which differs between strata -- not comparable across strata'},
    'label_derived_facts': schemes,
    'input_sha256': {k: R.sha256(v) for k, v in R.INPUTS.items()},
}
json.dump(cfg, open(os.path.join(R.OUT, 'config.json'), 'w'), indent=1)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'P4_mixed_families'} for k, v in schemes.items()}, indent=1))
print('global prior', pi)
