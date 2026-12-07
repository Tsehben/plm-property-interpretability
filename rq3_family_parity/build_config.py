#!/usr/bin/env python3 -B
"""Step 1: lock schemes, novelty categories, pair sets and the P1+P2 family prior BEFORE any P4
score is read. Labels only (P1+P2 labels fit the prior; P1-P3 family sets define novelty; P4
labels define mixed families / pairs / largest family). No score file is opened."""
import datetime, json, os, sys
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parity_lib as R

core = R.load_core()
fit, p4 = core[core.split == 'P1+P2'], core[core.split == 'P4'].reset_index(drop=True)
p123 = core[core.split.isin(['P1+P2', 'P3'])]
assert len(fit) == 5190 and len(p4) == 2366 and p4.cluster_id30.nunique() == 1547
pi = float(fit.y.mean()); y4 = p4.y.values
SCH = {'pfam_any': 'pfam_set', 'uniprot_family': 'uniprot_set'}
facts, prior_rows = {}, []
for s, col in SCH.items():
    ref123 = frozenset().union(*fit[col], *core[core.split == 'P3'][col])
    ref12 = frozenset().union(*fit[col])
    n123 = p4[col].map(lambda f: R.novelty(f, ref123)); n12 = p4[col].map(lambda f: R.novelty(f, ref12))
    # P1+P2 family prior (smoothed, A pseudo-proteins at the global prior); multi-ID proteins
    # contribute to every one of their families
    ex, n = {}, {}
    for fs, lab in zip(fit[col], fit.y):
        for f in fs: ex[f] = ex.get(f, 0) + lab; n[f] = n.get(f, 0) + 1
    rate = {f: (ex[f] + R.A_SMOOTH * pi) / (n[f] + R.A_SMOOTH) for f in n}
    prior_rows += [(s, f, n[f], ex[f], ex[f] / n[f], rate[f]) for f in sorted(n)]
    I, J, fp = R.build_pairs(y4, list(p4[col]))
    sizes = sorted(((f, len(ix)) for f, ix in fp.items()), key=lambda t: (-t[1], t[0]))
    largest = sizes[0][0]
    I2, J2, fp2 = R.build_pairs(y4, [fs - {largest} for fs in p4[col]])
    elig = np.unique(np.r_[I, J])
    facts[s] = {
        'n_mixed_families_P4': len(fp), 'n_unique_pairs_P4': int(len(I)),
        'n_pairs_counted_per_family_sum': int(sum(len(v) for v in fp.values())),
        'n_eligible_proteins': int(len(elig)), 'n_eligible_ex': int(y4[elig].sum()), 'n_eligible_cy': int((1 - y4[elig]).sum()),
        'n_eligible_clusters': int(p4.cluster_id30.iloc[elig].nunique()),
        'largest_mixed_family': largest, 'largest_family_pairs': sizes[0][1],
        'top10_mixed_families_by_pairs': sizes[:10],
        'leave_largest_out_pairs': int(len(I2)), 'leave_largest_out_families': len(fp2),
        'novelty_P123_counts': n123.value_counts().to_dict(), 'novelty_P12_counts': n12.value_counts().to_dict(),
    }
    p4[f'novelty_{s}_P123'] = n123.values; p4[f'novelty_{s}_P12'] = n12.values
    p4[f'prior_{s}'] = [float(np.mean([rate[f] for f in fs if f in rate])) if any(f in rate for f in fs) else pi for fs in p4[col]]
pd.DataFrame(prior_rows, columns=['scheme', 'family', 'n_P1P2', 'ex_P1P2', 'rate_unsmoothed', 'rate_smoothed']) \
    .to_csv(os.path.join(R.OUT, 'family_prior_p1p2.tsv'), sep='\t', index=False, float_format='%.10g')

cfg = {
    'frozen_before_P4_scoring': True,
    'frozen_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
    'scope': 'P4 only (2,366 proteins, 1,547 30%-identity clusters). No refits; scores are the saved rq1_mean_pool_cv '
             'log-odds. P0 never read (absent from in_core manifest). SignalP 6.0 never loaded.',
    'scores': {'esm': 'rq1_mean_pool_cv/p4_log_odds_all_arms.npz key esm_cv (tuned-C mean pool, layer 31, C=1e-4)',
               'comp21': 'same npz, key comp21 (PRIMARY parity baseline: 20 AA fractions + ln length, grouped-CV C)',
               'comp41': 'same npz, key comp41 (secondary: 41-d composition + first-30, original-run parameters)',
               'family_prior': 'secondary: P1+P2 smoothed family EX rate (see d_family_prior)',
               'ranking': 'AUROC on prob = expit(log_odds); prior ranked on its probability'},
    'family_schemes': {
        'primary_pfam_any': {
            'source': R.INPUTS['pfam_long'] + ' (UniProt Pfam cross-references, all entry types)',
            'rule': 'each protein keeps its SET of Pfam IDs; two proteins match if they share >= 1 Pfam ID; '
                    'each unique EX-CY pair counted once (nesg metrics.within_family_pairs convention)',
            'difference_from_nesg': 'NESG uses GA-passing hmmscan hits with clan e-value competition (overlapping '
                                    'same-clan hits keep the best e-value). Domain coordinates and e-values are not '
                                    'cached locally, so clan resolution is NOT applied here: proteins keep every '
                                    'recorded Pfam ID, which can create extra shared-family pairs via clan-overlap '
                                    'duplicates.'},
        'secondary_uniprot_family': {
            'source': R.INPUTS['uniprot_family_text'] + ' family_similarity_text',
            'rule': 'identical to rq3_family_matching (plain family level, first segment fallback); single label, '
                    'so share-any reduces to exact match'}},
    'within_family': {
        'all': 'AUROC over all 2,366 P4 proteins',
        'eligible': 'proteins appearing in >= 1 within-family pair (= members of >= 1 mixed-label family)',
        'matched': 'AUROC over eligible proteins using ALL their EX-CY pairs',
        'within': 'pair-weighted AUROC over unique within-family pairs (ties 1/2)',
        'headline': 'matched - within, paired cluster bootstrap (isolates the family effect from subset selection)',
        'macro': 'unweighted mean of per-family AUROC over mixed-label families (a pair shared by several families '
                 'counts in each); in a draw, families with zero pair weight are dropped',
        'leave_largest_out': 'remove the family with most unique pairs from every protein\'s set, rebuild eligible '
                             'proteins and unique pairs (pairs that also share another family survive)',
        'unseen_population_diagnostic': 'headline recomputed with both pair endpoints restricted to unseen_only (P1+P2+P3 ref)'},
    'novelty': {'primary_reference': 'P1+P2+P3 (= NESG train + validation)', 'secondary_reference': 'P1+P2',
                'categories': {'unannotated': 'no family ID', 'unseen_only': 'no ID in reference',
                               'seen_only': 'all IDs in reference', 'mixed': 'some but not all IDs in reference'},
                'contrast': 'paired seen_only - unseen_only'},
    'd_family_prior': {'fit_on': 'P1+P2 labels only', 'global_prior': pi, 'A': R.A_SMOOTH,
                       'rate': '(ex + A * pi) / (n + A) per family', 'protein_score': 'mean smoothed rate over the protein\'s '
                       'families present in P1+P2; global prior if none', 'table': 'rq3_family_parity/family_prior_p1p2.tsv'},
    'bootstrap': {'type': 'paired whole-cluster, 30% identity, all 1,547 P4 clusters resampled for every stratum',
                  'B': R.B, 'seed': R.SEED, 'interval': 'percentile 95%', 'pair_weight': 'w_i * w_j',
                  'undefined': 'draws with a class (or no pairs) absent are excluded per metric and counted'},
    'metrics': {'primary': 'AUROC [95% CI]', 'secondary': 'log-loss (mean BCE, natural log) where a protein set is defined; '
                'prevalence differs between strata, so log-loss is not comparable across strata'},
    'label_derived_facts': facts,
    'input_sha256': {k: R.sha256(v) for k, v in R.INPUTS.items()},
}
json.dump(cfg, open(os.path.join(R.OUT, 'config.json'), 'w'), indent=1, default=str)
p4[['ACC', 'novelty_pfam_any_P123', 'novelty_pfam_any_P12', 'novelty_uniprot_family_P123',
    'novelty_uniprot_family_P12', 'prior_pfam_any', 'prior_uniprot_family']].to_csv(
    os.path.join(R.OUT, '_locked_p4_labels_only.tsv'), sep='\t', index=False, float_format='%.17g')
print(json.dumps({s: {k: v for k, v in f.items() if k != 'top10_mixed_families_by_pairs'} for s, f in facts.items()}, indent=1, default=str))
for s, f in facts.items(): print(s, 'top10', f['top10_mixed_families_by_pairs'])
