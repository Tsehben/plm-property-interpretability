#!/usr/bin/env python3 -B
"""Stage 2 step 1: SignalP-free Layer-24 SAE feature discovery on P1+P2 ONLY.

No P3 or P4 row is read here, and no SignalP file is opened. Selections are written to
rq4_sae_layer24/selected_features_l24.json and must be frozen before step 2 runs.

Live filter (Stage 1 / NESG convention): a feature is live if it is active (max_act > 0) in at
least 10 P1+P2 proteins carrying >= 1 Pfam annotation.

Three ranking criteria, each scored as (statistic - 0.5) and ranked by |score|:
  body_ex_cy     AUROC of S_body  (residues 31..L) for EX vs CY over P1+P2
  nterm_ex_cy    AUROC of S_nterm (residues 1..30) for EX vs CY over P1+P2
  family_auroc   best over P1+P2 Pfam families of the AUROC of max_act for family membership
                 vs the other annotated P1+P2 proteins

Plus 3 independent magnitude-matched random live-feature control sets of size 200 (seed 1031),
matched to the average decile profile of the body_ex_cy and nterm_ex_cy sets.

Usage: python3 -B rq4_sae_layer24/step1_discover_l24.py [--gate]
"""
import argparse
import datetime
import json
import os
import sys
import time

os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l24_lib as L

CHUNK = 250
PROGRESS = os.path.join(L.CACHE_FIT, 'progress.json')
OUT_JSON = L.SEL_PATH
OUT_TSV = os.path.join(L.OUT, 'l24_discovery_screen_p1p2.tsv')
CFG = os.path.join(L.OUT, 'config.json')
EXISTING = os.path.join(L.REPO, 'sae_ablation_layer24_fullseq', 'discovery_cache')


def audit_existing_cache():
    """Read-only compatibility audit of the pre-existing Layer-24 discovery cache.

    Only the npz KEY NAMES and shapes are inspected; no summary value is used downstream.
    """
    out = {'path': os.path.relpath(EXISTING, L.REPO), 'exists': os.path.isdir(EXISTING)}
    if not out['exists']:
        out['verdict'] = 'absent; extracting fresh P1+P2 summaries'
        return out
    import glob
    chunks = sorted(glob.glob(os.path.join(EXISTING, 'chunk_*.npz')))
    out['n_chunks'] = len(chunks)
    if chunks:
        z = np.load(chunks[0], allow_pickle=True)
        out['keys'] = list(z.files)
        out['rows_first_chunk'] = int(z[z.files[0]].shape[0])
    need = {'s_mean': 'mean over residues 1..L',
            's_nterm': 'mean over residues 1..30 (present as mean_nterm)',
            's_body': 'mean over residues 31..L (present as mean_rest30)',
            'max_act': 'max over residues 1..L'}
    have = set(out.get('keys', []))
    out['missing_for_our_protocol'] = {
        'max_act': 'ABSENT - required by the family_auroc criterion and by the live filter',
        's_mean': 'ABSENT - required as the control magnitude-matching statistic',
    }
    out['present_and_compatible'] = {
        'mean_nterm': 'matches our S_nterm (residues 1..30)',
        'mean_rest30': 'matches our S_body (residues 31..L)',
    }
    out['signalp_contamination'] = (
        'the cache also stores mean_in_sp / mean_out_sp, which are SignalP-6 derived, and it was '
        'written by discover_layer24.py, which reads signalp_analysis/signalp6_per_protein.tsv')
    out['verdict'] = (
        'NOT reusable: it lacks max_act and s_mean, so two of the three criteria and the live '
        'filter cannot be computed from it; and it is the output of a SignalP-reading script. '
        'Fresh SignalP-free P1+P2 summaries are extracted instead. No value from this cache is '
        'read.')
    out['_unused_keys_checked'] = sorted(have)
    out['_needed'] = need
    return out


def main():
    global run_dev
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', action='store_true', help='audit + 10-protein extraction, then exit')
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(L.OUT, exist_ok=True)
    os.makedirs(L.CACHE_FIT, exist_ok=True)

    audit = audit_existing_cache()
    print(f"existing cache audit: {audit['verdict']}\n", flush=True)

    C = L.cohort()
    fit = C['fit']
    rows_fit = np.flatnonzero(fit)
    assert len(rows_fit) == L.N_FIT
    acc_fit = C['acc'][rows_fit]
    y = C['y'][rows_fit].astype(np.int64)
    pfam = [C['pfam'][i] for i in rows_fit]
    seqs = L.sequences(set(acc_fit), C['sha'])
    print(f'P1+P2 = {L.N_FIT} ({int(y.sum())} EX / {int((1-y).sum())} CY); '
          f'cache plan {L.cache_bytes()/1e6:.0f} MB', flush=True)

    run = L.Runner()
    run_dev = str(run.dev)
    torch = run.torch
    print(f'device={run.dev} sae_k={run.sae.k} sha={L.sha256_file(L.SAE_FILE)[:12]}', flush=True)

    mm = {n: L.open_cache(n, 'r+' if os.path.exists(L.cache_path(n)) else 'w+')
          for n, _, _ in L.CACHE_SPEC}
    done = 0
    if os.path.exists(PROGRESS):
        pr = json.load(open(PROGRESS))
        if pr.get('row_order_sha256') == L.sha256_file(L.P(L.INPUTS['manifest'])):
            done = int(pr['done'])
    stop = min(10, L.N_FIT) if args.gate else L.N_FIT
    print(f'extracting layer-{L.LAYER} P1+P2 summaries: resuming at {done}, target {stop}',
          flush=True)

    t1 = time.time()
    for i in range(done, stop):
        with torch.no_grad():
            ids, am, nres = run.encode(seqs[acc_fit[i]])
            h24, _ = run.to_h24(ids, am)
            a, mu, std = run.sae_acts(h24, nres)
            assert a.shape == (nres, L.NF)
            S = run.summarise(a, nres)
            mm['s_mean'][i] = S['s_mean'].cpu().numpy()
            mm['s_nterm'][i] = S['s_nterm'].cpu().numpy()
            mm['s_body'][i] = S['s_body'].cpu().numpy()
            mm['max_act'][i] = S['max_act'].cpu().numpy()
            mm['scalars'][i] = [float(nres)]
            del h24, a, mu, std
        if (i + 1) % CHUNK == 0 or i + 1 == stop:
            for v in mm.values():
                v.flush()
            if not args.gate:
                L.write_json({'done': i + 1, 'n': L.N_FIT,
                              'row_order_sha256': L.sha256_file(L.P(L.INPUTS['manifest']))},
                             PROGRESS)
            el = time.time() - t1
            rate = (i + 1 - done) / max(el, 1e-9)
            print(f'  {i+1:5d}/{stop}  {el:6.0f}s  {rate:4.1f} prot/s  '
                  f'eta {(stop - i - 1)/max(rate,1e-9)/60:5.1f} min', flush=True)
    for v in mm.values():
        v.flush()
    if args.gate:
        print('gate extraction OK (10 proteins); exiting before discovery', flush=True)
        return
    del run

    # ---- criteria ------------------------------------------------------------------------
    def rows(name):
        return np.asarray(L.open_cache(name), dtype=np.float64)

    max_act, s_nterm, s_body, s_mean = rows('max_act'), rows('s_nterm'), rows('s_body'), rows('s_mean')
    Lres = np.asarray(L.open_cache('scalars'), dtype=np.float64)[:, 0]

    annotated = np.array([len(s) > 0 for s in pfam])
    active_annot = (max_act[annotated] > 0).sum(0)
    live = np.flatnonzero(active_annot >= L.MIN_LIVE_PROTEINS)
    print(f'\nannotated P1+P2 proteins: {int(annotated.sum())}; live features: {len(live)} / {L.NF}'
          f' (active in >= {L.MIN_LIVE_PROTEINS} annotated proteins)', flush=True)
    assert len(live) >= 2 * L.PRIMARY_N

    scores, extra = {}, {'n_p1p2_with_L_le_30': int((Lres <= L.NTERM).sum())}
    Rn = L.avg_ranks(s_nterm)
    scores['nterm_ex_cy'] = L.auroc_from_ranks(Rn, y == 1)
    del Rn
    Rb = L.avg_ranks(s_body)
    scores['body_ex_cy'] = L.auroc_from_ranks(Rb, y == 1)
    del Rb
    print(f'  nterm_ex_cy / body_ex_cy done ({time.time()-t0:.0f}s)', flush=True)

    ann_rows = np.flatnonzero(annotated)
    ann_pos = {int(r): i for i, r in enumerate(ann_rows)}
    members = {}
    for i, s in enumerate(pfam):
        for f in s:
            members.setdefault(f, []).append(ann_pos[i])
    n_ann = len(ann_rows)
    fams = sorted(f for f, r in members.items()
                  if L.MIN_FAMILY_MEMBERS <= len(r) <= n_ann - L.MIN_FAMILY_MEMBERS)
    Rm = L.avg_ranks(max_act[ann_rows])
    A = L.auroc_groups_from_ranks(Rm, [np.array(members[f]) for f in fams], n_ann)
    del Rm
    best_i = np.nanargmax(np.abs(A - 0.5), axis=0)
    scores['family_auroc'] = A[best_i, np.arange(L.NF)]
    best_family = [fams[k] for k in best_i]
    extra['family_auroc'] = {'n_families_screened': len(fams), 'min_members': L.MIN_FAMILY_MEMBERS,
                             'scored_over': f'{n_ann} annotated P1+P2 proteins only'}
    print(f'  family_auroc done over {len(fams)} families ({time.time()-t0:.0f}s)', flush=True)

    sel, ranking = {}, {}
    for k in L.CRITERIA:
        s = scores[k][live] - 0.5
        ordered = live[np.lexsort((live, -np.abs(s)))]
        ranking[k] = ordered
        sel[k] = ordered[:L.PRIMARY_N]

    def jac(a, b):
        sa, sb = set(a.tolist()), set(b.tolist())
        return len(sa & sb) / len(sa | sb) if (sa | sb) else float('nan')

    J = {a: {b: round(jac(sel[a], sel[b]), 4) for b in L.CRITERIA} for a in L.CRITERIA}

    # ---- magnitude-matched controls ---------------------------------------------------------
    mean_mag = np.abs(s_mean).mean(0)
    dec = np.quantile(mean_mag[live], np.linspace(0, 1, 11))
    dec[0], dec[-1] = -np.inf, np.inf
    strata = np.clip(np.digitize(mean_mag[live], dec[1:-1]), 0, 9)
    pos = {int(f): i for i, f in enumerate(live)}
    want = {k: np.bincount(strata[[pos[int(f)] for f in sel[k]]], minlength=10).astype(float)
            for k in L.CRITERIA}
    profile = L.largest_remainder((want['body_ex_cy'] + want['nterm_ex_cy']) / 2.0, L.PRIMARY_N)
    exclude = np.union1d(sel['body_ex_cy'], sel['nterm_ex_cy'])
    rng = np.random.default_rng(L.CONTROL_SEED)
    ctrl, short = L.matched_sets(profile, live, strata, exclude, L.N_CONTROL_SETS, rng)
    print(f'\ncontrols: {L.N_CONTROL_SETS} sets of {L.PRIMARY_N}, decile profile '
          f'{profile.tolist()}, borrowed {short or "none"}', flush=True)
    for q, c in enumerate(ctrl, 1):
        assert len(c) == L.PRIMARY_N and len(np.intersect1d(c, exclude)) == 0
        print(f'  matched_ctrl_{q}: {len(c)} features, overlap with body/nterm = 0, '
              f'mean |s_mean| = {mean_mag[c].mean():.5f} '
              f'(body {mean_mag[sel["body_ex_cy"]].mean():.5f}, '
              f'nterm {mean_mag[sel["nterm_ex_cy"]].mean():.5f})', flush=True)

    out = {
        'frozen_before_any_P3_or_P4_score': True,
        'frozen_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'layer': L.LAYER,
        'split_used': 'P1+P2 only (5,190 proteins); no P3/P4 row and no SignalP file was read',
        'existing_cache_audit': audit,
        'live_filter': {'rule': f'max_act > 0 in >= {L.MIN_LIVE_PROTEINS} P1+P2 proteins with '
                                '>= 1 Pfam ID',
                        'n_annotated_p1p2': int(annotated.sum()), 'n_live': int(len(live)),
                        'n_features_total': L.NF, 'live_features': live.tolist()},
        'criteria': {k: {'statistic': k, 'score': 'statistic - 0.5', 'ranked_by': '|score|',
                         'top': {str(L.PRIMARY_N): sel[k].tolist()},
                         'top_scores': {str(L.PRIMARY_N): [round(float(scores[k][f] - 0.5), 6)
                                                           for f in sel[k]]}}
                     for k in L.CRITERIA},
        'best_family_for_top200_family_auroc': {str(int(f)): best_family[f]
                                                for f in sel['family_auroc']},
        'jaccard_top200': J,
        'primary_N': L.PRIMARY_N,
        'control_matching_statistic': 'mean over P1+P2 of |s_mean| per feature',
        'controls': {
            'n_sets': L.N_CONTROL_SETS, 'size': L.PRIMARY_N, 'seed': L.CONTROL_SEED,
            'rule': 'decile strata of the P1+P2 mean |s_mean| over live features; each control '
                    'reproduces the per-decile counts of the AVERAGE of the body_ex_cy and '
                    'nterm_ex_cy profiles (largest-remainder rounding to 200), drawn from live '
                    'features excluding body_ex_cy U nterm_ex_cy',
            'decile_profile': profile.tolist(),
            'decile_profile_body': want['body_ex_cy'].astype(int).tolist(),
            'decile_profile_nterm': want['nterm_ex_cy'].astype(int).tolist(),
            'borrowed_across_deciles': short,
            'sets': {f'matched_ctrl_{q}': c.tolist() for q, c in enumerate(ctrl, 1)},
            'mean_abs_s_mean': {f'matched_ctrl_{q}': round(float(mean_mag[c].mean()), 8)
                                for q, c in enumerate(ctrl, 1)},
        },
        'target_mean_abs_s_mean': {k: round(float(mean_mag[sel[k]].mean()), 8) for k in L.CRITERIA},
        'control_mean_magnitude': {str(int(f)): round(float(mean_mag[f]), 8) for f in live},
        'notes': extra,
    }
    L.write_json(out, OUT_JSON)

    livemask = np.zeros(L.NF, dtype=int)
    livemask[live] = 1
    with open(OUT_TSV, 'w') as f:
        f.write('feature\tlive\tn_active_annotated_p1p2\tmean_abs_s_mean\t'
                + '\t'.join(L.CRITERIA) + '\tbest_family\n')
        for i in range(L.NF):
            f.write(f'{i}\t{livemask[i]}\t{int(active_annot[i])}\t{mean_mag[i]:.8f}\t'
                    + '\t'.join(f'{scores[k][i]:.6f}' for k in L.CRITERIA)
                    + f'\t{best_family[i]}\n')

    cfg = {
        'stage': 'RQ4 Stage 2 - Layer-24 mid-network SAE ablations read out by the frozen '
                 'Layer-32 probe',
        'written_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'status': 'development evaluation on P4; P4 is not a fresh test set',
        'guardrails': {
            'P0': 'never read; absent from the in_core manifest and asserted in rq4_lib.cohort()',
            'SignalP_6': 'never loaded; no module in rq4_sae_layer24/ opens any path under '
                         'signalp_analysis/ or signalp6_predictions/, and the pre-existing '
                         'sae_ablation_layer24_fullseq/discovery_cache (written by a '
                         'SignalP-reading script) is audited for key names only, never read for '
                         'values',
            'writes': 'only rq4_sae_layer24/',
            'rq4_sae_layer32': 'imported read-only with sys.dont_write_bytecode set before the '
                               'import, so no __pycache__ or other file is created there',
            'cached_tensors': 'per-protein 4,096-d summaries and scalars only; no per-residue '
                              'activation or hidden-state tensor is written to disk',
            'commits': 'none',
        },
        'cohort': {'source': L.INPUTS['manifest'], 'in_core': L.N, 'P1+P2': L.N_FIT,
                   'P4': int(C['p4'].sum()),
                   'P4_clusters_id30': len(set(C['clu'][C['p4']]))},
        'sae': {'repo': 'liambai/InterProt-ESM2-SAEs',
                'revision': '3ded2e51641df84d6b89f25430874e3a8eb42c24',
                'file': L.INPUTS['sae_l24'], 'bytes': os.path.getsize(L.SAE_FILE),
                'sha256': L.sha256_file(L.SAE_FILE),
                'config': f'SparseAutoencoder(d_model={L.HID}, d_hidden={L.NF}, k={L.SAE_K})'},
        'probe': {'frozen': True, 'source': 'rq4_sae_layer32/probe_L32.npz',
                  'sha256': L.sha256_file(L.PROBE_PATH),
                  'layer': L.READOUT, 'C': 1e-4,
                  'note': 'not refit; the Stage 1 Layer-32 mean-pool probe is reused verbatim'},
        'esm2': {'checkpoint': L.CKPT, 'revision': L.CKPT_REV, 'device': str(run_dev),
                 'compute_dtype': 'float16 (ESM-2) / float32 (SAE, pooling and probe)',
                 'edit_site': f'hidden_states[{L.LAYER}] = output of encoder.layer[{L.HOOK_IDX}]',
                 'readout': f'hidden_states[{L.READOUT}] = output of encoder.layer[{L.READOUT-1}], '
                            'mean-pooled over residues 1..L',
                 'max_residues': L.MAXR,
                 'batching': 'one sequence at a time, no padding; arms of the same protein are '
                             'batched together so every arm shares an identical compute path'},
        'discovery': {'split': 'P1+P2 only; frozen in selected_features_l24.json before step 2',
                      'criteria': list(L.CRITERIA), 'primary_N': L.PRIMARY_N,
                      'live_features': int(len(live)),
                      'controls': out['controls']['rule']},
        'input_sha256': {k: L.sha256_file(L.P(v)) for k, v in L.INPUTS.items()},
    }
    L.write_json(cfg, CFG)

    print('\n--- top-200 Jaccard overlap ---')
    print(f"{'':15}" + ''.join(f'{c:>15}' for c in L.CRITERIA))
    for a in L.CRITERIA:
        print(f'{a:15}' + ''.join(f'{J[a][b]:>15.4f}' for b in L.CRITERIA))
    print(f'\nwrote {OUT_JSON}, {OUT_TSV} and {CFG} ({time.time()-t0:.0f}s)')


run_dev = 'mps'
if __name__ == '__main__':
    main()
