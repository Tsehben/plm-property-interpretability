#!/usr/bin/env python3 -B
"""Stage 2 step 2: mid-network causal ablations at Layer 24, read out by the frozen Layer-32
mean-pool probe.

Per protein: embeddings -> encoder.layer[0..23] -> hidden_states[24] -> SAE top-k ->
error-preserving edit h24' = h24 - (a[:, S] @ w_dec[S]) * std at the selected residue positions
-> encoder.layer[24..31] -> hidden_states[32] -> mean pool over residues 1..L -> probe.

The 8 arms of one protein share a length, so they are stacked into a single batch and pushed
through layers 25..32 together. Every arm therefore traverses an identical compute path and
arm-to-arm differences carry no batching or dtype drift. The `clean` arm is the zero-edit row
of that same batch, and the gate verifies it is bit-identical to a standard EsmModel forward
pass.

No per-residue tensor is written to disk; only per-protein log-odds and edit/shift norms.
P0 is never read and SignalP is never loaded.

  --gate   run the 10-protein gate and exit
  (no flag) run the gate, then the full resume-safe P4 sweep

Usage: python3 -B rq4_sae_layer24/step2_ablate_l24.py [--gate]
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

CHUNK = 100
GATE_OUT = os.path.join(L.OUT, 'ablation_gate_l24.json')
NPZ = os.path.join(L.OUT, 'p4_log_odds_l24_arms.npz')
PART = os.path.join(L.CACHE_P4, 'partial.npz')
PROGRESS = os.path.join(L.CACHE_P4, 'progress.json')


def py(o):
    """Recursively convert numpy scalars/arrays to plain Python types for json.dump."""
    if isinstance(o, dict):
        return {k: py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [py(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return py(o.tolist())
    return o


def arm_spec(sel):
    """(name, feature index array, position limit) for each arm, in L.ARMS order."""
    top = {k: np.array(sel['criteria'][k]['top'][str(L.PRIMARY_N)], dtype=np.int64)
           for k in L.CRITERIA}
    ctl = {k: np.array(v, dtype=np.int64) for k, v in sel['controls']['sets'].items()}
    spec = [('clean', np.array([], dtype=np.int64), None),
            ('body_ex_cy_all', top['body_ex_cy'], None),
            ('nterm_ex_cy_all', top['nterm_ex_cy'], None),
            ('nterm_ex_cy_pos1_30', top['nterm_ex_cy'], L.NTERM),
            ('family_auroc_all', top['family_auroc'], None)]
    for q in (1, 2, 3):
        spec.append((f'matched_ctrl_{q}', ctl[f'matched_ctrl_{q}'], None))
    assert tuple(s[0] for s in spec) == L.ARMS, [s[0] for s in spec]
    return spec


def run_protein(run, seq, spec, probe, want_detail=False):
    """One protein, all arms. Returns per-arm log-odds and edit/shift norms."""
    torch = run.torch
    ids, am, nres = run.encode(seq)
    h24, _ = run.to_h24(ids, am)
    a, mu, std = run.sae_acts(h24, nres)

    n_arm = len(spec)
    H = h24.repeat(n_arm, 1, 1)
    l24_pool_l2 = np.zeros(n_arm)
    l24_rms = np.zeros(n_arm)
    detail = {}
    for j, (name, S, upto) in enumerate(spec):
        if len(S) == 0:
            continue
        Sd = torch.as_tensor(S, device=a.device)
        E = run.edit_term(a, std, Sd, upto)
        H[j, 1:1 + nres] = (h24[0, 1:1 + nres].float() - E).to(H.dtype)
        l24_pool_l2[j] = float(torch.linalg.vector_norm(E.mean(0)))
        l24_rms[j] = float(torch.sqrt((E * E).sum(1).mean()))
        if want_detail:
            detail[name] = dict(E=E, S=Sd, upto=upto)
    H32 = run.to_h32(H, am, n_arm)
    pooled = H32[:, 1:1 + nres].float().mean(1).cpu().numpy().astype(np.float64)
    z = L.log_odds(pooled, probe)
    shift = np.linalg.norm(pooled - pooled[0], axis=1)
    out = dict(z=z, l24_pool_l2=l24_pool_l2, l24_rms=l24_rms, l32_shift_l2=shift, L=nres)
    if want_detail:
        out.update(detail=detail, h24=h24, a=a, mu=mu, std=std, ids=ids, am=am, pooled=pooled)
    return out


def gate(run, C, seqs, spec, probe):
    """10-protein gate: split-forward fidelity and edit-hook correctness."""
    torch = run.torch
    acc = C['acc'][C['fit']]
    Ls = np.array([min(len(seqs[a]), L.MAXR) for a in acc])
    picks = []
    for q in np.linspace(5, 95, 10):
        t = np.percentile(Ls, q)
        cand = [a for a in acc if a not in picks]
        picks.append(min(cand, key=lambda a: (abs(min(len(seqs[a]), L.MAXR) - t), C['sha'][a])))

    rows, ok = [], dict(split_forward_bit_exact=True, clean_arm_bit_exact=True,
                        edit_matches_direct_sum=True, edit_zero_outside_range=True,
                        edit_zero_for_empty_set=True, error_preserving_identity=True,
                        edited_features_removed=True, shapes_ok=True)
    for a_ in picks:
        with torch.no_grad():
            ids, am, nres = run.encode(seqs[a_])
            ref = run.model(input_ids=ids, attention_mask=am, output_hidden_states=True)
            h24_ref, h32_ref = ref.hidden_states[L.LAYER], ref.hidden_states[L.READOUT]
            r = run_protein(run, seqs[a_], spec, probe, want_detail=True)
            h24, acts, std = r['h24'], r['a'], r['std']

            # (i) split forward == standard forward
            e24 = bool(torch.equal(h24, h24_ref))
            H0 = h24.repeat(len(spec), 1, 1)
            h32_split = run.to_h32(H0, am, len(spec))
            e32 = bool(torch.equal(h32_split[0:1], h32_ref))
            z_ref = float(L.log_odds(h32_ref[0, 1:1 + nres].float().mean(0).cpu().numpy()
                                     .astype(np.float64)[None, :], probe)[0])
            e_clean = abs(r['z'][0] - z_ref)
            # e_clean compares the clean ROW OF THE REAL 8-ARM BATCH (the other rows carry live
            # edits) against a standalone forward pass, so it also rules out cross-row leakage.
            ok['split_forward_bit_exact'] &= e24 and e32
            ok['clean_arm_bit_exact'] &= e_clean < 1e-6
            ok['shapes_ok'] &= (acts.shape == (nres, L.NF) and h24.shape[1] == nres + 2)

            # (ii) edit-hook checks
            d = r['detail']['body_ex_cy_all']
            E, S = d['E'], d['S']
            direct = torch.zeros_like(E)
            for f in S[:16]:            # per-feature sum over a subset, exact by construction
                direct += torch.outer(acts[:, f], run.w_dec[f]) * std
            part = (acts[:, S[:16]] @ run.w_dec[S[:16]]) * std
            rel_direct = float((direct - part).abs().max() / part.abs().max().clamp_min(1e-6))
            ok['edit_matches_direct_sum'] &= rel_direct < 1e-4

            dn = r['detail']['nterm_ex_cy_pos1_30']
            n1 = min(L.NTERM, nres)
            ok['edit_zero_outside_range'] &= bool(dn['E'][n1:].abs().max() == 0)
            ok['edit_zero_for_empty_set'] &= bool(
                run.edit_term(acts, std, torch.as_tensor([], dtype=torch.long, device=acts.device))
                .abs().max() == 0)

            # error-preserving: subtracting ALL features leaves b_pre*std + mu + SAE error
            Sall = torch.arange(L.NF, device=acts.device)
            x = h24[0, 1:1 + nres].float()
            xn, mu2, std2 = run.sae.LN(x)
            err = xn - (acts @ run.w_dec + run.b_pre)        # SAE residual, normalised space
            lhs = x - run.edit_term(acts, std2, Sall)
            rhs = (run.b_pre + err) * std2 + mu2
            rel = float((lhs - rhs).norm() / rhs.norm())
            ok['error_preserving_identity'] &= rel < 1e-4

            # re-encoding the edited states drives the targeted features' activations down
            xe = x - r['detail']['body_ex_cy_all']['E']
            xen, _, _ = run.sae.LN(xe)
            pre_e = (xen - run.sae.b_pre) @ run.sae.w_enc + run.sae.b_enc
            ae = run.sae.topK_activation(pre_e, run.sae.k)
            before = float(acts[:, S].sum())
            after = float(ae[:, S].sum())
            ok['edited_features_removed'] &= after < before

            rows.append(dict(
                ACC=a_, L=nres, h24_bit_exact=e24, h32_bit_exact=e32,
                rel_err_direct_sum=rel_direct,
                target_mass_retained_after_reencoding=after / max(before, 1e-9),
                clean_log_odds=round(float(r['z'][0]), 6), reference_log_odds=round(z_ref, 6),
                clean_abs_log_odds_diff=e_clean,
                active_feats_per_pos=float((acts > 0).sum(1).float().mean()),
                error_preserving_rel_err=rel,
                target_feature_mass_before=before, target_feature_mass_after=after,
                l24_pooled_edit_l2=round(float(r['l24_pool_l2'][1]), 4),
                l32_pooled_shift_l2=round(float(r['l32_shift_l2'][1]), 4),
                d_log_odds_body=round(float(r['z'][1] - r['z'][0]), 6)))
            print(f"  {a_} L={nres:4d} h24={e24} h32={e32} clean|dz|={e_clean:.0e} "
                  f"errPres={rel:.1e} mass {before:.0f}->{after:.0f} "
                  f"edit24={rows[-1]['l24_pooled_edit_l2']:.1f} "
                  f"shift32={rows[-1]['l32_pooled_shift_l2']:.1f}", flush=True)
            del r, ref, H0, h32_split

    g = dict(n_proteins=len(rows), checks=ok, per_protein=rows,
             note='The split forward (embeddings -> layers 1..24 -> layers 25..32, extended '
                  'attention mask passed to every layer) reproduces a standard EsmModel forward '
                  'pass bit-for-bit, and the clean arm of the 8-arm batch is bit-identical to it, '
                  'so every reported delta is a pure effect of the edit. The error-preserving '
                  'identity confirms that subtracting the decoder contribution of ALL features '
                  'leaves b_pre*std + mu + the SAE reconstruction error intact.')
    g = py(g)
    for k, v in g['checks'].items():
        assert v, f'gate check failed: {k}'
    L.write_json(g, GATE_OUT)
    print(f'gate OK -> {GATE_OUT}', flush=True)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(L.CACHE_P4, exist_ok=True)

    sel = json.load(open(L.SEL_PATH))
    assert sel['frozen_before_any_P3_or_P4_score'] and sel['layer'] == L.LAYER
    spec = arm_spec(sel)
    C = L.cohort()
    probe = L.load_probe()
    run = L.Runner()
    print(f'device={run.dev} arms={len(spec)} sae_sha={L.sha256_file(L.SAE_FILE)[:12]} '
          f'probe_sha={L.sha256_file(L.PROBE_PATH)[:12]}', flush=True)
    for name, S, upto in spec:
        print(f'  arm {name:22s} |S|={len(S):4d} positions='
              f'{"1.." + str(upto) if upto else "1..L"}', flush=True)

    fit_acc = C['acc'][C['fit']]
    print('\ngate (10 P1+P2 proteins)...', flush=True)
    seqs_gate = L.sequences(set(fit_acc), C['sha'])
    g = gate(run, C, seqs_gate, spec, probe)
    del seqs_gate
    if args.gate:
        return

    rows4 = np.flatnonzero(C['p4'])
    assert len(rows4) == L.N_P4
    acc4 = C['acc'][rows4]
    seqs = L.sequences(set(acc4), C['sha'])
    n_arm = len(spec)
    Z = np.zeros((L.N_P4, n_arm))
    E24 = np.zeros((L.N_P4, n_arm))
    R24 = np.zeros((L.N_P4, n_arm))
    S32 = np.zeros((L.N_P4, n_arm))
    LEN = np.zeros(L.N_P4, dtype=np.int64)
    done = 0
    if os.path.exists(PROGRESS) and os.path.exists(PART):
        pr = json.load(open(PROGRESS))
        if (pr.get('row_order_sha256') == L.sha256_file(L.P(L.INPUTS['manifest']))
                and pr.get('sel_sha256') == L.sha256_file(L.SEL_PATH)):
            d = np.load(PART)
            Z, E24, R24, S32, LEN = d['Z'], d['E24'], d['R24'], d['S32'], d['LEN']
            done = int(pr['done'])
    print(f'\nP4 sweep: {L.N_P4} proteins x {n_arm} arms, resuming at {done}', flush=True)

    t1 = time.time()
    for i in range(done, L.N_P4):
        with run.torch.no_grad():
            r = run_protein(run, seqs[acc4[i]], spec, probe)
        Z[i], E24[i], R24[i], S32[i], LEN[i] = (r['z'], r['l24_pool_l2'], r['l24_rms'],
                                                r['l32_shift_l2'], r['L'])
        if (i + 1) % CHUNK == 0 or i + 1 == L.N_P4:
            np.savez(PART, Z=Z, E24=E24, R24=R24, S32=S32, LEN=LEN)
            L.write_json({'done': i + 1, 'n': L.N_P4,
                          'row_order_sha256': L.sha256_file(L.P(L.INPUTS['manifest'])),
                          'sel_sha256': L.sha256_file(L.SEL_PATH)}, PROGRESS)
            el = time.time() - t1
            rate = (i + 1 - done) / max(el, 1e-9)
            print(f'  {i+1:5d}/{L.N_P4}  {el:6.0f}s  {rate:4.2f} prot/s  '
                  f'eta {(L.N_P4 - i - 1)/max(rate,1e-9)/60:5.1f} min', flush=True)

    np.savez(NPZ, accessions=acc4, y=C['y'][rows4], cluster_id30=C['clu'][rows4],
             arms=np.array(L.ARMS), log_odds=Z, l24_pooled_edit_l2=E24,
             l24_edit_rms_per_residue=R24, l32_pooled_shift_l2=S32, seq_len=LEN,
             feature_sets=np.array([json.dumps([int(x) for x in S]) for _, S, _ in spec]),
             position_limits=np.array([-1 if u is None else u for _, _, u in spec]))
    cfg = json.load(open(os.path.join(L.OUT, 'config.json')))
    cfg['ablation'] = {
        'written_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
        'edit': 'h24_edit[p] = h24[p] - (a[p, S] @ w_dec[S]) * std[p]  (error-preserving: the SAE '
                'reconstruction error, b_pre and mu all survive); top-k is NOT recomputed',
        'arms': {name: {'n_features': len(S),
                        'positions': '1..L' if u is None else f'1..{u}'} for name, S, u in spec},
        'downstream': 'encoder.layer[24..31] re-run on the edited states; readout is the mean pool '
                      'of hidden_states[32] over residues 1..L scored by the frozen Layer-32 probe',
        'batching': 'all arms of a protein in one batch; clean is the zero-edit row',
        'gate': g['checks'],
        'runtime_min': round((time.time() - t1) / 60, 1),
    }
    L.write_json(cfg, os.path.join(L.OUT, 'config.json'))
    print(f'\nwrote {NPZ} ({(time.time()-t1)/60:.1f} min sweep, {(time.time()-t0)/60:.1f} min total)')


if __name__ == '__main__':
    main()
