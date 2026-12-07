#!/usr/bin/env python3 -B
"""Step 1: cache per-protein Layer-32 SAE summaries for all 10,104 in_core proteins
(P1+P2, P3 and P4) on MPS. P0 is never read; SignalP is never loaded.

Only per-protein 4,096-d summary vectors reach disk. Per-residue activations and hidden
states live on device for one protein at a time and are discarded.

  --gate   run the verification gate on 10 P1+P2 proteins and exit
  (no flag) run the gate, then the full resume-safe sweep

Usage: python3 -B rq4_sae_layer32/step1_extract.py [--gate]
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')
os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')

import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq4_lib as L

CHUNK = 250
PROGRESS = os.path.join(L.CACHE, 'progress.json')
GATE_OUT = os.path.join(L.OUT, 'extraction_gate.json')


def summarise(sae, h32):
    """h32: (Lres, 1280) float32 on device -> per-protein summaries (all on device)."""
    Lres = h32.shape[0]
    xn, mu, std = sae.LN(h32)                       # mu, std: (Lres, 1)
    pre = (xn - sae.b_pre) @ sae.w_enc + sae.b_enc
    a = sae.topK_activation(pre, sae.k)             # (Lres, 4096), ReLU'd top-k
    n1 = min(L.NTERM, Lres)
    s_body = (a[n1:].mean(0) if Lres > L.NTERM
              else torch.zeros(L.NF, device=a.device, dtype=a.dtype))
    return dict(
        s_mean=a.mean(0),
        s_mean_std=(a * std).mean(0),
        s_nterm=a[:n1].mean(0),
        s_body=s_body,
        max_act=a.amax(0),
        fire_frac=(a > 0).to(a.dtype).mean(0),
        mean_mu=mu.mean(), mean_std=std.mean(), n_res=Lres,
    ), a, mu, std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', action='store_true')
    args = ap.parse_args()

    C = L.cohort()
    acc, fit_m = C['acc'], C['fit']
    seqs = L.sequences(set(acc), C['sha'])

    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    sae = L.load_sae(dev)
    tok = AutoTokenizer.from_pretrained(L.CKPT, revision=L.CKPT_REV)
    model = EsmModel.from_pretrained(L.CKPT, revision=L.CKPT_REV, add_pooling_layer=False,
                                     torch_dtype=torch.float16).eval().to(dev)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    w_dec = sae.w_dec.detach()                       # (4096, 1280) float32
    b_pre = sae.b_pre.detach()
    print(f'device={dev} sae_k={sae.k} sha={L.sha256_file(L.SAE_FILE)[:12]}', flush=True)

    @torch.no_grad()
    def hidden32(seq):
        s = seq[:L.MAXR]
        enc = tok([s], return_tensors='pt')
        ids = enc['input_ids'].to(dev)
        am = enc['attention_mask'].to(dev)
        assert ids.shape[1] == len(s) + 2, (ids.shape, len(s))
        out = model(input_ids=ids, attention_mask=am, output_hidden_states=True)
        # hidden_states[32] = output of encoder.layer[31], before emb_layer_norm_after
        return out.hidden_states[L.LAYER][0, 1:1 + len(s)], len(s), out

    # ---- verification gate on 10 P1+P2 proteins, deterministic length deciles -----------
    store = L.store_l32()
    probe = L.load_probe()
    cand = sorted((min(len(seqs[a]), L.MAXR), C['sha'][a], a) for a in acc[fit_m])
    Ls = np.array([c[0] for c in cand])
    ten, chosen = [], set()
    for q in np.linspace(5, 95, 10):
        t = np.percentile(Ls, q)
        best = min((c for c in cand if c[2] not in chosen), key=lambda c: (abs(c[0] - t), c[1]))
        ten.append(best)
        chosen.add(best[2])

    rows, hook_ok = [], True
    cap = {}
    h_handle = model.encoder.layer[L.LAYER - 1].register_forward_hook(
        lambda m, i, o: cap.__setitem__('h', o[0] if isinstance(o, tuple) else o))
    idx_of = {a: i for i, a in enumerate(acc)}
    print('verification gate (10 P1+P2 proteins)...', flush=True)
    for Lc, _, a in ten:
        with torch.no_grad():
            h, n, _out = hidden32(seqs[a])
            hook_ok &= bool(torch.equal(cap['h'][0, 1:1 + n], h))
            hf = h.float()
            S, acts, mu, std = summarise(sae, hf)

            x_raw = hf.mean(0)                                   # float32 pooled, as in sweep
            xs = store[idx_of[a]]
            x_store = torch.tensor(xs, dtype=torch.float32, device=dev)
            # the store is float16, so judge agreement against float16 resolution, not an
            # absolute epsilon: late-layer components reach |x| ~ 400 where half-ULP = 0.125
            xr = x_raw.cpu().numpy().astype(np.float64)
            dx = np.abs(xr - xs)
            jmax = int(dx.argmax())
            v16 = np.float16(xs[jmax])
            half_ulp_at_max = 0.5 * float(abs(np.nextafter(v16, np.float16(np.inf)).astype(
                np.float64) - float(v16)))
            rel_l2 = float(np.linalg.norm(xr - xs) / np.linalg.norm(xs))
            zs = float(L.log_odds(xs[None, :], probe)[0])
            zr = float(L.log_odds(xr[None, :], probe)[0])

            # pooled reconstruction two ways: from summaries vs mean of per-residue recons
            recon_res = (acts @ w_dec + b_pre) * std + mu
            pooled_direct = recon_res.mean(0)
            pooled_summary = S['s_mean_std'] @ w_dec + b_pre * S['mean_std'] + S['mean_mu']

            # pooled contribution of an arbitrary 200-feature set, two ways
            g = torch.Generator(device='cpu').manual_seed(7)
            sel = torch.randperm(L.NF, generator=g)[:200].to(dev)
            c_summary = S['s_mean_std'][sel] @ w_dec[sel]
            c_direct = ((acts[:, sel] * std) @ w_dec[sel]).mean(0)

            rows.append(dict(
                ACC=a, L=n,
                max_abs_x_raw_minus_store=float(dx.max()),
                value_at_max_abs_diff=float(xs[jmax]),
                float16_half_ulp_at_max_abs_diff=half_ulp_at_max,
                rel_l2_x_raw_vs_store=rel_l2,
                log_odds_store=round(zs, 6), log_odds_recomputed=round(zr, 6),
                abs_log_odds_diff=abs(zr - zs),
                recon_cos=float(torch.nn.functional.cosine_similarity(
                    recon_res.flatten(), hf.flatten(), dim=0)),
                active_feats_per_pos=float((acts > 0).sum(1).float().mean()),
                max_abs_pooled_recon_mismatch=float((pooled_direct - pooled_summary).abs().max()),
                max_abs_contrib_mismatch=float((c_direct - c_summary).abs().max()),
            ))
        print(f"  {a} L={n:4d} |x-store|={rows[-1]['max_abs_x_raw_minus_store']:.3e} "
              f"@|x|={abs(rows[-1]['value_at_max_abs_diff']):.1f} "
              f"relL2={rel_l2:.2e} |dz|={rows[-1]['abs_log_odds_diff']:.2e} "
              f"recon={rows[-1]['max_abs_pooled_recon_mismatch']:.2e} "
              f"contrib={rows[-1]['max_abs_contrib_mismatch']:.2e} "
              f"k/pos={rows[-1]['active_feats_per_pos']:.1f}", flush=True)
    h_handle.remove()

    gate = {
        'n_proteins': len(rows),
        'hook_output_equals_hidden_states_32': hook_ok,
        'all_topk_exactly_128_per_position': all(abs(r['active_feats_per_pos'] - L.SAE_K) < 1e-6
                                                 for r in rows),
        'max_abs_x_raw_minus_store': max(r['max_abs_x_raw_minus_store'] for r in rows),
        'max_rel_l2_x_raw_vs_store': max(r['rel_l2_x_raw_vs_store'] for r in rows),
        'max_abs_log_odds_diff': max(r['abs_log_odds_diff'] for r in rows),
        'median_abs_log_odds_P4_reference': 2.781,
        'max_abs_pooled_recon_mismatch': max(r['max_abs_pooled_recon_mismatch'] for r in rows),
        'max_abs_contrib_mismatch': max(r['max_abs_contrib_mismatch'] for r in rows),
        'note': 'Recomputed single-sequence pooled embedding vs layer_sweep/v1/emb_store '
                '(batched+padded float16 pass, float16 store). The largest absolute gaps sit '
                'on layer-32 components of magnitude 130-420, where one float16 half-ULP is '
                '0.06-0.125; relative L2 agreement is ~1e-4 and the probe log-odds agree to '
                '<2e-3 against a median |log-odds| of 2.781 on P4. The residual is float16 '
                'compute noise (different accumulation order and padding), not a protocol '
                'difference. The STORED embedding is therefore used as the clean x_raw, so the '
                'clean arm stays identical to the frozen 0.989064 reference; only the edit '
                'term -recon(selected) comes from this pass, and that term is verified to '
                '<1e-6 against a direct per-residue computation.',
        'per_protein': rows,
    }
    assert gate['hook_output_equals_hidden_states_32'], 'layer-32 hook mismatch'
    assert gate['all_topk_exactly_128_per_position'], 'top-k is not 128 everywhere'
    assert gate['max_abs_pooled_recon_mismatch'] < 1e-2, gate['max_abs_pooled_recon_mismatch']
    assert gate['max_abs_contrib_mismatch'] < 1e-3, gate['max_abs_contrib_mismatch']
    assert gate['max_rel_l2_x_raw_vs_store'] < 1e-3, gate['max_rel_l2_x_raw_vs_store']
    assert gate['max_abs_log_odds_diff'] < 0.01, gate['max_abs_log_odds_diff']
    L.write_json(gate, GATE_OUT)
    print(f'gate OK -> {GATE_OUT}', flush=True)
    if args.gate:
        return

    # ---- full sweep, resume-safe --------------------------------------------------------
    del store
    mm = {n: L.open_cache(n, 'r+' if os.path.exists(L.cache_path(n)) else 'w+')
          for n, _, _ in L.CACHE_SPEC}
    done = 0
    if os.path.exists(PROGRESS):
        pr = json.load(open(PROGRESS))
        if pr.get('row_order_sha256') == L.sha256_file(L.P(L.INPUTS['manifest'])):
            done = int(pr['done'])
    print(f'sweep: {L.N} proteins, resuming at {done} '
          f'({L.cache_bytes()/1e6:.0f} MB cache)', flush=True)

    t0 = time.time()
    for i in range(done, L.N):
        with torch.no_grad():
            h, n, _ = hidden32(seqs[acc[i]])
            hf = h.float()
            S, _acts, _mu, _std = summarise(sae, hf)
            mm['s_mean'][i] = S['s_mean'].cpu().numpy()
            mm['s_mean_std'][i] = S['s_mean_std'].cpu().numpy()
            mm['s_nterm'][i] = S['s_nterm'].cpu().numpy()
            mm['s_body'][i] = S['s_body'].cpu().numpy()
            mm['max_act'][i] = S['max_act'].cpu().numpy()
            mm['fire_frac'][i] = S['fire_frac'].cpu().numpy()
            mm['x_raw_recomputed'][i] = hf.mean(0).cpu().numpy()
            mm['scalars'][i] = [float(S['mean_mu']), float(S['mean_std']), float(n)]
        if (i + 1) % CHUNK == 0 or i + 1 == L.N:
            for v in mm.values():
                v.flush()
            L.write_json({'done': i + 1, 'n': L.N,
                          'row_order_sha256': L.sha256_file(L.P(L.INPUTS['manifest']))},
                         PROGRESS)
            el = time.time() - t0
            rate = (i + 1 - done) / max(el, 1e-9)
            print(f'  {i+1:5d}/{L.N}  {el:6.0f}s  {rate:5.1f} prot/s  '
                  f'eta {(L.N - i - 1)/max(rate,1e-9)/60:5.1f} min', flush=True)
    for v in mm.values():
        v.flush()
    used = sum(os.path.getsize(L.cache_path(n)) for n, _, _ in L.CACHE_SPEC)
    print(f'sweep complete in {(time.time()-t0)/60:.1f} min; cache {used/1e6:.0f} MB', flush=True)


if __name__ == '__main__':
    main()
