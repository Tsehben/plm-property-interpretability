#!/usr/bin/env python3
"""Build reports/deeploc_parity_report.pdf (parity-aligned RQ1 + RQ3 + RQ4, DeepLoc EX vs CY).

Read-only on saved outputs: rq1_mean_pool_cv/, rq3_family_parity/, rq1_mean_pool/ (C=1 reference),
rq4_sae_layer32/ (Stage 1 pooled SAE ablations + follow-up) and rq4_sae_layer24/ (Stage 2 mid-network
causal ablations). No model is refit, no inference is run, P0 is never read and SignalP 6.0 is never
loaded. Every number, count and interval in the PDF is pulled from those files at build time; the single
derived value (UniProt equal-family AUROC of the C=1 probe) is recomputed from saved rq1_mean_pool
log-odds with an estimator that is first checked to reproduce the saved tuned-C value exactly.

Usage:  python3 reports/build_parity_report.py [--keep-build DIR]
Needs:  numpy, pandas, matplotlib, pypdf, and pdflatex (TeX Live) on PATH.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.dont_write_bytecode = True
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PDF = os.path.join(REPO, 'reports', 'deeploc_parity_report.pdf')
OLD_PDF = os.path.join(REPO, 'reports', 'deeploc_rq1_rq3_parity_report.pdf')
SRC = {
    'rq1cv_summary': 'rq1_mean_pool_cv/p4_summary.json',
    'rq1cv_selection': 'rq1_mean_pool_cv/layer_selection.json',
    'rq1cv_probe': 'rq1_mean_pool_cv/probe_config.json',
    'rq1cv_sweep': 'rq1_mean_pool_cv/p3_layer_sweep.tsv',
    'rq1_sweep': 'rq1_mean_pool/p3_layer_sweep.tsv',
    'rq1_probe': 'rq1_mean_pool/probe_mean_L32_config.json',
    'rq1_scores': 'rq1_mean_pool/p4_log_odds_all_arms.npz',
    'rq3_config': 'rq3_family_parity/config.json',
    'rq3_summary': 'rq3_family_parity/rq3_parity_summary.json',
    'rq3_table': 'rq3_family_parity/rq3_parity_table.tsv',
    'rq3_p4': 'rq3_family_parity/p4_parity_table.tsv',
    'rq4a_summary': 'rq4_sae_layer32/rq4_l32_summary.json',
    'rq4a_followup': 'rq4_sae_layer32/rq4_l32_followup.json',
    'rq4a_sel': 'rq4_sae_layer32/selected_features.json',
    'rq4b_summary': 'rq4_sae_layer24/rq4_l24_summary.json',
    'rq4b_sel': 'rq4_sae_layer24/selected_features_l24.json',
}
P = lambda rel: os.path.join(REPO, rel)

# ---------------------------------------------------------------- load (read-only)
def sha(rel):
    h = hashlib.sha256()
    with open(P(rel), 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''): h.update(c)
    return h.hexdigest()

J = lambda k: json.load(open(P(SRC[k])))
S1, SEL, PRB, PRB1, CFG, S3 = J('rq1cv_summary'), J('rq1cv_selection'), J('rq1cv_probe'), J('rq1_probe'), J('rq3_config'), J('rq3_summary')
SW = pd.read_csv(P(SRC['rq1cv_sweep']), sep='\t')
SW1 = pd.read_csv(P(SRC['rq1_sweep']), sep='\t')
T = pd.read_csv(P(SRC['rq3_table']), sep='\t', dtype={'n_ex': str, 'n_cy': str, 'n_pairs': str, 'n_families': str, 'n_clusters': str})
P4 = pd.read_csv(P(SRC['rq3_p4']), sep='\t')
Z1 = np.load(P(SRC['rq1_scores']))
ARM = S1['arms']; CMP = {c['comparison']: c for c in S1['comparisons']}
assert S1['bootstrap']['n_undefined'] == 0 and 'reproduced exactly' in S3['reproduction_check']
assert len(P4) == S1['P4']['n'] and P4.cluster_id.nunique() == S1['P4']['n_clusters_id30']

# ---------------------------------------------------------------- RQ4 (read-only)
Q1, QF, QSEL = J('rq4a_summary'), J('rq4a_followup'), J('rq4a_sel')
Q2, QSEL2 = J('rq4b_summary'), J('rq4b_sel')
NPRIM = QF['check2_edit_norm_alignment_P4']['body_ex_cy']['set_size']
A24 = {a['arm']: a for a in Q2['arms']}
CON24 = {c['contrast']: c for c in Q2['contrasts']}
UNI = {k: QF['check1_joint_ablation'][k] for k in ('P4/raw', 'P3/raw', 'P4/recon')}
CHK2 = QF['check2_edit_norm_alignment_P4']
KUNION = QF['union']['K']


def q1(crit, split='P4', mode='raw', N=NPRIM):
    m = [x for x in Q1['rows'] if x['criterion'] == crit and x['split'] == split and x['mode'] == mode and x['N'] == N]
    assert len(m) == 1, (crit, split, mode, N, len(m))
    return m[0]


# both RQ4 stages must be reading out through the same frozen layer-32 probe as RQ1 Table 1,
# and scoring the same P4 cohort and the same within-family pair set as RQ3
CLEAN32 = Q1['probe']['P4_auroc_clean_raw']
assert abs(CLEAN32 - ARM['esm_cv_L32']['auroc']['value']) < 1e-6, 'RQ4 clean arm is not the RQ1 L32 probe'
assert Q2['clean_auroc_runner'] == CLEAN32, 'Stage 2 runner clean != Stage 1 clean'
assert Q2['readout_layer'] == Q1['probe']['layer'] == 32 and Q2['edit_layer'] == 24
assert Q1['splits']['P4']['n'] == Q2['split']['n'] == S1['P4']['n']
assert Q1['splits']['P4']['clusters_id30'] == Q2['split']['clusters_id30'] == S1['P4']['n_clusters_id30']
for _k, _v in (('mixed_families', 'n_mixed_families_P4'), ('within_family_pairs', 'n_unique_pairs_P4')):
    assert Q1['splits']['P4'][_k] == Q2['split'][_k] == CFG['label_derived_facts']['pfam_any'][_v]
assert QSEL['frozen_before_any_P3_or_P4_score'] and QSEL2['frozen_before_any_P3_or_P4_score']
assert KUNION == len(set(QSEL['criteria']['body_ex_cy']['top'][str(NPRIM)])
                      | set(QSEL['criteria']['nterm_ex_cy']['top'][str(NPRIM)]))
assert Q1['bootstrap']['B'] == Q2['bootstrap']['B'] == S1['bootstrap']['B']
assert Q1['bootstrap']['seed'] == Q2['bootstrap']['seed'] == S1['bootstrap']['seed']


def r(scheme, stratum, score):
    m = T[(T.scheme == scheme) & (T.stratum == stratum) & (T.score == score)]
    assert len(m) == 1, (scheme, stratum, score, len(m))
    return m.iloc[0]


def stratum_like(scheme, prefix):
    hits = sorted({s for s in T[T.scheme == scheme].stratum if s.startswith(prefix)})
    return hits


LLO = {s: stratum_like(s, 'b3_leave_largest_out(')[0].split(':')[0] for s in ('pfam_any', 'uniprot_family')}
B4 = {s: stratum_like(s, 'b4_')[0].split(':')[0] for s in ('pfam_any', 'uniprot_family')}

# ---------------------------------------------------------------- derived value: UniProt macro at C=1
def macro_point(score, y, fam):
    vals = []
    for f in sorted(set(fam[pd.notna(fam)])):
        ix = np.flatnonzero(fam == f); ex, cy = score[ix][y[ix] == 1], score[ix][y[ix] == 0]
        if len(ex) and len(cy):
            vals.append((ex[:, None] > cy[None, :]).mean() + 0.5 * (ex[:, None] == cy[None, :]).mean())
    return float(np.mean(vals)), len(vals)


fam_u = P4.uniprot_family.values.astype(object); y4 = P4.label.values.astype(int)
mac_tuned, nf_u = macro_point(P4.log_odds.values, y4, fam_u)
saved_mac = r('uniprot_family', 'b2_macro_within', 'esm')
assert abs(mac_tuned - saved_mac.value) < 5e-7 and nf_u == int(saved_mac.n_families), 'macro estimator mismatch'
pos = {a: i for i, a in enumerate(Z1['acc'])}
ix1 = np.array([pos[a] for a in P4.protein_id])
assert (Z1['y'][ix1] == y4).all()
MAC_C1, _ = macro_point(Z1['mean_L32'][ix1].astype(float), y4, fam_u)

# ---------------------------------------------------------------- formatting
def num(x, d=3):
    s = f'{abs(x):.{d}f}'
    return (r'\mn{}' if x < 0 and float(s) != 0 else '') + s


def sg(x, d=3):
    s = f'{abs(x):.{d}f}'
    return s if float(s) == 0 else (r'\mn{}' if x < 0 else r'\pl{}') + s


def ci(lo, hi, d=3, signed=False):
    f = sg if signed else num
    return r'\ci{' + f'{f(lo, d)}, {f(hi, d)}' + '}'


def vci(row, d=3, signed=False):
    return (sg if signed else num)(row.value, d) + ' ' + ci(row.ci_lo, row.ci_hi, d, signed)


def plain(x, d=3, signed=False):  # plain-text variant for figure labels
    s = f'{abs(x):.{d}f}'
    if float(s) == 0: return s
    return ('\u2212' if x < 0 else ('+' if signed else '')) + s


def fmtC(c):
    e = np.log10(c)
    return f'$10^{{{int(round(e))}}}$' if c < 0.01 and abs(e - round(e)) < 1e-9 else f'{c:g}'


def thou(n): return f'{int(n):,}'


def resolved(lo, hi): return (lo > 0) or (hi < 0)


DAG = r'\textsuperscript{\dag}'
PH = r'\phantom{\dag}'


def mark(lo, hi): return DAG if resolved(lo, hi) else PH

# ---------------------------------------------------------------- numbers used in prose
fac = CFG['label_derived_facts']; FP, FU = fac['pfam_any'], fac['uniprot_family']
L, Csel = SEL['selected_layer'], SEL['selected_C']
grid = [float(x) for x in re.search(r'grid \[([^\]]+)\]', PRB['C_selection']).group(1).split(',')]
nfold = int(re.search(r'(\d+)-fold', PRB['C_selection']).group(1))
cap = int(re.search(r'min\(len(?:\(seq\))?, (\d+)\)', PRB['esm_probe']['feature']).group(1))
B, SEED = S1['bootstrap']['B'], S1['bootstrap']['seed']
NCL, NP4, NEX, NCY = S1['P4']['n_clusters_id30'], S1['P4']['n'], S1['P4']['n_extracellular'], S1['P4']['n_cytoplasm']
C41 = float(re.search(r'C=([\d.eE+-]+)', ARM['comp41']['description']).group(1))
nlayers = len(SW)

hp = {k: r('pfam_any', f'b1_headline:{k}', 'esm') for k in ('matched', 'within', 'matched_minus_within')}
hp_prior = r('pfam_any', 'b1_headline:matched_minus_within', 'prior')
allp = r('pfam_any', 'a_all_P4', 'esm')
nov = {c: r('pfam_any', f'c_P123:{c}', 'esm') for c in ('seen_only', 'unseen_only', 'mixed', 'unannotated')}
su = {s: r('pfam_any', 'c_P123:seen_only_minus_unseen_only', f'contrast_{s}') for s in ('esm', 'comp21', 'comp41', 'prior')}
su12 = r('pfam_any', 'c_P12:seen_only_minus_unseen_only', 'contrast_esm')
w21, w41 = r('pfam_any', 'b1_headline:within', 'comp21'), r('pfam_any', 'b1_headline:within', 'comp41')
c2141 = CMP['comp21_minus_comp41']
dC1 = CMP['esm_cv_minus_esm_C1_L32']; d41 = CMP['esm_cv_minus_comp41']
macro_def = re.search(r'([\d.]+) of (\d+)', r('pfam_any', 'b2_macro_within', 'esm').note).groups()
macro_def_u = re.search(r'([\d.]+) of (\d+)', saved_mac.note).groups()

# ---------------------------------------------------------------- figures
INK, MUTED, GRID = '#222222', '#666666', '#E3E3E3'
COL = {'esm': '#0072B2', 'esm_c1': '#56B4E9', 'comp21': '#D55E00', 'comp41': '#009E73', 'prior': '#CC79A7'}
MRK = {'esm': 'o', 'esm_c1': 'o', 'comp21': 's', 'comp41': 'D', 'prior': '^'}
LAB = {'esm': f'ESM-2 L{L} (tuned C)', 'comp21': '21-feature comp.', 'comp41': '41-feature comp.', 'prior': 'Family prior (P1+P2)'}
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 9,
    'axes.labelsize': 8.5, 'xtick.labelsize': 7.8, 'ytick.labelsize': 7.8, 'legend.fontsize': 7.6,
    'axes.edgecolor': '#9A9A9A', 'axes.linewidth': 0.6, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.labelcolor': INK, 'text.color': INK, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.6, 'axes.axisbelow': True, 'savefig.dpi': 300, 'pdf.fonttype': 42})


def panel(ax, letter):
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight='bold', ha='right', va='bottom')


def fig1(path):
    fig = plt.figure(figsize=(6.6, 2.75))
    outer = GridSpec(1, 2, width_ratios=[1.15, 1.25], wspace=0.5, left=0.075, right=0.985, top=0.86, bottom=0.17)
    inner = outer[1].subgridspec(1, 2, wspace=0.1)
    ax = fig.add_subplot(outer[0])
    ax.plot(SW1.layer, SW1.auroc_P3, color=COL['esm_c1'], lw=1.3, ls=(0, (3, 2)), marker='o', ms=2.6, label='C = 1 (original recipe)')
    ax.plot(SW.layer, SW.auroc_P3, color=COL['esm'], lw=1.6, marker='o', ms=3.0, label='grouped-CV C (per layer)')
    sel = SW[SW.layer == L].iloc[0]
    ax.scatter([L], [sel.auroc_P3], s=70, facecolor='none', edgecolor=INK, lw=1.0, zorder=5)
    ax.annotate(f'L{L}, C = 1e\u22124\nP3 AUROC {sel.auroc_P3:.4f}', xy=(L, sel.auroc_P3), xytext=(28, 0.9585),
                fontsize=7.2, color=INK, ha='center', va='top', arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
    l26 = SW[SW.layer == 26].iloc[0]
    ax.scatter([26], [l26.auroc_P3], s=34, facecolor='white', edgecolor=INK, lw=0.9, zorder=5)
    ax.annotate(f'L26 (earlier concat peak)\nP3 AUROC {l26.auroc_P3:.4f}', xy=(26, l26.auroc_P3), xytext=(12.5, 0.9675),
                fontsize=7.2, color=INK, ha='center', va='top', arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6))
    ax.set_xlim(0, nlayers + 1); ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 33])
    ax.set_xlabel('ESM-2 layer (mean pool, 1,280-d)'); ax.set_ylabel('P3 AUROC')
    ax.legend(loc='lower right', frameon=False, handlelength=2.4)
    ax.set_title(f'P3 sweep, {nlayers} layers', loc='left', color=INK); panel(ax, 'a')

    arms = [('esm_cv', 'esm', f'ESM-2 L{L}, tuned C'), ('esm_C1_L32', 'esm_c1', 'ESM-2 L32, C = 1'),
            ('comp41', 'comp41', '41-feature comp.'), ('comp21', 'comp21', '21-feature comp.')]
    yy = np.arange(len(arms))[::-1]
    a1 = fig.add_subplot(inner[0]); a2 = fig.add_subplot(inner[1], sharey=a1)
    for (k, c, _), yv in zip(arms, yy):
        for a, met in ((a1, 'auroc'), (a2, 'log_loss')):
            m = ARM[k][met]
            a.plot(m['ci95'], [yv, yv], color=COL[c], lw=1.8, solid_capstyle='round')
            a.scatter([m['value']], [yv], s=26, color=COL[c], marker=MRK[c], edgecolor='white', lw=0.8, zorder=4)
    a1.set_yticks(yy); a1.set_yticklabels([t for *_, t in arms]); a1.tick_params(axis='y', length=0, colors=INK)
    plt.setp(a2.get_yticklabels(), visible=False); a2.tick_params(axis='y', length=0)
    a1.set_xlabel('AUROC (higher better)'); a2.set_xlabel('Log-loss (lower better)')
    a1.set_ylim(-0.6, len(arms) - 0.4); a1.grid(axis='y', visible=False); a2.grid(axis='y', visible=False)
    a1.set_xlim(0.78, 1.0); a2.set_xlim(0.1, 0.45); a1.set_xticks([0.8, 0.9, 1.0]); a2.set_xticks([0.2, 0.3, 0.4])
    a1.set_title('P4, 95% CIs', loc='left', color=INK); panel(a1, 'b')
    fig.savefig(path); plt.close(fig)


def fig2(path):
    fig = plt.figure(figsize=(6.6, 2.65))
    gs = GridSpec(1, 2, width_ratios=[1.55, 1], wspace=0.55, left=0.075, right=0.985, top=0.86, bottom=0.17)
    ax = fig.add_subplot(gs[0]); bx = fig.add_subplot(gs[1])
    scores = ['esm', 'comp41', 'comp21', 'prior']; off = dict(zip(scores, (-0.105, -0.035, 0.035, 0.105)))
    for s in scores:
        rows = [r('pfam_any', 'a_all_P4', s), r('pfam_any', 'b1_headline:matched', s), r('pfam_any', 'b1_headline:within', s)]
        x = np.arange(3) + off[s]; v = [q.value for q in rows]
        ax.plot(x[:2], v[:2], color=COL[s], lw=0.9, ls=(0, (2, 2)), alpha=0.8)
        ax.plot(x[1:], v[1:], color=COL[s], lw=1.8)
        for xi, q in zip(x, rows):
            ax.plot([xi, xi], [q.ci_lo, q.ci_hi], color=COL[s], lw=1.1, alpha=0.55, solid_capstyle='round')
        ax.scatter(x, v, s=24, color=COL[s], marker=MRK[s], edgecolor='white', lw=0.7, zorder=4, label=LAB[s])
    ax.axvspan(0.6, 2.4, color='#F2F2F2', zorder=0, lw=0)
    ax.set_xticks(range(3)); ax.set_xticklabels([f'All P4\n({thou(NP4)} proteins)', f'Matched\n({FP["n_eligible_proteins"]} eligible)',
                                                 f'Within-family\n({FP["n_unique_pairs_P4"]} pairs)'])
    ax.tick_params(axis='x', length=0, colors=INK); ax.set_xlim(-0.35, 2.35); ax.set_ylim(0.4, 1.0)
    ax.set_ylabel('AUROC'); ax.grid(axis='x', visible=False)
    ax.legend(loc='lower left', frameon=False, ncol=1, handletextpad=0.3, borderaxespad=0.3, labelspacing=0.3)
    ax.set_title('Share-any-Pfam: All P4 \u2192 Matched \u2192 Within', loc='left', color=INK); panel(ax, 'a')
    yy = np.arange(len(scores))[::-1]
    for s, yv in zip(scores, yy):
        q = r('pfam_any', 'b1_headline:matched_minus_within', s)
        bx.plot([q.ci_lo, q.ci_hi], [yv, yv], color=COL[s], lw=1.8, solid_capstyle='round')
        bx.scatter([q.value], [yv], s=28, color=COL[s], marker=MRK[s], edgecolor='white', lw=0.8, zorder=4)
        bx.text(0.5, yv, f'{plain(q.value, signed=True)}', fontsize=7.6, color=INK, ha='right', va='center')
    bx.axvline(0, color='#8C8C8C', lw=0.8, zorder=1)
    bx.set_yticks(yy); bx.set_yticklabels([LAB[s].replace(' (tuned C)', '') for s in scores]); bx.tick_params(axis='y', length=0, colors=INK)
    bx.set_ylim(-0.6, len(scores) - 0.4); bx.set_xlim(-0.3, 0.52); bx.grid(axis='y', visible=False)
    bx.set_xlabel('Matched \u2212 Within AUROC (95% CI)')
    bx.set_title('Family effect (headline)', loc='left', color=INK); panel(bx, 'b')
    fig.savefig(path); plt.close(fig)


def fig3(path):
    fig, ax = plt.subplots(figsize=(6.6, 1.95))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.21)
    cats = ['seen_only', 'unseen_only', 'mixed', 'unannotated']; scores = ['esm', 'comp21', 'prior']
    off = dict(zip(scores, (-0.16, 0.0, 0.16)))
    for s in scores:
        for i, c in enumerate(cats):
            q = r('pfam_any', f'c_P123:{c}', s); x = i + off[s]
            ax.plot([x, x], [q.ci_lo, q.ci_hi], color=COL[s], lw=1.8, solid_capstyle='round')
            ax.scatter([x], [q.value], s=28, color=COL[s], marker=MRK[s], edgecolor='white', lw=0.8, zorder=4,
                       label=LAB[s] if i == 0 else None)
    ax.axhline(0.5, color='#8C8C8C', lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(-0.45, 0.505, 'chance', fontsize=7.2, color=MUTED, ha='left', va='bottom')
    labs = []
    for c in cats:
        q = r('pfam_any', f'c_P123:{c}', 'esm'); labs.append(f'{c}\n{q.n_ex} EX / {q.n_cy} CY')
    ax.set_xticks(range(4)); ax.set_xticklabels(labs); ax.tick_params(axis='x', length=0, colors=INK)
    ax.set_xlim(-0.5, 3.5); ax.set_ylim(0.45, 1.02); ax.set_ylabel('P4 AUROC'); ax.grid(axis='x', visible=False)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.6, markerscale=1.3)
    fig.savefig(path); plt.close(fig)


def fig4(path):
    """Delta AUROC with 95% cluster-bootstrap CIs: Stage 1 (L32 pooled) and Stage 2 (L24 causal).

    Panel b is drawn on a broken x-axis: nterm_ex_cy at 1..L sits near -0.10, two orders of
    magnitude from every controlled arm, and squeezing them onto one scale would hide the
    arms the figure exists to compare.
    """
    ACT, UNC, NUL = COL['esm'], COL['comp21'], '#8C8C8C'
    fig = plt.figure(figsize=(6.6, 2.30))
    outer = GridSpec(1, 2, width_ratios=[1.0, 1.12], wspace=0.70, left=0.175, right=0.988, top=0.86, bottom=0.21)
    inner = outer[1].subgridspec(1, 2, width_ratios=[0.38, 1.0], wspace=0.07)

    def bars(ax, rows, xlim, ticks, show_y=True, nrow=None):
        n = nrow or len(rows)
        yy = np.arange(n)[::-1]
        for (lab, v, lo, hi, c), yv in zip(rows, yy):
            ax.plot([lo, hi], [yv, yv], color=c, lw=1.8, solid_capstyle='round', zorder=3)
            ax.scatter([v], [yv], s=26, color=c, marker='o', edgecolor='white', lw=0.8, zorder=4)
        ax.axvline(0, color='#8C8C8C', lw=0.8, zorder=1)
        ax.set_yticks(yy)
        # NB: no sharey between the broken halves -- shared axes also share the tick formatter,
        # so blanking the right half's labels would blank the left half's too.
        ax.set_yticklabels([r[0] for r in rows] if show_y else [''] * n)
        ax.tick_params(axis='y', length=0, colors=INK)
        ax.set_ylim(-0.6, n - 0.4); ax.set_xlim(*xlim); ax.set_xticks(ticks)
        ax.grid(axis='y', visible=False)
        return yy

    # ---- panel a: Stage 1, layer-32 pooled, N = 200, raw
    rows_a = []
    for k, lab in (('body_ex_cy', 'body_ex_cy'), ('nterm_ex_cy', 'nterm_ex_cy'),
                   ('within_family', 'within_family'), ('family_auroc', 'family_auroc')):
        x = q1(k)
        lo, hi = x['ci_d_auroc_vs_clean']
        rows_a.append((lab, x['d_auroc_vs_clean'], lo, hi, ACT if resolved(lo, hi) else NUL))
    u = UNI['P4/raw']; ulo, uhi = u['ci_d_auroc_union']
    rows_a.append((f'body $\\cup$ nterm (K={KUNION})', u['d_auroc_union'], ulo, uhi, ACT))
    ax = fig.add_subplot(outer[0])
    bars(ax, rows_a, (-0.040, 0.004), [-0.03, -0.02, -0.01, 0.0])
    ax.set_xlabel('$\\Delta$ AUROC vs clean')
    ax.set_title('a   Stage 1: layer-32 pooled edit', loc='left', color=INK, fontsize=8.6, fontweight='bold')

    # ---- panel b: Stage 2, layer-24 causal edit, broken x-axis
    rows_b = []
    for arm, lab, col in (('body_ex_cy_all', 'body_ex_cy (1..L)', ACT),
                          ('nterm_ex_cy_pos1_30', 'nterm_ex_cy (1..30)', ACT),
                          ('nterm_ex_cy_all', 'nterm_ex_cy (1..L)', UNC),
                          ('family_auroc_all', 'family_auroc (1..L)', NUL),
                          ('matched_ctrl_1', 'matched_ctrl_1', NUL),
                          ('matched_ctrl_2', 'matched_ctrl_2', NUL),
                          ('matched_ctrl_3', 'matched_ctrl_3', NUL)):
        a = A24[arm]; lo, hi = a['ci_d_auroc_vs_clean']
        rows_b.append((lab, a['d_auroc_vs_clean'], lo, hi, col))
    bl = fig.add_subplot(inner[0]); br = fig.add_subplot(inner[1])
    # each half keeps every row slot and blanks the values that belong to the other half, so the
    # two axes stay aligned row-for-row with the shared y labels on the left
    def half(keep):
        return [r if keep(r[1]) else (r[0], np.nan, np.nan, np.nan, r[4]) for r in rows_b]
    bars(bl, half(lambda v: v < -0.05), (-0.132, -0.068), [-0.10])
    bars(br, half(lambda v: v > -0.05), (-0.0115, 0.0030), [-0.01, -0.005, 0.0], show_y=False)
    bl.spines['right'].set_visible(False)
    br.spines['left'].set_visible(True); br.spines['left'].set_linestyle((0, (2, 2)))
    br.spines['left'].set_color('#B8B8B8')
    for ax_, xa in ((bl, 1.0), (br, 0.0)):   # diagonal break marks
        ax_.plot([xa - 0.035, xa + 0.035], [-0.013, 0.013], transform=ax_.transAxes, color='#8C8C8C',
                 lw=0.9, clip_on=False, zorder=7)
    br.set_xlabel('$\\Delta$ AUROC vs clean')
    bl.set_title('b   Stage 2: layer-24 causal edit', loc='left', color=INK, fontsize=8.6, fontweight='bold')
    fig.savefig(path); plt.close(fig)


# ---------------------------------------------------------------- LaTeX
def tex_escape(s):
    return s.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def build_tex():
    ex = []
    e = ex.append
    # ---------- RQ1 table
    arm_rows = [('esm_cv', f'ESM-2 L{L}, tuned', fmtC(Csel)),
                ('esm_C1_L32', 'ESM-2 L32, original', fmtC(PRB1['classifier']['C'])),
                ('comp21', '21-feature comp.\\ + ln length', fmtC(PRB['comp21_probe']['C'])),
                ('comp41', '41-feature comp.\\ + first-30', fmtC(C41))]
    rq1_rows = '\n'.join(
        f"{lab} & {C} & {num(ARM[k]['auroc']['value'], 4)} {ci(*ARM[k]['auroc']['ci95'], 4)} & "
        f"{num(ARM[k]['error_rate']['value'], 4)} & {num(ARM[k]['log_loss']['value'], 4)} {ci(*ARM[k]['log_loss']['ci95'], 4)} & "
        f"{ARM[k]['max_abs_log_odds']:.1f} \\\\" for k, lab, C in arm_rows)
    cmp_rows = [('esm_cv_minus_comp21', f'ESM-2 L{L} tuned $-$ 21-feature'), ('esm_cv_minus_comp41', f'ESM-2 L{L} tuned $-$ 41-feature'),
                ('esm_cv_minus_esm_C1_L32', f'ESM-2 L{L} tuned $-$ ESM-2 L32 C\\,=\\,1'),
                ('esm_C1_L32_minus_comp41', 'ESM-2 L32 C\\,=\\,1 $-$ 41-feature'), ('comp21_minus_comp41', '21-feature $-$ 41-feature')]

    def dcell(d, dd=4):
        return sg(d['delta'], dd) + ' ' + ci(*d['ci95'], dd, True) + (DAG if d['ci95_excludes_zero'] else r'\phantom{\dag}')
    cmp_tex = '\n'.join(f"{lab} & {dcell(CMP[k]['auroc'])} & {dcell(CMP[k]['log_loss'])} \\\\" for k, lab in cmp_rows)
    l32t = ARM['esm_cv_L32']

    # ---------- RQ3 primary
    def hrow(lab, s):
        a = r('pfam_any', 'a_all_P4', s); m = r('pfam_any', 'b1_headline:matched', s)
        w = r('pfam_any', 'b1_headline:within', s); mw = r('pfam_any', 'b1_headline:matched_minus_within', s)
        signed = s.startswith('delta')
        mwcell = vci(mw, signed=True) + (DAG if resolved(mw.ci_lo, mw.ci_hi) else r'\phantom{\dag}')
        cells = [vci(a, signed=signed), vci(m, signed=signed), vci(w, signed=signed)]
        cells = [c + (DAG if signed and resolved(q.ci_lo, q.ci_hi) else (r'\phantom{\dag}' if signed else '')) for c, q in zip(cells, (a, m, w))]
        return f"{lab} & " + ' & '.join(cells) + f" & {mwcell} \\\\"
    rq3_rows = '\n'.join([hrow(f'ESM-2 L{L} (tuned)', 'esm'), hrow('21-feature comp.', 'comp21'), hrow('41-feature comp.', 'comp41'),
                          hrow('Family prior', 'prior'), r'\midrule', hrow('ESM-2 $-$ 21-feature', 'delta_esm_minus_comp21'),
                          hrow('ESM-2 $-$ 41-feature', 'delta_esm_minus_comp41'), hrow('ESM-2 $-$ prior', 'delta_esm_minus_prior')])
    llo = LLO['pfam_any']; llo_fam = re.search(r'\((.+)\)', llo).group(1)
    lm = {k: r('pfam_any', f'{llo}:{k}', 'esm') for k in ('matched', 'within', 'matched_minus_within')}
    lpr = r('pfam_any', f'{llo}:matched_minus_within', 'prior')
    mac = {s: r('pfam_any', 'b2_macro_within', s) for s in ('esm', 'comp21', 'comp41', 'delta_esm_minus_comp21', 'delta_esm_minus_comp41')}

    # ---------- novelty
    def nrow(c):
        q = {s: r('pfam_any', f'c_P123:{c}', s) for s in ('esm', 'comp21', 'comp41', 'prior', 'delta_esm_minus_comp21')}
        d = q['delta_esm_minus_comp21']
        return (f"\\texttt{{{tex_escape(c)}}} & {q['esm'].n_ex} / {q['esm'].n_cy} & {q['esm'].n_clusters} & {vci(q['esm'])} & "
                f"{num(q['comp21'].value)} & {num(q['comp41'].value)} & {num(q['prior'].value)} & "
                f"{num(q['esm'].log_loss)} / {num(q['comp21'].log_loss)} & {vci(d, signed=True)}{mark(d.ci_lo, d.ci_hi)} \\\\")
    nov_rows = '\n'.join(nrow(c) for c in ('seen_only', 'unseen_only', 'mixed', 'unannotated'))
    su_row = (r"\multicolumn{3}{@{}l}{\texttt{seen\_only} $-$ \texttt{unseen\_only} (paired)} & "
              f"{vci(su['esm'], signed=True)} & {sg(su['comp21'].value)} & {sg(su['comp41'].value)} & {sg(su['prior'].value)}{DAG} & & \\\\")
    dll = [r('pfam_any', f'c_P123:{c}', 'delta_esm_minus_comp21').log_loss for c in ('seen_only', 'unseen_only', 'mixed', 'unannotated')]
    dll_hi = [r('pfam_any', f'c_P123:{c}', 'delta_esm_minus_comp21').log_loss_hi for c in ('seen_only', 'unseen_only', 'mixed', 'unannotated')]
    n12 = fac['pfam_any']['novelty_P12_counts']; n123 = fac['pfam_any']['novelty_P123_counts']

    # ---------- UniProt block
    def urow(lab, s, has_macro=True):
        m = r('uniprot_family', 'b1_headline:matched', s); w = r('uniprot_family', 'b1_headline:within', s)
        mw = r('uniprot_family', 'b1_headline:matched_minus_within', s)
        mc = vci(r('uniprot_family', 'b2_macro_within', s)) if has_macro else '---'
        return f"{lab} & {num(m.value)} & {vci(w)} & {vci(mw, signed=True)}{mark(mw.ci_lo, mw.ci_hi)} & {mc} \\\\"
    uni_rows = '\n'.join([urow(f'ESM-2 L{L} (tuned)', 'esm'), urow('21-feature comp.', 'comp21'), urow('41-feature comp.', 'comp41'),
                          urow('Family prior (P1+P2)', 'prior', False)])
    ullo = LLO['uniprot_family']
    ul = {k: r('uniprot_family', f'{ullo}:{k}', 'esm') for k in ('within', 'matched_minus_within')}
    su_u = r('uniprot_family', 'c_P123:seen_only_minus_unseen_only', 'contrast_esm')
    b4 = {s: {k: r(s, f'{B4[s]}:{k}', 'esm') for k in ('within', 'matched_minus_within')} for s in B4}
    b4_fams = sorted(int(b4[s]['within'].n_families) for s in b4); b4_cl = sorted(int(b4[s]['within'].n_clusters) for s in b4)
    b4_und = sorted(int(b4[s]['within'].n_undefined_draws) for s in b4)
    rng = lambda v: f'{v[0]}' if v[0] == v[-1] else f'{v[0]}--{v[-1]}'

    head = r'''\documentclass[10pt]{article}
\usepackage[letterpaper,top=0.85in,bottom=0.85in,left=0.9in,right=0.9in,headsep=14pt]{geometry}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage[scaled=0.9]{helvet}
\usepackage{float,makecell,microtype,booktabs,tabularx,array,graphicx,xcolor,enumitem,titlesec,fancyhdr,lastpage}
\usepackage[font=small,labelfont={bf,sf},labelsep=period,skip=4pt]{caption}
\usepackage[hidelinks]{hyperref}
\definecolor{muted}{HTML}{5F5F5F}\definecolor{rulec}{HTML}{9A9A9A}
\newcommand{\mn}{\ensuremath{-}}\newcommand{\pl}{\ensuremath{+}}
\newcommand{\ci}[1]{{\color{muted}\,[#1]}}
\newcommand{\tg}[1]{{\sffamily\footnotesize\color{muted}#1}}
\titleformat{\section}{\sffamily\bfseries\large}{\thesection}{0.6em}{}
\titlespacing*{\section}{0pt}{12pt}{5pt}
\titleformat{\paragraph}[runin]{\sffamily\bfseries\small}{}{0pt}{}[.]
\titlespacing*{\paragraph}{0pt}{4pt}{0.6em}
\setlist{itemsep=2pt,topsep=3pt,leftmargin=1.3em}
\setlength{\parindent}{0pt}\setlength{\parskip}{4pt}
\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}\setlength{\floatsep}{8pt}
\renewcommand{\arraystretch}{1.12}
\pagestyle{fancy}\fancyhf{}
\renewcommand{\headrulewidth}{0.4pt}\renewcommand{\headrule}{{\color{rulec}\hrule height\headrulewidth}}
\fancyhead[L]{\tg{DeepLoc EX vs CY \textperiodcentered{} parity-aligned RQ1, RQ3 \& RQ4}}
\fancyhead[R]{\tg{P4 development evaluation \textperiodcentered{} P0 not read}}
\fancyfoot[C]{\tg{\thepage\ / \pageref{LastPage}}}
\begin{document}
'''
    e(head)
    commit = subprocess.run(['git', '-C', REPO, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip() or 'n/a'
    e(r'''{\sffamily\bfseries\LARGE RQ1, RQ3 \& RQ4: ESM-2 mean-pool probe, within-family control\\[2pt] and causal SAE ablations for DeepLoc localisation (EX vs CY)}\par
\vspace{4pt}
{\small\color{muted} Parity-aligned results prepared for the \texttt{NESG-analysis} track \textperiodcentered{} branch \texttt{deeploc} @ \texttt{''' + commit +
      r'''}\\ Saved outputs: \texttt{rq1\_mean\_pool\_cv/}, \texttt{rq3\_family\_parity/}, \texttt{rq4\_sae\_layer32/}, \texttt{rq4\_sae\_layer24/} \textperiodcentered{} P4 = ''' +
      f'{thou(NP4)} proteins ({NEX} EX / {thou(NCY)} CY), {thou(NCL)} 30\\%-identity clusters' + r'''}\par
\vspace{2pt}{\color{rulec}\rule{\linewidth}{0.4pt}}
''')
    # ---------- 1. Executive summary
    e(r'\section{Executive summary}' + '\n' + r'\begin{itemize}' + '\n')
    e(r'\item \textbf{The tuned mean-pool probe is accurate and now calibrated.} ' +
      f"ESM-2 layer {L} (C\\,=\\,{fmtC(Csel)}, chosen by {nfold}-fold grouped CV) reaches P4 AUROC {vci_from(ARM['esm_cv']['auroc'], 4)}. "
      f"Against the original C\\,=\\,1 layer-32 probe, log-loss falls {num(ARM['esm_C1_L32']['log_loss']['value'], 4)} $\\to$ {num(ARM['esm_cv']['log_loss']['value'], 4)} "
      f"($\\Delta$ {sg(dC1['log_loss']['delta'], 4)} {ci(*dC1['log_loss']['ci95'], 4, True)}) and the largest $|$log-odds$|$ shrinks "
      f"{ARM['esm_C1_L32']['max_abs_log_odds']:.1f} $\\to$ {ARM['esm_cv']['max_abs_log_odds']:.1f}. ESM-2 now beats the 41-feature baseline on AUROC "
      f"({sg(d41['auroc']['delta'], 4)} {ci(*d41['auroc']['ci95'], 4, True)}) and on log-loss ({sg(d41['log_loss']['delta'], 4)} {ci(*d41['log_loss']['ci95'], 4, True)}).\n")
    e(r'\item \textbf{Holding Pfam family fixed barely moves ESM-2.} ' +
      f"With matching by any shared Pfam ID ({FP['n_mixed_families_P4']} mixed families, {FP['n_unique_pairs_P4']} unique pairs), ESM-2's "
      f"Matched $-$ Within drop is {vci(hp['matched_minus_within'], signed=True)}, small and unresolved. The family prior, which is family information "
      f"by construction and serves as the positive control, drops {vci(hp_prior, signed=True)}. Most of ESM-2's decline from All P4 ({num(allp.value)}) "
      f"happens at the Matched step ({num(hp['matched'].value)}), so it reflects which proteins are eligible rather than shared family.\n")
    e(r'\item \textbf{No detectable penalty on unseen families.} ' +
      f"Against P1+P2+P3, ESM-2 scores {vci(nov['unseen_only'])} on \\texttt{{unseen\\_only}} proteins and {vci(nov['seen_only'])} on "
      f"\\texttt{{seen\\_only}} proteins (paired seen $-$ unseen {vci(su['esm'], signed=True)}). The family prior collapses to 0.5 on unseen "
      f"families (contrast {sg(su['prior'].value)}).\n")
    e(r'\item \textbf{The two composition baselines diverge.} ' +
      f"Without the first-30 composition block, the 21-feature baseline trails the 41-feature one by {num(abs(c2141['auroc']['delta']))} AUROC on P4 "
      f"($\\Delta$ {sg(c2141['auroc']['delta'])} {ci(*c2141['auroc']['ci95'], 3, True)}), "
      f"and within family the baseline falls from {num(w41.value)} to {num(w21.value)}. The signal that separates EX from CY inside a family therefore looks "
      f"N-terminal (signal-peptide region) rather than family-level. This is a correlational reading; RQ4 tests it causally.\n")
    e(r'\end{itemize}' + '\n')

    # ---------- 2. Protocol
    e(r'''\section{Experimental protocol and parity with \texttt{NESG-analysis}}
Each RQ1/RQ3 component was re-run to match the \texttt{NESG-analysis} conventions wherever local data allow (Table~\ref{tab:parity}); the RQ4 ablation mechanics are compared in Section~\ref{sec:rq4a}.
\begin{table}[H]\centering\footnotesize
\caption{Protocol parity. Upper block: identical in both tracks. Lower block: remaining differences.}\label{tab:parity}
\renewcommand{\arraystretch}{1.05}
\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{0.15\linewidth}>{\raggedright\arraybackslash}p{0.47\linewidth}>{\raggedright\arraybackslash}X@{}}
\toprule
Component & \texttt{deeploc} (this report) & \texttt{NESG-analysis} \\
\midrule
\multicolumn{3}{@{}l}{\textsf{\footnotesize ALIGNED}}\\
Encoder & \multicolumn{2}{l}{ESM-2 650M (\texttt{esm2\_t33\_650M\_UR50D}), frozen} \\
Pooling & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.81\linewidth}}{Full-sequence mean over residues $1..L$, $L=\min(\mathrm{len},''' + f'{cap:,}' + r''')$, excluding \texttt{<cls>}/\texttt{<eos>}/padding} \\
Probe & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.81\linewidth}}{\texttt{StandardScaler} + L2 logistic regression; scaler refit inside each of ''' + f'{nfold}' + r''' grouped-CV folds} \\
C grid & \multicolumn{2}{l}{\{''' + ', '.join(f'{c:g}' for c in grid) + r'''\}; highest mean fold AUROC, ties $\to$ smaller C} \\
Baseline & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.81\linewidth}}{21 features: 20 amino-acid fractions + ln(length), whole sequence (primary baseline)} \\
Family matching & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.81\linewidth}}{Share $\geq$1 Pfam ID; each unique EX--CY pair counted once} \\
Contrast & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.81\linewidth}}{All / Matched / Within-family AUROC; headline Matched $-$ Within with a paired cluster bootstrap} \\
Novelty & \multicolumn{2}{>{\raggedright\arraybackslash}p{0.81\linewidth}}{\texttt{seen\_only} / \texttt{unseen\_only} / \texttt{mixed} / \texttt{unannotated} vs train + validation (P1+P2+P3)} \\
\midrule
\multicolumn{3}{@{}l}{\textsf{\footnotesize DIFFERS}}\\
Pfam annotation & UniProt Pfam cross-refs, all IDs kept; \textbf{no clan e-value resolution} (no local coordinates/e-values) & hmmscan GA hits, same-clan e-value competition \\
Layer choice & Selected on P3 across ''' + f'{nlayers}' + r''' layers $\to$ L''' + f'{L}' + r''' & Reads layers 32/33 \\
Homology groups & Greedy set-cover 30\%-identity clusters (''' + f'{thou(NCL)}' + r''' in P4) & Connected components \\
Bootstrap & ''' + f'{B:,}' + r''' whole-cluster draws, seed ''' + f'{SEED}' + r''' (shared by all RQ1/RQ3/RQ4 outputs) & 1,000 draws, seed 1031 (test/within-family); 2,000, seed 20261118 (val) \\
Evaluation split & P4 development split; \textbf{P0 hard-excluded} (never read) & NESG test cohort \\
SignalP 6.0 & Excluded by design (licence); never loaded & --- \\
\bottomrule
\end{tabularx}
\end{table}
''')
    # ---------- 3. RQ1
    e(r'''\section{RQ1: Mean-pooled probe and calibration (\texttt{rq1\_mean\_pool\_cv/})}
''' + f"Layer selection used P3 only. Each of the {nlayers} layers was fit on P1+P2 at its own grouped-CV C, and the highest P3 AUROC was chosen: "
      f"L{L}, {SEL['selected_P3_auroc']:.4f}. The runner-up was L{SEL['runner_up']['layer']} at {SEL['runner_up']['P3_auroc']:.4f}, and L32 at its tuned C scored "
      f"{SEL['layer_32_tuned']['P3_auroc']:.4f}. For reference, L26 (the peak under the earlier concat probe) scores "
      f"{SW.loc[SW.layer == 26, 'auroc_P3'].item():.4f} on P3 under full-sequence mean pooling. P4 was scored once with the frozen probes (Table~\\ref{{tab:rq1}}, Figure~\\ref{{fig:rq1}}).\n" + r'''
\begin{table}[H]\centering\small
\caption{P4 performance (''' + f'{thou(NP4)} proteins, {thou(NCL)} clusters' + r'''). 95\% CIs: paired whole-cluster bootstrap. Log-loss is the mean binary cross-entropy (nats) computed from the log-odds.}\label{tab:rq1}
\setlength{\tabcolsep}{4.5pt}
\begin{tabularx}{\linewidth}{@{}Xccccc@{}}
\toprule
Arm & C & AUROC [95\% CI] & 1 $-$ AUROC & Log-loss [95\% CI] & max $|$log-odds$|$ \\
\midrule
''' + rq1_rows + r'''
\bottomrule
\end{tabularx}
\vspace{6pt}

\begin{tabularx}{\linewidth}{@{}Xcc@{}}
\toprule
Paired contrast (row $-$ column) & $\Delta$ AUROC [95\% CI] & $\Delta$ log-loss [95\% CI] \\
\midrule
''' + cmp_tex + r'''
\bottomrule
\multicolumn{3}{@{}l}{\footnotesize \dag\ 95\% CI excludes 0. ''' +
      f"Secondary: ESM-2 L32 at tuned C\\,=\\,{fmtC(SEL['layer_32_tuned']['C'])} gives AUROC {num(l32t['auroc']['value'], 4)}, log-loss {num(l32t['log_loss']['value'], 4)}." + r'''}
\end{tabularx}
\end{table}
''' + f"Regularisation, not the choice of layer, drives the gain over the original probe. At the same tuned C, L32 matches L{L} to within "
      f"{abs(l32t['auroc']['value'] - ARM['esm_cv']['auroc']['value']):.4f} AUROC. "
      f"The tuned C also removes the extreme log-odds that were inflating log-loss. The 41-feature baseline uses the original recipe "
      f"(1,022-residue cap, first-30 block, C\\,=\\,{C41:g}); the 21-feature baseline uses grouped-CV C\\,=\\,{PRB['comp21_probe']['C']:g}.\n" + r'''
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{fig1_rq1.pdf}
\caption{\textbf{(a)} P3 AUROC by layer for the 1,280-d mean-pool probe, at C\,=\,1 and at each layer's grouped-CV C; the large circle marks the selected layer and the small circle L26, the peak of the earlier concat probe.
\textbf{(b)} P4 AUROC and log-loss for the four arms with 95\% cluster-bootstrap CIs.}\label{fig:rq1}
\end{figure}
''')
    # ---------- 4. RQ3 primary
    e(r'''\section{RQ3 primary: share-any-Pfam within-family control (\texttt{rq3\_family\_parity/})}
''' + f"Proteins match when they share at least one Pfam ID. P4 contains {FP['n_mixed_families_P4']} mixed-label families, {FP['n_eligible_proteins']} eligible proteins "
      f"({FP['n_eligible_ex']} EX / {FP['n_eligible_cy']} CY), {FP['n_unique_pairs_P4']} unique within-family EX--CY pairs and {FP['n_eligible_clusters']} clusters. "
      r"\emph{Matched} is AUROC over eligible proteins using all their EX--CY pairs; \emph{Within} is the pair-weighted AUROC over within-family pairs only. "
      r"Their difference isolates the family effect from subset selection." + r'''
\begin{table}[H]\centering\small
\caption{Within-family control, share-any-Pfam scheme (NESG format). Family prior: smoothed P1+P2 family EX rate. Bootstrap over all ''' + f'{thou(NCL)}' + r''' P4 clusters; pair weight $w_i w_j$.}\label{tab:rq3}
\setlength{\tabcolsep}{3.5pt}
\begin{tabularx}{\linewidth}{@{}Xcccc@{}}
\toprule
Score & All P4 & Matched & Within-family & Matched $-$ Within \\
\midrule
''' + rq3_rows + r'''
\bottomrule
\multicolumn{5}{@{}l}{\footnotesize \dag\ 95\% CI excludes 0.}
\end{tabularx}
\end{table}
\begin{itemize}
''' + f"\\item \\textbf{{Leave-largest-family-out ({llo_fam}, serpin, {FP['largest_family_pairs']} pairs).}} After rebuilding the pairs "
      f"({FP['leave_largest_out_families']} families, {FP['leave_largest_out_pairs']} pairs), ESM-2 scores Within {num(lm['within'].value)} and "
      f"Matched $-$ Within {vci(lm['matched_minus_within'], signed=True)}. The prior's drop shrinks to {vci(lpr, signed=True)}, so one family carries part of the control's signal.\n"
      f"\\item \\textbf{{Equal-family (macro) average.}} ESM-2 scores {vci(mac['esm'])}, the 21-feature baseline {num(mac['comp21'].value)} and the 41-feature baseline {num(mac['comp41'].value)}; "
      f"ESM-2 $-$ 21-feature is {vci(mac['delta_esm_minus_comp21'], signed=True)}. On average {float(macro_def[0]):.1f} of {macro_def[1]} families are defined per draw.\n" + r'''\end{itemize}
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{fig2_rq3.pdf}
\caption{\textbf{(a)} AUROC moving from All P4 to the Matched (eligible) proteins (dashed) and then to within-family pairs (solid, shaded region), with 95\% CIs.
\textbf{(b)} The isolated Matched $-$ Within step. Only the family prior, the positive control, has a CI that excludes 0.}\label{fig:rq3}
\end{figure}
''')
    # ---------- 5. Novelty + UniProt
    e(r'''\section{RQ3 novelty (P1+P2+P3) and UniProt-family sensitivity}
''' + "Each P4 protein is labelled by whether its Pfam IDs occur in P1+P2+P3 (NESG train + validation): "
      f"{n123['seen_only']} \\texttt{{seen\\_only}}, {n123['unseen_only']} \\texttt{{unseen\\_only}}, {n123['mixed']} \\texttt{{mixed}} and "
      f"{n123['unannotated']} \\texttt{{unannotated}} (Table~\\ref{{tab:nov}}, Figure~\\ref{{fig:nov}})." + r'''
\begin{table}[H]\centering\footnotesize
\caption{P4 AUROC by family novelty relative to P1+P2+P3 (share-any-Pfam). Log-loss is not comparable across categories because prevalence differs.}\label{tab:nov}
\setlength{\tabcolsep}{3pt}
\begin{tabularx}{\linewidth}{@{}Xcccccccc@{}}
\toprule
Category & EX / CY & Clusters & ESM-2 AUROC [95\% CI] & 21-feat. & 41-feat. & Prior & \makecell{Log-loss\\ESM-2 / 21-f.} & ESM-2 $-$ 21-feat.\ [95\% CI] \\
\midrule
''' + nov_rows + r'''
\midrule
''' + su_row + r'''
\bottomrule
\multicolumn{9}{@{}l}{\footnotesize \dag\ 95\% CI excludes 0. Prior is fixed at 0.5 for proteins without a family seen in P1+P2.}
\end{tabularx}
\end{table}
''' + f"ESM-2 beats the 21-feature baseline in every category on AUROC and on log-loss ($\\Delta$ log-loss {num(min(dll))} to {num(max(dll))}; "
      f"every upper CI bound {'is below 0' if max(dll_hi) < 0 else 'is not below 0'}). "
      f"\\emph{{Continuity with P1+P2 as the reference}} ({n12['seen_only']} seen / {n12['unseen_only']} unseen): the ESM-2 seen $-$ unseen contrast is "
      f"{vci(su12, signed=True)}.\n" + r'''
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{fig3_novelty.pdf}
\caption{P4 AUROC with 95\% cluster-bootstrap CIs by Pfam novelty category (reference P1+P2+P3). The family prior falls to chance (0.5) wherever no family was seen in training.}\label{fig:nov}
\end{figure}
\paragraph{UniProt-family sensitivity (secondary)} ''' +
      f"With UniProt ``Belongs to the \\dots{{}} family'' labels there are {FU['n_mixed_families_P4']} mixed families, {FU['n_unique_pairs_P4']} pairs, "
      f"{FU['n_eligible_proteins']} eligible proteins ({FU['n_eligible_ex']} EX / {FU['n_eligible_cy']} CY) and {FU['n_eligible_clusters']} clusters (Table~\\ref{{tab:uni}})." + r'''
\begin{table}[H]\centering\small
\caption{UniProt-family scheme. Within-family prior is constant (0.5) because a single label is shared within each family.}\label{tab:uni}
\setlength{\tabcolsep}{4pt}
\begin{tabularx}{\linewidth}{@{}Xcccc@{}}
\toprule
Score & Matched & Within-family [95\% CI] & Matched $-$ Within [95\% CI] & Macro within [95\% CI] \\
\midrule
''' + uni_rows + r'''
\bottomrule
\end{tabularx}
\end{table}
\begin{itemize}
''' + f"\\item \\textbf{{Same direction, wide CIs.}} ESM-2's Matched $-$ Within is small and positive ({sg(r('uniprot_family', 'b1_headline:matched_minus_within', 'esm').value)}) and seen $-$ unseen is "
      f"{vci(su_u, signed=True)}. With only {FU['n_mixed_families_P4']} families, every within-family CI is roughly "
      f"{min(q.ci_hi - q.ci_lo for q in (r('uniprot_family', 'b1_headline:within', s) for s in ('esm', 'comp21', 'comp41'))):.1f}--"
      f"{max(q.ci_hi - q.ci_lo for q in (r('uniprot_family', 'b1_headline:matched_minus_within', s) for s in ('esm', 'comp21', 'comp41'))):.1f} wide, "
      f"so this scheme cannot settle anything alone. Leaving out the serpin family ({FU['leave_largest_out_pairs']} pairs left), ESM-2 Within is {num(ul['within'].value)} "
      f"and Matched $-$ Within is {vci(ul['matched_minus_within'], signed=True)}.\n"
      f"\\item \\textbf{{Equal-family dip.}} The macro within-family AUROC is {num(saved_mac.value)} for the tuned probe versus {num(MAC_C1)} for the C\\,=\\,1 L32 probe "
      f"(recomputed from \\texttt{{rq1\\_mean\\_pool/}} log-odds). With about {float(macro_def_u[0]):.1f} of {macro_def_u[1]} families defined per draw, "
      f"stronger regularisation may cost something in the smallest families; it is the one metric where ESM-2 trails both composition baselines.\n"
      f"\\item \\textbf{{Not used for headline claims:}} the within-family contrast restricted to the \\texttt{{unseen\\_only}} population. It has {rng(b4_fams)} families and "
      f"{rng(b4_cl)} clusters, {rng(b4_und)} of {B:,} draws are undefined, and its intervals are degenerate (e.g.\\ UniProt within "
      f"{ci(b4['uniprot_family']['within'].ci_lo, b4['uniprot_family']['within'].ci_hi)}); it is kept in the TSV as a diagnostic.\n" + r'''\end{itemize}
''')
    # ---------- 6. RQ4 Stage 1
    def a4(d, dd=4):
        lo, hi = d['ci_d_auroc_vs_clean'] if 'ci_d_auroc_vs_clean' in d else d['ci_d_auroc_union']
        v = d['d_auroc_vs_clean'] if 'd_auroc_vs_clean' in d else d['d_auroc_union']
        return sg(v, dd) + ' ' + ci(lo, hi, dd, True) + mark(lo, hi)

    s1rows = []
    for k in ('body_ex_cy', 'nterm_ex_cy', 'within_family', 'family_auroc'):
        x, x3, xr = q1(k), q1(k, split='P3'), q1(k, mode='recon')
        mlo, mhi = x['ci_d_auroc_vs_mctl']
        s1rows.append(
            f"\\texttt{{{tex_escape(k)}}} & {num(x['target_auroc'], 4)} & {a4(x)} & "
            f"{sg(x['d_auroc_vs_mctl'], 4)} {ci(mlo, mhi, 4, True)}{mark(mlo, mhi)} & "
            f"{sg(x['med_log_odds_shift_EX'], 2)} / {sg(x['med_log_odds_shift_CY'], 2)} & "
            f"{sg(x3['d_auroc_vs_clean'], 4)} & {sg(xr['d_auroc_vs_clean'], 4)} \\\\")
    u, u3, ur = UNI['P4/raw'], UNI['P3/raw'], UNI['P4/recon']
    umlo, umhi = u['ci_d_auroc_vs_mctl']
    s1rows.append(r'\midrule')
    s1rows.append(
        f"\\texttt{{body}} $\\cup$ \\texttt{{nterm}} ($K$\\,=\\,{KUNION}) & {num(u['union_auroc'], 4)} & {a4(u)} & "
        f"{sg(u['d_auroc_vs_mctl'], 4)} {ci(umlo, umhi, 4, True)}{mark(umlo, umhi)} & "
        f"{sg(u['union_med_dz_EX'], 2)} / {sg(u['union_med_dz_CY'], 2)} & "
        f"{sg(u3['d_auroc_union'], 4)} & {sg(ur['d_auroc_union'], 4)} \\\\")
    algn = '\n'.join(
        f"\\texttt{{{tex_escape(k)}}} & {num(CHK2[k]['median_ratio_to_x_raw'])} ({num(CHK2[k]['mctl_median_ratio_to_x_raw'])}) & "
        f"{num(CHK2[k]['median_abs_cos_probe'])} ({num(CHK2[k]['mctl_median_abs_cos_probe'])}) & "
        f"{CHK2[k]['alignment_ratio_target_over_ctl']:.2f}$\\times$ & {CHK2[k]['norm_ratio_target_over_ctl']:.2f}$\\times$ \\\\"
        for k in ('body_ex_cy', 'nterm_ex_cy', 'within_family', 'family_auroc'))
    uie_lo, uie_hi = u['ci_interaction_incl_excl']
    ub_lo, ub_hi = u['ci_d_auroc_union_minus_body']
    bod, fam = CHK2['body_ex_cy'], CHK2['family_auroc']
    e(r'''\section{RQ4 Stage 1: pooled SAE ablations at layer 32 (\texttt{rq4\_sae\_layer32/})}\label{sec:rq4a}
''' + f"The InterProt SAE (4,096 features, top-$k$\\,=\\,128) publishes no layer-{L} dictionary, so RQ4 reads out through the layer-32 probe, "
      f"which matches layer {L} to within {abs(l32t['auroc']['value'] - ARM['esm_cv']['auroc']['value']):.4f} P4 AUROC at the same tuned C (Table~\\ref{{tab:rq1}}). "
      f"Stage 1 follows the \\texttt{{NESG-analysis}} mechanics: features are removed from the \\emph{{pooled}} vector, "
      r"$x' = x - \sum_{f \in S} \bar{s}_f w_{\mathrm{dec},f}$, with no ESM-2 re-run. The primary \texttt{raw} mode subtracts that term from the real "
      r"embedding, so the SAE reconstruction error survives; the \texttt{recon} mode edits the SAE reconstruction instead and therefore also discards the "
      r"error, which is the NESG default. " +
      f"All {NPRIM}-feature sets were selected on P1+P2 only, with no SignalP input, and frozen before any P4 score was read "
      f"(Jaccard overlap between sets {min(v for a in QSEL['jaccard_top200'] for k2, v in QSEL['jaccard_top200'][a].items() if k2 != a):.3f}--"
      f"{max(v for a in QSEL['jaccard_top200'] for k2, v in QSEL['jaccard_top200'][a].items() if k2 != a):.3f}, so the arms are near-disjoint).\n" + r'''
\begin{table}[H]\centering\footnotesize
\caption{Layer-32 pooled ablations on P4, $N$\,=\,''' + f'{NPRIM}' + r''' per set, \texttt{raw} (error-preserving) mode; clean AUROC ''' +
      f"{num(CLEAN32, 4)}. Matched controls are {Q1['controls']['n_per_pool']} random live-feature sets of the same activation-magnitude profile; "
      r'''the last two columns repeat the contrast on P3 and under \texttt{recon}.}\label{tab:rq4a}
\setlength{\tabcolsep}{3.5pt}
\begin{tabularx}{\linewidth}{@{}Xccccrr@{}}
\toprule
Feature set & P4 AUROC & $\Delta$ AUROC vs clean [95\% CI] & vs matched ctrl [95\% CI] & \makecell{med $\Delta$ log-odds\\EX / CY} & P3 & \texttt{recon} \\
\midrule
''' + '\n'.join(s1rows) + r'''
\bottomrule
\multicolumn{7}{@{}l}{\footnotesize \dag\ 95\% CI excludes 0. CIs are the paired whole-cluster bootstrap (''' + f'{B:,}' + r''' draws, seed ''' + f'{SEED}' + r''').}
\end{tabularx}
\end{table}
''' + f"\\textbf{{Direction, not edit size, drives the drops.}} Every effective set makes a \\emph{{smaller}} pooled edit than its matched control "
      f"(Table~\\ref{{tab:rq4b}}): \\texttt{{body\\_ex\\_cy}} removes {num(bod['median_ratio_to_x_raw'])} of the embedding norm against "
      f"{num(bod['mctl_median_ratio_to_x_raw'])} for random features. Alignment separates them --- its edit is "
      f"{bod['alignment_ratio_target_over_ctl']:.1f}$\\times$ more aligned with the frozen weight vector than random, while \\texttt{{family\\_auroc}}'s is "
      f"{fam['alignment_ratio_target_over_ctl']:.2f}$\\times$, \\emph{{less}} aligned than chance despite being {fam['norm_ratio_target_over_ctl']:.2f}$\\times$ "
      f"the control's size. The probe does not merely ignore sharp Pfam-family detectors; it weights them below random features.\n" + r'''
\begin{table}[H]\centering\footnotesize
\caption{Edit size versus probe alignment on P4 (\texttt{raw}, $N$\,=\,''' + f'{NPRIM}' + r'''); matched-control medians in parentheses. $|\cos|$ is the share of the standardised edit lying along the probe weight vector; both ratios are target\,/\,control in that space.}\label{tab:rq4b}
\setlength{\tabcolsep}{5pt}
\begin{tabularx}{\linewidth}{@{}Xcccc@{}}
\toprule
Feature set & median $\lVert\text{edit}\rVert / \lVert x\rVert$ (ctrl) & median $|\cos|$ with probe (ctrl) & Alignment ratio & Size ratio \\
\midrule
''' + algn + r'''
\bottomrule
\end{tabularx}
\end{table}
\begin{itemize}
''' + f"\\item \\textbf{{The two compartment sets are additive in log-odds, not redundant.}} Their union ($K$\\,=\\,{KUNION}; "
      f"{QF['union']['n_intersection']} shared) costs {sg(u['d_auroc_union'], 4)}, and adding \\texttt{{nterm\\_ex\\_cy}} on top of "
      f"\\texttt{{body\\_ex\\_cy}} is worth a further {sg(u['d_auroc_union_minus_body'], 4)} {ci(ub_lo, ub_hi, 4, True)}, so neither subsumes the other. "
      f"Log-odds shifts add exactly under a linear probe; the union exceeding the overlap-corrected sum of the parts "
      f"({sg(u['interaction_incl_excl'], 4)} {ci(uie_lo, uie_hi, 4, True)}) is a property of AUROC near {num(CLEAN32, 3)}, not interaction between the sets.\n"
      f"\\item \\textbf{{Use the bootstrap CIs, not the control $z$-scores}} (e.g.\\ {q1('body_ex_cy')['z_vs_mctl']:.0f} for \\texttt{{body\\_ex\\_cy}}): "
      f"those measure spread across the {Q1['controls']['n_per_pool']} control \\emph{{sets}} (SD $\\approx$ {q1('body_ex_cy')['mctl_auroc_sd']:.0e}), "
      f"far tighter than variation across proteins. Likewise every within-family $\\Delta$ AUROC CI spans 0 "
      f"({FP['n_unique_pairs_P4']} pairs over {FP['n_eligible_clusters']} clusters), so that column carries no claim.\n"
      + r'''\end{itemize}
''')
    # ---------- 7. RQ4 Stage 2
    def arow(arm, lab):
        a = A24[arm]
        if arm == 'clean':
            return f"{lab} & {num(a['auroc'], 4)} & " + ' & '.join([r'\multicolumn{1}{c}{---}'] * 4) + r' & 0 \\'
        lo, hi = a['ci_d_auroc_vs_clean']
        return (f"{lab} & {num(a['auroc'], 4)} & {sg(a['d_auroc_vs_clean'], 4)} {ci(lo, hi, 4, True)}{mark(lo, hi)} & "
                f"{sg(a['med_d_log_odds_EX'], 2)} / {sg(a['med_d_log_odds_CY'], 2)} & "
                f"{a['median_l24_pooled_edit_l2']:.1f} & {a['median_amplification_l32_over_l24']:.2f} & "
                f"{a['n_label_flips']} \\\\")
    s2rows = '\n'.join([
        arow('clean', 'clean'),
        r'\midrule',
        arow('body_ex_cy_all', r'\texttt{body\_ex\_cy}, residues $1..L$'),
        arow('nterm_ex_cy_pos1_30', r'\texttt{nterm\_ex\_cy}, residues $1..30$'),
        arow('nterm_ex_cy_all', r'\texttt{nterm\_ex\_cy}, residues $1..L$'),
        r'\midrule',
        arow('family_auroc_all', r'\texttt{family\_auroc}, residues $1..L$'),
        arow('matched_ctrl_1', r'\texttt{matched\_ctrl\_1}'),
        arow('matched_ctrl_2', r'\texttt{matched\_ctrl\_2}'),
        arow('matched_ctrl_3', r'\texttt{matched\_ctrl\_3}')])
    pos = CON24['positional localisation of the N-terminal set']
    nta, ntp, bod2, fam2 = (A24['nterm_ex_cy_all'], A24['nterm_ex_cy_pos1_30'],
                            A24['body_ex_cy_all'], A24['family_auroc_all'])
    ctl_amp = [A24[f'matched_ctrl_{i}']['median_amplification_l32_over_l24'] for i in (1, 2, 3)]
    ctl_edit = [A24[f'matched_ctrl_{i}']['median_l24_pooled_edit_l2'] for i in (1, 2, 3)]
    ctl_d = [A24[f'matched_ctrl_{i}']['d_auroc_vs_clean'] for i in (1, 2, 3)]
    g24 = Q2.get('gate', {})
    e(r'''\section{RQ4 Stage 2: mid-network causal ablations at layer 24 (\texttt{rq4\_sae\_layer24/})}
''' + f"Stage 2 removes features \\emph{{inside}} the network at "
      r"$\mathrm{hidden\_states}[24]$ --- $h' = h - (a_{S} W_{\mathrm{dec},S}) \odot \sigma$, preserving the SAE error, $b_{\mathrm{pre}}$ and $\mu$ --- "
      f"then re-runs layers 25--32 before the same frozen layer-32 probe scores the mean pool. The split forward matches a standard ESM-2 pass bit-for-bit "
      f"and \\texttt{{clean}} shares the edited arms' batch, so every $\\Delta$ is the edit alone. Sets were re-selected on P1+P2 at layer 24 "
      f"({QSEL2['live_filter']['n_live']:,} of {QSEL2['live_filter']['n_features_total']:,} live), again SignalP-free, and frozen before P4.\n" + r'''
\begin{table}[H]\centering\footnotesize
\caption{Layer-24 causal ablations on P4, $N$\,=\,''' + f'{NPRIM}' + r''' per arm. $\lVert\text{edit}\rVert$: median L2 norm of the layer-24 edit entering a mean pool. Ampl.: the resulting layer-32 pooled shift divided by it. Flips: proteins whose predicted class changes.}\label{tab:rq4c}
\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.02}
\begin{tabularx}{\linewidth}{@{}Xcccccc@{}}
\toprule
Arm & P4 AUROC & $\Delta$ AUROC vs clean [95\% CI] & \makecell{med $\Delta$ log-odds\\EX / CY} & $\lVert\text{edit}\rVert$ & \makecell{Ampl.\\L32/L24} & Flips \\
\midrule
''' + s2rows + r'''
\bottomrule
\multicolumn{7}{@{}l}{\footnotesize \dag\ 95\% CI excludes 0. Each arm is also compared with the mean of the three matched controls; the verdicts agree.}
\end{tabularx}
\end{table}
\begin{figure}[H]\centering
\includegraphics[width=\linewidth]{fig4_rq4.pdf}
\caption{$\Delta$ AUROC with 95\% cluster-bootstrap CIs. \textbf{(a)} Stage 1, pooled layer-32 edits. \textbf{(b)} Stage 2, causal layer-24 edits with layers 25--32 re-run; the axis is broken because \texttt{nterm\_ex\_cy} at $1..L$ (orange, a large and uncontrolled ''' +
      f"{nta['median_l24_pooled_edit_l2']:.0f}-norm edit) sits two orders of magnitude from the controlled arms. Grey arms have CIs covering 0." + r'''}\label{fig:rq4}
\end{figure}
\begin{itemize}
''' + f"\\item \\textbf{{The ancestry proxy is null mid-network too.}} \\texttt{{family\\_auroc}} costs {sg(fam2['d_auroc_vs_clean'], 4)} "
      f"{ci(*fam2['ci_d_auroc_vs_clean'], 4, True)} with only {fam2['n_label_flips']} label flips, reproducing the Stage 1 null "
      f"({sg(q1('family_auroc')['d_auroc_vs_clean'], 4)}) under a genuine causal edit at a second layer. Sharp Pfam-family detectors carry no more "
      f"causal weight for EX vs CY than magnitude-matched random features, which is what RQ3's flat within-family contrast predicted.\n"
      f"\\item \\textbf{{Two compartment cues are causally real and survive eight further layers.}} "
      f"\\texttt{{nterm\\_ex\\_cy}} confined to residues $1..30$ costs {sg(ntp['d_auroc_vs_clean'], 4)} {ci(*ntp['ci_d_auroc_vs_clean'], 4, True)} "
      f"with a \\emph{{smaller}} edit ({ntp['median_l24_pooled_edit_l2']:.1f}) than the controls ({min(ctl_edit):.1f}--{max(ctl_edit):.1f}), which cost only "
      f"{sg(max(ctl_d), 4)} to {sg(min(ctl_d), 4)}, and its shift is EX-only ({sg(ntp['med_d_log_odds_EX'], 2)} EX, {sg(ntp['med_d_log_odds_CY'], 2)} CY). "
      f"\\texttt{{body\\_ex\\_cy}} costs a comparable {sg(bod2['d_auroc_vs_clean'], 4)} {ci(*bod2['ci_d_auroc_vs_clean'], 4, True)} but moves both classes "
      f"({sg(bod2['med_d_log_odds_EX'], 2)} / {sg(bod2['med_d_log_odds_CY'], 2)}), so thirty residues carry as much causal weight as a different set spread over "
      f"the whole sequence. The controls' edits are the ones layers 25--32 \\emph{{amplify}} most ({min(ctl_amp):.2f}--{max(ctl_amp):.2f}$\\times$ versus "
      f"{bod2['median_amplification_l32_over_l24']:.2f}$\\times$ and {fam2['median_amplification_l32_over_l24']:.2f}$\\times$): downstream magnitude is not "
      f"downstream relevance.\n"
      f"\\item \\textbf{{The headline {sg(nta['d_auroc_vs_clean'], 3)} drop is not an N-terminal effect.}} Ablating the same {NPRIM} features at every residue "
      f"costs {sg(nta['d_auroc_vs_clean'], 4)} {ci(*nta['ci_d_auroc_vs_clean'], 4, True)}, but restricting them to residues $1..30$ recovers "
      f"{100 * pos['d_auroc'] / abs(nta['d_auroc_vs_clean']):.0f}\\% of it (contrast {sg(pos['d_auroc'], 4)} {ci(*pos['ci'], 4, True)}): the damage comes from "
      f"residues $31..L$, where these features were never selected to act. That arm's edit norm is {nta['median_l24_pooled_edit_l2']:.0f}, about "
      f"{nta['median_l24_pooled_edit_l2'] / np.mean(ctl_edit):.0f}$\\times$ the controls and "
      f"{nta['median_l24_pooled_edit_l2'] / ntp['median_l24_pooled_edit_l2']:.0f}$\\times$ its own $1..30$ version, because three dense features carry most of the "
      f"set's activation mass. It is a large uncontrolled perturbation, not evidence of an N-terminal mechanism.\n"
      + r'''\end{itemize}
\section{Synthesis}
''' + f"\\textbf{{RQ1:}} a properly regularised mean-pool probe reaches {num(ARM['esm_cv']['auroc']['value'], 4)} P4 AUROC and is calibrated, beating composition "
      f"on both AUROC and log-loss. \\textbf{{RQ3:}} holding Pfam family fixed costs it {sg(hp['matched_minus_within'].value)} "
      f"{ci(hp['matched_minus_within'].ci_lo, hp['matched_minus_within'].ci_hi, 3, True)} and unseen families cost {sg(su['esm'].value)} "
      f"{ci(su['esm'].ci_lo, su['esm'].ci_hi, 3, True)}, so the probe is not memorising families. \\textbf{{RQ4:}} causally, that same probe leans on two "
      f"distinct compartment cues --- an N-terminal, signal-peptide-like cue genuinely localised to residues $1..30$, and a separate sequence-body cue --- while "
      f"ablating family-identity features changes nothing at either layer, under both pooled and mid-network edits. The correlational reading at the end of RQ3 is "
      f"therefore confirmed by intervention and sharpened: the N-terminal cue is real but is only one of two. Stage 1 reproduces the \\texttt{{NESG-analysis}} "
      f"pooled-edit mechanics for side-by-side comparison and Stage 2 adds the causal test they omit; all of it remains a \\emph{{development}} evaluation on P4, "
      f"awaiting a single frozen pass on the untouched P0 split.\n")
    groups = {}
    for v in SRC.values():
        d, f = v.split('/', 1); groups.setdefault(d, []).append(f)
    srcs = '; '.join(r'\texttt{' + tex_escape(d) + r'/}\{' + ', '.join(r'\texttt{' + tex_escape(f) + '}' for f in fs) + r'\}'
                     for d, fs in groups.items())
    e(r'''\vspace{2pt}{\color{rulec}\rule{\linewidth}{0.4pt}}
{\scriptsize\raggedright\sloppy\color{muted}\textbf{Provenance.} Values read at build time from ''' + srcs +
      r'''. No refits, no inference, P0 not read, SignalP 6.0 not loaded. Built by \texttt{reports/build\_parity\_report.py}.\par}
\end{document}
''')
    return ''.join(ex)


def vci_from(m, d=3):
    return num(m['value'], d) + ' ' + ci(*m['ci95'], d)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--keep-build', default=None)
    a = ap.parse_args()
    before = {k: sha(v) for k, v in SRC.items()}
    work = a.keep_build or tempfile.mkdtemp(prefix='parity_report_')
    os.makedirs(work, exist_ok=True)
    fig1(os.path.join(work, 'fig1_rq1.pdf')); fig2(os.path.join(work, 'fig2_rq3.pdf'))
    fig3(os.path.join(work, 'fig3_novelty.pdf')); fig4(os.path.join(work, 'fig4_rq4.pdf'))
    tex = build_tex()
    open(os.path.join(work, 'report.tex'), 'w').write(tex)
    for _ in range(2):
        p = subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'report.tex'], cwd=work, capture_output=True, text=True, errors='replace')
        if p.returncode != 0:
            sys.stdout.write(p.stdout[-4000:]); sys.exit(f'pdflatex failed; build dir {work}')
    log = open(os.path.join(work, 'report.log'), errors='ignore').read()
    over = re.findall(r'Overfull \\hbox \(([\d.]+)pt', log)
    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    shutil.copyfile(os.path.join(work, 'report.pdf'), OUT_PDF)
    assert before == {k: sha(v) for k, v in SRC.items()}, 'a source file changed during the build'
    if os.path.exists(OLD_PDF) and os.path.abspath(OLD_PDF) != os.path.abspath(OUT_PDF):
        os.remove(OLD_PDF)
        print(f'removed superseded {os.path.relpath(OLD_PDF, REPO)}')
    from pypdf import PdfReader
    n = len(PdfReader(OUT_PDF).pages)
    print(f'overfull hboxes: {len(over)}' + (f' (max {max(map(float, over)):.1f}pt)' if over else ''))
    print(f'build dir: {work}')
    print(f'{OUT_PDF}\npages: {n}')
    if not a.keep_build: shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
