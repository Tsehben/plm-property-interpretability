# Per-residue attribution of the solubility score (layer 33)

Script: `experiments/residue_attribution.py` · Job: `cluster/residue_attribution.sbatch` (Slurm 32036847)
Outputs: `results/residue_attribution/` (TSVs, figures, `run.json`, log)

> **Corrections from later runs (2026-12-07).** Read these before the sections below.
> 1. Part 1's "discordant minus same-label" mismatch-enrichment difference (−0.056) is
>    **not solubility-specific**: shuffled-label probes and random directions give the
>    same value (about −0.06; `results/residue_attribution/robustness/`). Do not report it
>    as a solubility finding.
> 2. Part 2's amino-acid pattern is real and stable across probe settings, but it is a
>    **correlation, not a per-residue mechanism**: amino-acid type explains 18% of the
>    variance of c[r], the protein 38%, context 48% (`results/residue_attribution/variance/`).
>    It partly reflects ESM-2's dominant residue axis (PC1, |r| = 0.68 with solubility's
>    per-amino-acid profile) and is not the hydrophobicity readout (|r| = 0.41).

## In one sentence

The probe judges the protein as a whole: an insoluble protein scores lower along its
entire length, not just where it differs from a soluble relative, and the residues that
push hardest follow textbook biology (charged → soluble, hydrophobic/aromatic → insoluble).

## What the score is

The probe gives each protein one number, its **score** (logistic-regression decision
value): above 0 leans soluble, below 0 leans insoluble, further from 0 = more confident.
It reads the layer-33 ESM-2 embedding averaged over residues, so it splits exactly into
one number per residue:

- `w = coef / scale`, `c[r] = H[r] · w`, `score = mean(c) + const`
- `const = intercept − Σ coef · mean / scale`

**Check (done first):** on 20 proteins, `mean(c) + const` matched the probe's own score
with a largest difference of 0.0016 (float16 rounding); map lengths matched sequence
lengths. `verification.tsv`.

**Caveat:** `H[r]` is contextualised: the model builds each position from the whole
sequence. A high `c[r]` means the representation *at* that position points along the
solubility direction, not that the residue itself causes it.

## Data

Validation split (no test-set maps exist), probe C = 0.001 chosen on training folds.
Pairs share a resolved Pfam family.

- 455 discordant pairs (one soluble, one insoluble)
- 1,076 same-label pairs (control)
- 485 proteins

Alignment: Biopython PairwiseAligner, global, BLOSUM62, gap open −10, extend −0.5.

---

## Part 1 — Family-matched pairs: where does the difference between relatives come from?

### Measure

For each aligned column, the column's share of the score difference is
`c_a[i]/L_a − c_b[j]/L_b`. These shares sum exactly to the score difference.

**Mismatch enrichment** = (share of the total |difference| at mismatched columns) ÷
(share of aligned columns that are mismatches). 1 = no concentration at mismatches.

### Example pair (`example_pair_1.png`, `example_pair_2.png`)

At 42% identity, the soluble member averages −0.12 and the insoluble one −2.18. The two
traces run in parallel; the insoluble one sits ~2 units lower almost everywhere,
including at identical positions.

### All pairs, with the same-label control (`mismatch_enrichment.png`)

| | Discordant | Same-label (control) |
|---|---|---|
| Pairs | 455 | 1,076 |
| Median identity | 0.34 | 0.40 |
| Median mismatch enrichment | 1.08 | 1.12 |

- Median log2 enrichment, discordant − control: **−0.056** (family bootstrap 95% CI
  −0.093 to −0.032; Mann-Whitney p = 5e-13). Mismatches carry the difference slightly
  *less* when solubility differs than when it doesn't.
- Same direction in every identity bin.
- Enrichment rises with identity in both arms. That is a property of alignment, not
  solubility, and is why the control is needed.
- 2 discordant and 36 same-label pairs are identical sequences, so enrichment is
  undefined for them (histogram n = 453 / 1,040).

### Split by similarity (discordant pairs)

Most pairs are not very similar, and with ~50% of positions mismatched the test has
little room to show anything. Near-identical pairs are the informative ones.

| Identity | Pairs | Mismatch share of positions | Mismatch share of score gap | Identical-position share of positions | Identical-position share of score gap | Probe ranks soluble higher |
|---|---|---|---|---|---|---|
| <30% | 106 | 48% | 64% | 18% | 22% | 56% |
| 30–50% | 298 | 50% | 59% | 28% | 28% | 70% |
| 50–70% | 40 | 39% | 45% | 52% | 47% | 55% |
| >70% | 11 | 5% | 9% | 87% | 85% | 55% |

(Shares are medians per pair; computed from `pairs.tsv`, not saved as a separate table.)

In near-identical pairs:

- the few mismatches (5% of positions) carry only 9% of the score gap;
- ~85% comes from positions where both proteins have the same amino acid: a few
  substitutions shift the model's view of the whole protein;
- the probe ranks the soluble member higher in 6 of 11 pairs, close to a coin flip;
- the two 100%-identical pairs with opposite labels differ in score only through extra
  or missing end segments (possibly tags or construct boundaries; not checked).

### Reading

- **Dissimilar pairs:** they differ everywhere, so a spread-out difference is
  unsurprising and says little about which residues matter.
- **Near-identical pairs:** small changes shift the whole representation, and the probe
  mostly fails to separate them. Only 11 pairs, so this is suggestive, not firm.

---

## Part 2 — General: which residues push the score most, across all proteins?

Top and bottom 10% of residues by `c[r]` across the 485 proteins (`positions.tsv`,
`composition_log2_enrichment.tsv`, `top_positions.png`).

| | Top 10% (→ soluble) | Bottom 10% (→ insoluble) | All residues |
|---|---|---|---|
| In a Kyte-Doolittle hydrophobic patch (window 9, ≥ 1.6) | 3% | 17% | 9% |
| Within 20 residues of a terminus | 35% | 12% | 20% |

log2 amino-acid enrichment vs all residues:

- **Toward soluble:** enriched K +1.87, E +1.35, R +0.88, T +0.63, N +0.47; depleted
  F −4.4, W −3.2, Y −3.1, S −2.6, C −2.2, L −2.0.
- **Toward insoluble:** enriched F +1.87, W +1.52, S +1.21, Y +1.19, C +1.08; depleted
  K −5.5, E −4.0, R −2.1.

Disorder and secondary structure: no NESG annotation available; not reported.

### Reading

Charged residues, especially near the ends, push toward soluble; aromatic and
hydrophobic stretches push toward insoluble. This matches solubility biology and the
earlier deletion result that hydrophobicity carries part of the probe's signal.

---

## Is this the model, or an artifact of the probe?

**Solid**

- The decomposition is exact, so the per-residue numbers faithfully describe what the
  probe does.
- The residue pattern matches known biology without the probe being told it.

**Could be the probe, not the model**

- The probe was trained only on averaged embeddings; per-residue values are a side
  effect of that design.
- A probe trained with other settings might give a different per-residue map (not
  tested).
- The charged-vs-hydrophobic split might appear for almost any direction, if it is one
  of the largest axes of variation between residue representations generally.

**Checks that would settle most of it (not yet run)**

1. **Different probe:** retrain with other C / folds; do the per-residue maps agree?
2. **Random directions:** project residues onto norm-matched random directions; does
   the charged-vs-hydrophobic pattern still appear? If yes, it is a general feature of
   the model, not the solubility signal.

## Open items

- Near-identical discordant pairs are too few (11) for a firm claim; in-silico point
  mutants scored by the probe would test "small change → solubility flip" directly.
- Test-set maps don't exist; this used validation pairs.
- Alignment gap settings were chosen to the spec, not copied from the earlier identity
  sweep (that code isn't in this repo).
