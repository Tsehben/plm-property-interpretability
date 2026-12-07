# NESG solubility in ESM-2: what the experiments show

Summary for discussion, December 2026. All numbers are from `nesg_experiments/results/`;
the script behind each section is named in its heading.

## The question

When a linear probe on ESM-2 650M reads protein solubility, what is it reading?
Three candidates: biophysical properties (hydrophobicity, AGGRESCAN, APR
fraction, signed charge, log length), Pfam family identity, or something else.

## Setup common to everything below

- **Data.** NESG: 3,052 development proteins (2,361 train, 691 validation);
  710 held-out test proteins.
- **Representation.** Mean-pooled ESM-2 650M embeddings at layers 4, 8, 12,
  16, 20, 24, 28, 32, 33 (the layers with InterProt SAEs).
- **Probes.** L2 logistic regression for solubility, ridge for properties;
  regularisation chosen on five frozen, homology-separated training folds.
- **Splits.** Directions and probes come from the training proteins; every
  new result is read out on validation proteins. The test set was used only
  for the frozen figures and the Pfam probe's family annotations (logged in
  `TEST_ACCESS_LOG.jsonl`). No test solubility labels were used for new analyses.
- **Controls.** Every intervention has a matched control, chosen in advance:
  shuffled targets run through the identical procedure, wrong-family edits,
  or random removals matched on the amount of vector removed.

---

## 1. Baseline: solubility and family by layer (`core_figures`, `pfam_probe`)

- **Solubility.** Test AUROC is U-shaped across depth: 0.78 to 0.79 at layers
  4 to 8, a dip to 0.665 at layer 16, then a rise to 0.82 at layers 32 to 33.
- **Family.** Pfam family is linearly readable at every layer: test AUROC
  0.925 at layer 4, then 0.989 to 0.997 from layer 8 to 33 (macro over 18
  families; 21 eligible). There is no dip at 16.
- **Reproduction.** The cluster rerun reproduces the four frozen figures and
  their tables exactly.

**Reading.** The same linear readout reads family almost perfectly at the
layer where solubility dips, so the solubility dip is not a generic failure of
reading out mean-pooled middle layers.

## 2. Within-family solubility (frozen figures; caliper sweep)

- **Within families.** Solubility is still discriminated inside Pfam families:
  test within-family AUROC 0.57 to 0.77 by layer (614 unique pairs, 66 families).
- **Caliper sweep (layer 33).** Matching proteins on hydrophobicity, log length
  or APR fraction removes about 0.02 to 0.035 AUROC beyond a shuffled-property
  band. Signed charge does not; AGGRESCAN is borderline. The balance check
  supports the primary caliper of 0.2 training SD.

## 3. SAE family-feature ablation, layer 33 (`family_ablation`)

Each protein's own family features are removed from its pooled vector, and the
solubility probe is read again.

- **F1 selection** (InterProt's family-detector test). Median 2 features per
  protein. Zero pairs pass on shuffled labels, so the selection is real.
  Family was **not** removed: refit family AP 0.482 → 0.497. Solubility was
  unchanged (0.795 → 0.795).
- **Contrast selection.** It picks every live feature for some family, a
  median of 1,149 per protein. The edit stamps family in: refit family AP
  rises from 0.509 to 0.830. Solubility falls to 0.680, but that reflects
  damage to the representation, not family.

**Reading.** Family was not removed by either selection, so neither
conclusion bears on whether solubility depends on family.

## 4. SAE dose sweep, layer 24 (`family_dose`; cluster)

Features ranked per family on train; top N removed per protein (conditional)
or from everyone (global). Random controls are matched on the share of the
vector removed (norm matching, added after the first runs showed
magnitude-matched controls removing 2 to 4 times too much).

| ranking | what it is | family removed? (global refit AP vs random) | solubility |
|---|---|---|---|
| F1 | InterProt detectors, F1 > 0.7: 1,030 features, max 31 per family | no: 0.744 vs 0.746 (base 0.781) | no loss (0.710 vs null 0.703) |
| f1-all | most family-associated by F1, no threshold | no, where controls are valid (N ≤ 10: 0.707 vs 0.711) | no loss |
| contrast | most elevated inside the family | partly: N=10 0.716 vs 0.747; N=25 0.683 vs 0.767 | **less** loss than random: 0.709 vs 0.675 at N=25 |

- **f1-all is weak evidence.** More (feature, family) pairs pass on shuffled
  labels (26,845) than on real ones (15,399), so most of its list is chance.
- **Conditional removal stamps family in again.** Refit family AP climbs to
  0.86 to 0.94 at large N, which is why the global version is the trustworthy
  check.

**Reading.** SAE features cannot remove family short of destroying the
representation. Where contrast features partly remove it, solubility suffers
less than under an equal-sized random removal.

## 5. Probe directions (`probe_directions`)

One probe per property in the same standardised space as the solubility
probe; all nine layers.

- **Property readability.** Every property is linearly readable: validation
  R² 0.30 to 0.99, lowest in the middle layers (the same U-shape as solubility).
- **Weight cosines.** The solubility probe points against hydrophobicity,
  AGGRESCAN and APR fraction (cosines −0.08 to −0.25, outside the
  shuffled-property null, most negative at layers 20 to 24). Charge and length
  are weak or inconsistent. The cosines depend strongly on regularisation
  (hydrophobicity at layer 33 ranges from −0.02 to −0.30 over the grid).
- **Fair comparison with the labels.** The ratio cov(calibrated P(soluble),
  property) / cov(label, property) is 0.6 to 1.5, with an interval including 1
  for every property at every layer. Within this test, the probe leans on the
  properties about as much as the labels imply, which gives **no evidence
  either way** on its own.
- **Spectrum.** The five property probes span roughly three axes: one shared
  hydrophobicity/AGGRESCAN/APR axis, charge, and length. The first axis takes
  0.40 to 0.51 of the variance, against 0.52 for the property values
  themselves, so the probes are no more merged than the properties are.
- **Families.** 12 to 18 of 21 family-probe cosines lie inside their
  shuffled-membership band. The outliers are mostly negative (54 of 58), and
  their sign tracks each family's solubility enrichment. This is weak
  alignment, not a clean null.

## 6. Which directions carry solubility? (`direction_deletion`)

Two directions are deleted from every embedding: the top solubility
directions (SVD of 108 candidates: 106 within-family soluble-minus-insoluble
differences, the overall difference, and the probe), the top property
directions, or random ones.

| deleted (2 directions) | existing probe | retrained probe |
|---|---|---|
| nothing | 0.73–0.82 | same |
| top-2 solubility directions | drops 0.02–0.11 | drops 0.01–0.07 |
| top-2 property directions | ≈ no change | ≈ no change |
| 2 random directions | no change (95% within ±0.002) | no change |

- **Not concentrated.** The top solubility direction carries only 6 to 10% of
  the candidates' variance. Deleting 20 solubility directions brings the
  retrained AUROC to 0.64 to 0.71, never near chance.
- **Little overlap with the properties.** The top solubility and top property
  directions overlap little (principal-angle cosines 0.12 to 0.30).

## 7. Delete the properties until they are unreadable (`property_deletion`)

Ridge probe directions are deleted iteratively, found on four training folds,
until no probe can predict the properties on the fifth fold. The control runs
the same procedure for the same number of rounds on shuffled properties.

| layer | directions | properties left (val R²) | retrained AUROC: before → after | control mean | lost beyond control |
|---|---|---|---|---|---|
| 4 | 245 | ≤ 0.22 | 0.768 → 0.715 | 0.731 | 0.016 |
| 12 | 130 | ≤ 0.15 | 0.769 → 0.711 | 0.747 | **0.036** |
| 16 | 80 | ≤ 0.25 | 0.736 → 0.698 | 0.729 | **0.031** |
| 24 | 50 | ≤ 0.28 | 0.744 → 0.712 | 0.740 | **0.028** |
| 32 | 110 | ≤ 0.16 | 0.815 → 0.741 | 0.778 | **0.037** |
| 33 | 150 | ≤ 0.12 | 0.806 → 0.716 | 0.775 | **0.059** |

Bold: below every control draw. Layers 8, 20 and 28 lose 0.014 to 0.018,
within the control spread.

- **Placebo.** Deleting signed charge alone costs −0.004 to 0.005 at every layer.
- **Within-family pairs** follow the same pattern, clearest at layers 32 to 33
  (layer 33: 0.656 against 0.718 for the control).
- **Caveat.** The real deletion removes a little more variance than its
  control (15 to 35%, against 11 to 28%).

## 8. Which property matters? (`combination_deletion`, layer 33, 10 controls each)

AUROC lost beyond each deletion's own matched control (base 0.806):

- **Singles.** Hydrophobicity **0.026** (below every control). Charge, length,
  AGGRESCAN and APR fraction: −0.002 to 0.002.
- **Pairs with hydrophobicity.** With charge **0.054**, with APR 0.039, with
  AGGRESCAN **0.036**, with length 0.022.
- **Pairs without hydrophobicity.** −0.001 to 0.009.
- **Leave one out.** All but APR **0.060**, all but AGGRESCAN **0.043**,
  all but charge 0.034, all but length 0.027, all but hydrophobicity **0.016**.

**Reading.** Hydrophobicity is the property the solubility readout depends on.
Charge adds to it once hydrophobicity is gone. AGGRESCAN and APR fraction
cannot substitute for hydrophobicity.

## 9. Can family be deleted from the embedding? (`combination_deletion`)

- **Per-protein reset** (each protein's family centre moved onto the
  non-member centre; layer-33 trial). It stamps family in: refit family AP
  rises from 0.72 to 0.87. Its solubility numbers are uninterpretable.
- **Global deletion until unreadable** (all nine layers). After 6 rounds and
  996 of 1,280 directions removed (67 to 89% of the variance), family is
  still readable on validation at nearly its original level (layer 33: 0.72 →
  0.64; layer 16: 0.79 → 0.77). A shuffled-family control that deletes a
  similar number of directions leaves it just as readable. Solubility also
  survives (layer 33: 0.799 after deletion against 0.806).

**Reading.** Family information is spread through essentially the whole
embedding. Four independent attempts (SAE detectors, SAE contrast features,
per-protein reset, global deletion) agree that it cannot be removed without
destroying the representation, so deletion cannot test whether solubility uses
family.

---

## Overall conclusions

1. **The readout is not the bottleneck.** Family is near-perfectly decodable
   at every layer, including where solubility dips.
2. **The solubility probe uses hydrophobicity.** Removing the properties until
   unreadable costs 0.014 to 0.059 AUROC beyond matched controls, most at the
   final layers, and hydrophobicity drives it. Charge alone does nothing.
3. **The properties are only a small part.** With all five properties
   removed, solubility stays at 0.70 to 0.74 at every layer.
4. **Most of the solubility signal lies in its own directions.** They come
   largely from within-family comparisons and barely overlap the property
   directions. They are spread out, not concentrated in a few directions as
   refusal is in Llama.
5. **Family cannot be removed, so its role cannot be tested by deletion.** The
   evidence that solubility is not simply family is indirect but consistent:
   - solubility is discriminated within families;
   - the solubility directions are built from within-family differences;
   - where SAE contrast features partly remove family, solubility holds up
     better than under random removal.

## Caveats

- **Linear analysis only.** Every intervention edits mean-pooled vectors; ESM
  is never re-run.
- **Validation only.** New results have not been confirmed on the test set
  (no test activation maps exist for the SAE work).
- **Small effects.** Effects are a few AUROC points; the ~690 validation
  proteins limit precision (for example, the covariance-ratio intervals are wide).
- **Thresholds and controls fixed in advance.** Stop rules and N rules use
  properties or controls, never solubility. Norm matching for the SAE controls
  was introduced after the first layer-24 run, and this is recorded.
- **"Deleted" means close to unreadable.** Iterative deletion stops when a
  held-out training fold can no longer predict the property (R² < 0.05); some
  properties remain slightly readable on validation (R² up to about 0.28).
- **SAE sweep coverage.** It ran only at layer 24 (layer 33 for the first
  ablation). The other layers were not swept.

## Open questions for discussion

- Is hydrophobicity's modest but consistent share (largest at layers 32 to 33)
  the headline, or the large residual that is neither property nor family?
- What is in the residual solubility directions? Candidates: other sequence
  properties (composition, disorder, secondary structure), or expression and
  construct effects specific to NESG.
- Should the caliper sweep be ported, so the property-matching and deletion
  results can be shown side by side?
- Is it worth confirming the main property-deletion result on the test set
  once, with a pre-registered layer and N?

## Where things are

| result | folder (`nesg_experiments/results/`) |
|---|---|
| frozen figures check | `core_figures/` |
| family probe by layer | `pfam_probe/` |
| SAE family ablation, layer 33 | `family_ablation/` |
| SAE dose sweep, layer 24 | `family_dose/{f1,f1-all,contrast}/layer24/` |
| probe directions | `probe_directions/` |
| direction deletion (bar plot) | `direction_deletion/` |
| property deletion | `property_deletion/` |
| property combinations, family deletion | `combination_deletion/` |

The caliper sweep figures are in the frozen pipeline:
`nesg_primary/results/final_test_three_figures_v1/07c_caliper_sweep_layer33.png`
and `07d_caliper_balance.png`.
