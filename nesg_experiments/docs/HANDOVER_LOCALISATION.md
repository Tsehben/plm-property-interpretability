# Handover: per-residue analysis for subcellular localisation (EX vs CY)

Branch `NESG-analysis`, folder `nesg_experiments/`. Written 2026-12-07.

## Why this matters for the talk

Slide 10 sets up two properties that should look different: solubility (spread
along the chain) and localisation (a short N-terminal signal peptide). On the
solubility side we now have the per-residue result: the probe reads the whole
protein, and the score gap between soluble and insoluble proteins is **not**
concentrated at either end. If localisation shows the opposite, a clear
N-terminal pile-up, it shows the method finds a local cue when one exists.
That turns "solubility is diffuse" into a finding rather than a blind spot.

## In priority order

| # | What | Needs | Script |
|---|---|---|---|
| 1 | Per-residue contributions and the N-terminal enrichment number | per-residue ESM-2 maps for your proteins | `experiments/localisation_residue.py` (steps 0–3) |
| 2 | The intermediate property, N-terminal hydrophobicity (`h_max`, `h_len` from your `nterminal.py`): decodable? used by the probe? deleted? hidden by matching? Plus N-terminal composition deletion | same run | same script (steps 4–6) |
| 3 | 3D colouring of one or two secreted proteins | ESMFold structures | adapt `experiments/fold_structures.py` (optional) |
| 4 | SAE features at the residue level | SAE layer (32), adaptation | `experiments/sae_residue.py` (NESG-wired; see below) |

Steps 1 and 2 are one command. It takes minutes on a laptop once the maps exist.
Your `nterminal.py` is in the repo unchanged as `experiments/nterminal.py`, so both tracks
use one definition of the property.

---

## 1–2. `experiments/localisation_residue.py`

Written for your data: it reads no NESG files.

### Inputs

**`--table`**: a TSV with one row per protein.

| column | meaning |
|---|---|
| `id` | matches the map file name `<id>.npy` |
| `sequence` | the residues the map covers. **Truncate to 1,022** if your pooling used `L = min(len, 1022)` |
| `label` | 1 = EX, 0 = CY |
| `split` | `train` (P1+P2) or `eval` (P4). **Leave P0 out of the table entirely** |
| `group` | your 30%-identity cluster id (folds and bootstrap) |
| `family` | Pfam IDs, `;`-separated (optional; enables the within-family pairs) |

**`--maps`**: a folder of `<id>.npy` files, each of shape `(residues, 1280)`.
- **One layer:** 32. Layer 32 is the one with an InterProt SAE, and your report shows it matches layer 31 at C = 1e-4.
- **Residues 1..L only:** no `<cls>` or `<eos>` rows.
- **These must be the exact vectors whose mean your probe reads.** Step 0 checks this.

**`--C`**: `1e-4`, your grouped-CV choice.

### Command

From `nesg_experiments/`:

```bash
python -m experiments.localisation_residue --table deeploc_ex_cy.tsv --maps maps_L32/ --C 1e-4 --out results/localisation_residue
```

### What it does

- **Step 0: verify.** Checks that `mean_r(H[r]·w) + const` equals the probe's score to within 1e-6. If not, it stops.
- **Step 1: per-residue contributions.** `c[r] = H[r]·w`, saved to `residues.tsv.gz`. Then two outputs:
  - **Positional profile:** mean c by position from the N-terminus and from the C-terminus, per class (`positional_profile.png`).
  - **N-terminal enrichment:** the share of the EX − CY score gap carried by the first 30 residues, divided by the share of residues that are in the first 30. A value of 1 means no concentration. The same number is computed for the last 30, with group-bootstrap intervals.
- **Step 2: extreme residues.** For the top and bottom 10% of residues: amino-acid enrichment, hydrophobic patches, and terminal share.
- **Step 3: within-family pairs.** Only runs if `family` is given. Same-family EX/CY pairs are aligned and the score gap is split into matched, mismatched and gap columns, with same-label pairs as the control.
- **Step 4: deletion.**
  - **What is deleted:** the directions that read the amino-acid composition of the first 30 residues. They are found by iterative ridge on training folds 1–4, stopping when held-out R² on fold 0 falls below 0.05.
  - **Readout:** the probe is refit on the edited training vectors and scored on P4.
  - **Controls:**
    - 5 draws with the same number of rounds on shuffled targets;
    - a **placebo** that deletes the *last* 30 residues' composition the same way.

- **Steps 5–6: the intermediate property.** This is the same tier as hydrophobicity on
  the solubility slides. It uses `h_max` and `h_len` from `nterminal.py` (region 40,
  window 9), and the placebo is the same features read from the C-terminal end. For each:
  - **decodable?** A ridge model predicts it from the pooled vector. Alpha is chosen by
    grouped CV on train and scored as R² on P4.
  - **used by the probe?** The cosine between the property's ridge direction and the probe
    weight, against 20 shuffled-target fits.
  - **deleted:** as in step 4, for `h_max`, `h_len` and both together. The probe is refit
    and compared with shuffled targets and the C-terminal placebo. (Slide 20's analogue.)
  - **hidden by matching:** the probe's EX vs CY pair AUROC over pairs whose property
    differs by less than a caliper (0.05–2 SD), against all pairs. (Slide 16's analogue,
    "matching on hydrophobicity costs 0.02–0.035".)

### Reading key (fixed before looking; please don't change it after seeing results)

- **N-terminal cue present:** N-terminal enrichment > 1.5, its interval above 1, and above the C-terminal enrichment.
- **Deletion matters:** after deleting the N-terminal directions, refit P4 AUROC is at least 0.02 below every shuffled draw and below the C-terminal placebo.
- **Property decodable:** P4 R² of at least 0.3. Below that, the property's deletion isn't interpretable.
- **Property used:** |cosine| above every shuffled-target fit.
- **Property deletion matters:** the same rule as for composition deletion.
- **Hiding matters:** at the 0.25 SD caliper, the matched-pair AUROC is at least 0.02 below the all-pairs AUROC, with its interval above 0, and the cost is larger than the placebo's.

### The solubility numbers to compare against

Same measure, k = 30, on the 485 NESG validation proteins in shared-family pairs, layer 33:

| | Enrichment [95% group bootstrap] |
|---|---|
| first 30 residues | 1.04 [0.85, 1.28] |
| last 30 residues | 1.11 [0.86, 1.38] |

So for solubility, neither end carries more than its share of the soluble − insoluble score gap.

### What to send back

The output folder and the printed log. Key files: `terminal_enrichment.tsv`, `positional_profile.png`,
`nterminal_property.tsv`, `nterminal_property_deletion.tsv`, `nterminal_property_matching.tsv`
and `run.json`. Report the verification first, then the reading-key lines.

---

## 3. 3D colouring (optional)

- `experiments/fold_structures.py` folds proteins with ESMFold. It needs a GPU and the `transformers`, `pydssp` and `einops` packages.
- Pass `--residues <your out>/residues.tsv.gz` (from step 1) and `--pdb-folder <somewhere>`. Its feature table is still written under `results/residue_attribution/structure/`, so move it afterwards, or change `out` in `main()`.
- For colouring, write each residue's `c` into the B-factor column of its PDB. Then open the file in ChimeraX, PyMOL or the Mol* web viewer and colour by B-factor.
- One clearly secreted protein next to one cytoplasmic protein is enough for a slide. It's an illustration, not evidence.

## 4. SAE at the residue level (RQ4)

`experiments/sae_residue.py` is the NESG version. It is tested on fake data only and hasn't run on real data yet. Its docstring has the full design.

- **Part 1:** an exact split of `c[r]` across the 4,096 InterProt features.
- **Part 2:** global ablation of features selected by how their per-residue firing tracks a residue property, with norm-matched random and shuffled-selection controls, and a positive control.

To adapt it for localisation:

- **Layer:** use 32, since InterProt has no layer-31 SAE.
- **Data loading:** replace the NESG loading at the top of `main()` (`data.load_development`, the pooled embeddings, `maps.MapStore`) with your table and maps.
- **Selection property:** use "is within the first 30 residues" (or signal-peptide-like N-terminal composition) instead of hydrophobicity and charge.
- **Cache:** the per-protein SAE statistics cache (`nesg/features.py`) is built by streaming every map once. Build it for your proteins with `features.layer_stats(32, ids, store=<your map reader>)`. The reader needs a `read_layer(id, layer)` method.

## Conventions this matches

- **Same as NESG:** StandardScaler + L2 logistic probe; the residue decomposition `w = coef / scale`, `const = intercept − Σ coef·mean/scale`.
- **Differences already in your parity report:**
  - Pfam IDs without clan resolution;
  - greedy 30% clusters;
  - development split (P4) instead of a held-out test set.

## What we found for solubility (context, layer 33)

- **The insoluble member of a pair scores lower along its whole length,** not at the positions where it differs from its soluble relative.
- **Amino acid type explains 18% of the variance of `c[r]`.** The protein explains 38%, context 48%. The charged → soluble, aromatic → insoluble pattern is real but correlational.
- **The per-residue pattern is stable across probe settings.** It partly matches ESM-2's dominant residue axis and is not the hydrophobicity readout.
- **Details:** `docs/RESIDUE_ATTRIBUTION.md`; read the correction note at the top first.

**Caveat for everything here:** H[r] is contextualised by the whole sequence. A high `c[r]` means the representation at r points along the probe direction, not that the residue itself causes the label.
