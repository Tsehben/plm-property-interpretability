# NESG experiments

Everything downstream of the frozen NESG pipeline, as plain Python scripts that
run on the MIT Engaging cluster (and, for the CPU-only ones, on the Mac):

```
nesg/          the library: data loading, probes, metrics, SAE features, interventions
experiments/   one script per experiment; each writes to results/<name>/
cluster/       cluster setup and SLURM job scripts
results/       small tables, figures and run.json per experiment (tracked in git)
data/          small reference inputs (the original SAE notebook's printed numbers)
tests/         offline tests
docs/          index of the frozen legacy notebooks
```

`../nesg_primary/` is the frozen pipeline with its original Colab notebooks. It
is read from here and never edited; see [docs/LEGACY_INDEX.md](docs/LEGACY_INDEX.md).

## Running on the cluster

You run every `ssh`, `rsync` and `sbatch` yourself (Kerberos password + Duo).

**1. Copy the project up** (from the repo root on the Mac; about 300 MB the first time):

```bash
rsync -avR --exclude '.git' --exclude '__pycache__' --exclude 'cache' --exclude '.DS_Store' nesg_primary nesg_experiments dataset_comparison/results/domains_with_clans.tsv.gz hoicheun@orcd-login.mit.edu:~/plm-property-interpretability/
```

**2. One-time setup** (on the login node):

```bash
cd ~/plm-property-interpretability/nesg_experiments && bash cluster/setup_engaging.sh
```

It builds a Python 3.12 environment under `$WORK` (`~/orcd/pool/nesg`, or
`~/nesg-work` if there is no pool folder), runs the
tests, checks that the token can read the private dataset, regenerates the four
probing figures as an end-to-end check, and tells you which partition to use.

The token must be able to read `PLM-Interp/nesg-esm2-layerwise`. Put it in
`~/.hf_plm_token` (`chmod 600`); if that file is absent, `~/.hf_team_token` is tried.

**3. Submit**:

```bash
sbatch cluster/sae_ablation.sbatch
```

Options are in the header of [cluster/sae_ablation.sbatch](cluster/sae_ablation.sbatch)
(all nine layers, a GPU node, extra arguments). Check with `squeue -u $USER`; the
log is `sae-ablation-<jobid>.log`.

**4. Copy results back** (on the Mac, from the repo root):

```bash
rsync -av hoicheun@orcd-login.mit.edu:~/plm-property-interpretability/nesg_experiments/results/ nesg_experiments/results/
```

## Experiments

Run from `nesg_experiments/`. Each prints what it found and writes its tables,
figures and a `run.json` (settings, code digest, package versions) to `results/<name>/`.

| command | what it does | needs |
|---|---|---|
| `python -m experiments.check_setup` | preflight: inputs, token, dataset access, SAE download | seconds; `--offline` skips Hugging Face |
| `python -m experiments.core_figures` | the four held-out-test probing figures, asserted against the saved tables | CPU, under a minute, no network |
| `python -m experiments.pfam_probe` | Pfam-family probes by layer with the solubility probe's recipe, overlaid on the solubility curve; asserted against the pipeline's saved validation table | CPU, about a minute, no network |
| `python -m experiments.sae_ablation --layers 33` | SAE feature ablation and steering against a random-feature null; feature leaderboard | token; 10 to 15 min per layer the first time, seconds once cached |
| `python -m experiments.family_ablation --layers 33` | removes each protein's own Pfam-family SAE features (chosen on train two ways) and re-reads the solubility probe on validation, with a shuffled-label control, a held-out check that family was removed, and a matched random null | the layer's cached SAE statistics (built if missing: token, 10 to 15 min); then a few minutes on CPU |
| `python -m experiments.build_stats --layers 24` | builds one layer's per-protein SAE statistics cache and nothing else (safe to run one job per layer side by side) | token; 7 to 15 min per layer |
| `python -m experiments.family_dose --layers 24` | dose sweep: removes the top N family features per family (N = 2 ... 1000), conditional and global ablation with magnitude-matched random controls; chooses the N to report from norm removed and the controls only; `--summarise` plots removability by layer | the layer's cached SAE statistics; CPU |

`python -m experiments.sae_ablation --help` lists its settings. Its docstring
explains Part A (reproducing the original notebook's printed numbers) and Part B
(the version to build on).

`experiments/family_ablation.py` starts with the order in which to read its
output; the job script is [cluster/family_ablation.sbatch](cluster/family_ablation.sbatch).

## Adding an experiment

1. Create `experiments/my_experiment.py` with a `main()`; copy the shape of
   `sae_ablation.py` (argparse settings, `out = runs.results_folder("my_experiment")`,
   finish with `runs.record(out, vars(args))`).
2. If it needs the cluster, copy `cluster/sae_ablation.sbatch` and change the
   last `python -m` line.
3. `rsync` up, `sbatch`, `rsync` results back.

## Library

| module | use it for |
|---|---|
| `paths` | every file location, Hugging Face repo and pinned revision. Nothing else contains a path |
| `data` | `load_development()`, `load_pfam("raw" or "resolved")`, `families_of()`, `load_embeddings()`, `load_test_cohort(purpose)`, `load_test_pfam(kind, purpose)` |
| `probes` | `fit_probe(X, y, C)`: the standardise-then-logistic probe; `fit_probe_cv` chooses C on the frozen folds as the pipeline did |
| `metrics` | `auroc`, `within_family_pairs`, `within_family_summary`, `group_bootstrap` |
| `maps` | `MapStore().read_layer(sha256, layer)`: one layer of a per-residue map from Hugging Face |
| `sae` | `load(layer)`, `encode`, `decode` for the InterProt SAEs |
| `features` | `layer_stats(layer, sha256)`: per-protein SAE statistics, cached |
| `selection` | `score_table(...)`: every feature scored under every criterion; `top_features(table, criterion, n)` |
| `interventions` | `prepare`, `ablate`, `steer`, `random_null`, `compare` |
| `family_features` | which features carry a Pfam family: `f1_table` (InterProt's test), `contrast_table`, `family_map`, `coverage` |
| `conditional` | per-protein ablation of a protein's own family features: `run`, `draw_matched`, `family_readout` (held-out check that family was removed), `dose_response` |
| `plotting`, `runs`, `auth` | figure style and saving; `run.json` records; the token (from the environment) |
| `legacy` | the one bridge to the frozen pipeline's validated loaders |

Each module's docstring explains its conventions; start with `features.py` and
`interventions.py` for the SAE work.

## Conventions

- **Proteins are identified by `sha256`** (of the sequence). Labels: 1 = soluble.
- **Select on train, read out on validation.** Per-residue maps exist for
  train and validation only, so SAE experiments never touch test proteins.
- **Test labels** load only through `data.load_test_cohort(purpose)`, which
  appends to `TEST_ACCESS_LOG.jsonl`. Use it to reproduce saved results, not
  to choose features, tune, or form new hypotheses.
- **Pfam memberships come in two kinds** and the choice is always explicit:
  `raw` (every GA-passing hit; used by the SAE analysis) and `resolved` (one
  family per overlapping clan region; used by the within-family probing figures).
- **Results** in `results/<name>/` are small and tracked in git. Large
  intermediates go to `$NESG_CACHE` (`$WORK/cache` on the cluster, `cache/` on
  the Mac) and are not.

## Tests

```bash
python -m pytest tests -p no:cacheprovider
```

Offline, a few seconds. `test_core.py` checks the library against the saved
test-set tables; `test_sae_stack.py` exercises the SAE modules on synthetic
inputs with a fake Hugging Face session. `test_family_ablation.py` runs the
family-feature selection, the per-protein ablation and the whole
`family_ablation` experiment on a synthetic cohort where the answer is known.
