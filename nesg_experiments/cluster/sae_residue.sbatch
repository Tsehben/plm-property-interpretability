#!/bin/bash
# SAE features at the residue level (experiments/sae_residue.py): exact split of the per-residue solubility
# contribution across InterProt features, and hydrophobicity / charge feature ablation with norm-matched
# random and shuffled-selection controls. From ~/plm-property-interpretability/nesg_experiments, after
# residue_attribution has written residues.tsv.gz and pairs.tsv:
#   sbatch -p mit_preemptable --requeue cluster/sae_residue.sbatch
# Reads about 1,100 per-residue maps (needs the HF token) and the cached layer-33 SAE statistics.
# CPU only; expect about 1 hour (360 ablation readouts, each with probe and ridge refits).
#SBATCH -J nesg-sae-residue
#SBATCH -p mit_normal
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=node2104,node2906
#SBATCH -o sae-residue-%j.log
set -euo pipefail
ARGS=${ARGS:-}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
. cluster/env.sh
echo "== job start $(date -u +%FT%TZ): $ARGS"
python -m experiments.sae_residue $ARGS
echo "== job end $(date -u +%FT%TZ)"
