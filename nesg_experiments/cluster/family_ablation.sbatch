#!/bin/bash
# Per-protein ablation of each protein's own Pfam-family SAE features (experiments/family_ablation.py).
# From ~/plm-property-interpretability/nesg_experiments:
#   sbatch cluster/family_ablation.sbatch                              # layer 33
#   sbatch --export=ALL,LAYERS=all cluster/family_ablation.sbatch      # all nine layers
#   LAYERS=16,33 sbatch --export=ALL cluster/family_ablation.sbatch    # a list: set it in the shell first
#                                                                      # (commas cannot go inside --export)
#   sbatch --export=ALL,ARGS="--pfam resolved" cluster/family_ablation.sbatch   # any other option
# CPU only. It reuses the per-protein SAE statistics that sae_ablation caches under $WORK/cache; a layer
# that is not cached yet is built first (10 to 15 minutes of downloads, needs the token), so running
# sae_ablation for the same layers beforehand makes this job short. Use the same --normalisation in both.
# Results: results/family_ablation/ (rsync back to the Mac).
#SBATCH -J nesg-family
#SBATCH -p mit_normal
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=node2104,node2906
#SBATCH -o family-ablation-%j.log
set -euo pipefail
LAYERS=${LAYERS:-33}
ARGS=${ARGS:-}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
. cluster/env.sh
echo "== job start $(date -u +%FT%TZ): layers=$LAYERS $ARGS"
python -m experiments.check_setup
python -m experiments.family_ablation --layers "$LAYERS" $ARGS
echo "== job end $(date -u +%FT%TZ)"
