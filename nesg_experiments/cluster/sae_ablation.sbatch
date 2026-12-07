#!/bin/bash
# SAE feature ablation and steering (experiments/sae_ablation.py). From
# ~/plm-property-interpretability/nesg_experiments:
#   sbatch cluster/sae_ablation.sbatch                              # layer 33, about 15 min
#   sbatch --export=ALL,LAYERS=all cluster/sae_ablation.sbatch      # all nine layers, about 2 h the first time
#   LAYERS=4,33 sbatch --export=ALL cluster/sae_ablation.sbatch     # a list: set it in the shell first
#                                                                   # (commas cannot go inside --export)
#   sbatch --export=ALL,ARGS="--normalisation biased" cluster/sae_ablation.sbatch   # any other option
# The work is download-bound (about 3,000 small range reads per layer) and needs no GPU, hence the CPU
# partition. To use a GPU node instead:  sbatch -p mit_normal_gpu --gres=gpu:h100:1 cluster/sae_ablation.sbatch
# Each finished layer is cached under $WORK/cache, so a job that is cut off resumes from the next
# layer when you submit the same command again. Results: results/sae_ablation/ (rsync back to the Mac).
#SBATCH -J nesg-sae
#SBATCH -p mit_normal
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=node2104,node2906
#SBATCH -o sae-ablation-%j.log
set -euo pipefail
LAYERS=${LAYERS:-33}
ARGS=${ARGS:-}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
. cluster/env.sh
echo "== job start $(date -u +%FT%TZ): layers=$LAYERS $ARGS"
python -m experiments.check_setup
python -m experiments.sae_ablation --layers "$LAYERS" $ARGS
echo "== job end $(date -u +%FT%TZ)"
