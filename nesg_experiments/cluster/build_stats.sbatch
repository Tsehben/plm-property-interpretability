#!/bin/bash
# Build the per-protein SAE statistics cache for one layer (experiments/build_stats.py). Writes only
# $WORK/cache/sae_stats/layerLL_reference.npz, so one job per layer can run side by side:
#   for L in 4 8 12 16 20 24 28 32; do sbatch -p mit_preemptable --requeue --export=ALL,LAYERS=$L cluster/build_stats.sbatch; done
# Download-bound, CPU only, about 7 to 15 minutes per layer. A cached layer is skipped.
#SBATCH -J nesg-stats
#SBATCH -p mit_normal
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --exclude=node2104,node2906
#SBATCH -o build-stats-%j.log
set -euo pipefail
LAYERS=${LAYERS:?set LAYERS, e.g. --export=ALL,LAYERS=24}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
. cluster/env.sh
echo "== job start $(date -u +%FT%TZ): layers=$LAYERS"
python -m experiments.build_stats --layers "$LAYERS"
echo "== job end $(date -u +%FT%TZ)"
