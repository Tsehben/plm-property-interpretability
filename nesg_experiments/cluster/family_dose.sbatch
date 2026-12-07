#!/bin/bash
# Dose sweep of family-feature ablation (experiments/family_dose.py). From
# ~/plm-property-interpretability/nesg_experiments:
#   sbatch -p mit_preemptable --requeue cluster/family_dose.sbatch                                  # layer 24 sweep
#   sbatch -p mit_preemptable --requeue --export=ALL,ARGS="--ranking f1-all" cluster/family_dose.sbatch    # the other claim
#   for L in 4 8 12 16 20 28 32 33; do sbatch -p mit_preemptable --requeue --export=ALL,LAYERS=$L,ARGS="--n chosen:24" cluster/family_dose.sbatch; done
#   (add --ranking f1-all inside ARGS for that ranking: ARGS="--ranking f1-all --n chosen:24")
# Each ranking and layer writes its own folder, results/family_dose/<ranking>/layerLL/, so jobs can run
# side by side. Needs the layer's SAE statistics cache (cluster/build_stats.sbatch); builds it if missing.
#SBATCH -J nesg-dose
#SBATCH -p mit_normal
#SBATCH -t 06:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --exclude=node2104,node2906
#SBATCH -o family-dose-%j.log
set -euo pipefail
LAYERS=${LAYERS:-24}
ARGS=${ARGS:-}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
. cluster/env.sh
echo "== job start $(date -u +%FT%TZ): layers=$LAYERS $ARGS"
python -m experiments.family_dose --layers "$LAYERS" $ARGS
echo "== job end $(date -u +%FT%TZ)"
