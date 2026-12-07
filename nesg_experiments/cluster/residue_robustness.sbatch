#!/bin/bash
# Robustness of the per-residue decomposition: other probes, shuffled-label probes, random directions (experiments/residue_robustness.py). From
# ~/plm-property-interpretability/nesg_experiments:
#   sbatch -p mit_preemptable --requeue cluster/residue_robustness.sbatch
# Reads one layer of about 485 per-residue maps (needs the HF token), CPU only, about 20-30 minutes (~265 directions, incl. refitting the property and family probes).
#SBATCH -J nesg-residue-robust
#SBATCH -p mit_normal
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --exclude=node2104,node2906
#SBATCH -o residue-robustness-%j.log
set -euo pipefail
ARGS=${ARGS:-}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
. cluster/env.sh
echo "== job start $(date -u +%FT%TZ): $ARGS"
python -c "import Bio" 2>/dev/null || pip install -q "biopython>=1.83"
python -m experiments.residue_robustness $ARGS
echo "== job end $(date -u +%FT%TZ)"
