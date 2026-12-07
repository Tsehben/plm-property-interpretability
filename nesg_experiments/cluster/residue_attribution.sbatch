#!/bin/bash
# Per-residue decomposition of the solubility score (experiments/residue_attribution.py). From
# ~/plm-property-interpretability/nesg_experiments:
#   sbatch -p mit_preemptable --requeue cluster/residue_attribution.sbatch
#   sbatch -p mit_preemptable --requeue --export=ALL,ARGS="--pfam raw" cluster/residue_attribution.sbatch
# Reads one layer of about 485 per-residue maps (needs the HF token), CPU only, about 10 minutes.
# It checks the decomposition first and stops, writing only verification.tsv, if it does not hold.
# Then splits the variance of c[r] into amino acid, protein and context (experiments/residue_variance.py).
#SBATCH -J nesg-residue
#SBATCH -p mit_normal
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --exclude=node2104,node2906
#SBATCH -o residue-attribution-%j.log
set -euo pipefail
ARGS=${ARGS:-}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
. cluster/env.sh
echo "== job start $(date -u +%FT%TZ): $ARGS"
python -c "import Bio" 2>/dev/null || pip install -q "biopython>=1.83"
python -m experiments.residue_attribution $ARGS
python -m experiments.residue_variance
echo "== job end $(date -u +%FT%TZ)"
