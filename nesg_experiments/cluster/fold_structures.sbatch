#!/bin/bash
# ESMFold structures for the residue-attribution proteins (experiments/fold_structures.py), then the
# residue-vs-structure analysis (experiments/residue_structure.py). From
# ~/plm-property-interpretability/nesg_experiments, after residue_attribution has written residues.tsv.gz:
#   sbatch cluster/fold_structures.sbatch
# One GPU, about 485 proteins; expect well under an hour plus a one-off ~3 GB model download.
# PDBs go to $NESG_CACHE/esmfold/ and finished proteins are skipped, so resubmitting resumes.
#SBATCH -J nesg-fold
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -t 03:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --exclude=node2104,node2906
#SBATCH -o fold-structures-%j.log
set -euo pipefail
ARGS=${ARGS:-}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
. cluster/env.sh
echo "== job start $(date -u +%FT%TZ): $ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import transformers; from transformers import EsmForProteinFolding" 2>/dev/null || pip install -q "transformers>=4.40"
python -c "import pydssp, einops" 2>/dev/null || pip install -q pydssp einops
python -c "import Bio" 2>/dev/null || pip install -q "biopython>=1.83"
python -m experiments.fold_structures $ARGS
python -m experiments.residue_structure
echo "== job end $(date -u +%FT%TZ)"
