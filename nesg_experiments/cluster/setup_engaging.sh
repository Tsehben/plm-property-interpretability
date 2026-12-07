#!/bin/bash
# One-time setup on the Engaging LOGIN node (no GPU needed): Python env, tests, access checks.
# Run from ~/plm-property-interpretability/nesg_experiments after copying the project up:
#   bash cluster/setup_engaging.sh
# Safe to re-run. Never prints the HF token.
set -euo pipefail
cd "$(dirname "$0")/.."
. cluster/env.sh

command -v uv >/dev/null || command -v conda >/dev/null || { echo "No miniforge module: run 'module avail miniforge'"; exit 1; }
# A Python 3.12 venv (uv, shipped with miniforge, downloads 3.12 if needed).
if [ -x "$WORK/venv/bin/python" ] && ! "$WORK/venv/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
  rm -rf "$WORK/venv"
fi
if [ ! -x "$WORK/venv/bin/python" ]; then
  if command -v uv >/dev/null; then uv venv --seed --python 3.12 "$WORK/venv"
  else conda create -y -q -p "$WORK/py312" python=3.12 && "$WORK/py312/bin/python" -m venv "$WORK/venv"; fi
fi
. "$WORK/venv/bin/activate"
python --version
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -c "import numpy, pandas, sklearn, scipy, torch, safetensors, huggingface_hub as h; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'sklearn', sklearn.__version__, 'scipy', scipy.__version__, 'torch', torch.__version__, 'hub', h.__version__)"

# Offline tests: the library against the saved tables, and the SAE stack on synthetic inputs.
python -m pytest -q -x tests -p no:cacheprovider

# Inputs in place, token can read the private dataset, SAE downloads. Fails here, not inside a job.
python -m experiments.check_setup

# End-to-end CPU check: regenerates the four probing figures and asserts them against the saved tables.
python -m experiments.core_figures > /dev/null && echo "core_figures: reproduced the saved tables"

# The SAE job is download-bound and needs no GPU. Say which partition to submit to.
if sinfo -h -p mit_normal >/dev/null 2>&1 && [ -n "$(sinfo -h -p mit_normal)" ]; then
  echo "partition mit_normal exists: sbatch cluster/sae_ablation.sbatch"
else
  echo "no mit_normal partition here: sbatch -p mit_normal_gpu --gres=gpu:h100:1 cluster/sae_ablation.sbatch"
fi
echo "WORK=$WORK  (pass the same WORK to sbatch if you changed it)"
echo "setup done"
