# Sourced by setup_engaging.sh and by every job script: work folder, Python env, token.
# Never prints the token. Override WORK before sourcing to put the env and caches elsewhere.
WORK=${WORK:-$( [ -d "$HOME/orcd/pool" ] && echo "$HOME/orcd/pool/nesg" || echo "$HOME/nesg-work" )}
mkdir -p "$WORK"

# The token must be able to read the private dataset PLM-Interp/nesg-esm2-layerwise.
# A dedicated ~/.hf_plm_token wins; otherwise the team token is tried.
TOKEN_FILE=$( [ -s "$HOME/.hf_plm_token" ] && echo "$HOME/.hf_plm_token" || echo "$HOME/.hf_team_token" )
[ -s "$TOKEN_FILE" ] || { echo "Missing token: put it in ~/.hf_plm_token (chmod 600)"; exit 1; }
chmod 600 "$TOKEN_FILE"

export HF_TOKEN_PLM="$(cat "$TOKEN_FILE")"
export HF_HOME="$WORK/hf"            # downloaded SAE weights
export NESG_CACHE="$WORK/cache"      # per-protein SAE statistics (about 150 MB per layer)
export TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1

module load miniforge 2>/dev/null || module load miniforge/24.3.0-0 2>/dev/null || true
# An if, not `[ ... ] && ...`: before the venv exists the test is false, and as the last command of a
# sourced file that false status would end a `set -e` caller without a word.
if [ -x "$WORK/venv/bin/python" ]; then . "$WORK/venv/bin/activate"; fi
