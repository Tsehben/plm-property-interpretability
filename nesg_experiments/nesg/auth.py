"""The Hugging Face token for the private dataset `PLM-Interp/nesg-esm2-layerwise`.

Read from the environment only, and never printed: HF_TOKEN_PLM (the name the
frozen pipeline uses), else HF_TOKEN. On the cluster the job scripts in
`cluster/` export it from a token file in your home directory.
"""

from __future__ import annotations

import os


def hf_token() -> str:
    for name in ("HF_TOKEN_PLM", "HF_TOKEN"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    raise RuntimeError(
        "No Hugging Face token in the environment. Export HF_TOKEN_PLM (the cluster job "
        "scripts do this from ~/.hf_plm_token or ~/.hf_team_token)."
    )
