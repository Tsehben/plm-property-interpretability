"""A small provenance record written next to every result.

`run.json` answers, months later: which settings, which version of this
library, which Hugging Face revisions and which package versions produced the
tables in this folder.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path

from . import paths

PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "torch", "safetensors", "huggingface_hub")


def code_digest() -> str:
    """SHA-256 over the library's source files (changes whenever the code does)."""
    digest = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _versions() -> dict:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return found


def results_folder(name: str) -> Path:
    """`nesg_experiments/results/<name>/`, created if needed."""
    folder = paths.RESULTS / name
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def record(folder, settings: dict) -> Path:
    """Write `run.json` into `folder` and return its path."""
    payload = {
        "written": datetime.datetime.now().isoformat(timespec="seconds"),
        "settings": settings,
        "code_digest": code_digest(),
        "hf_dataset": {"repo": paths.HF_DATASET, "revision": paths.HF_DATASET_REVISION},
        "sae": {"repo": paths.SAE_REPO, "revision": paths.SAE_REVISION},
        "packages": _versions(),
    }
    path = Path(folder) / "run.json"
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")
    return path
