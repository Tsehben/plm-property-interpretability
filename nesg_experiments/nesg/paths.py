"""Every file location and external pin, in one place.

Nothing else in `nesg` contains a path, a Hugging Face repo name or a revision.
If something moves, change it here.

The project root is the nearest parent folder that contains both
`nesg_primary` and `nesg_experiments`, on the Mac and on the cluster alike
(override with the environment variable NESG_PROJECT_ROOT). Large intermediates
go to NESG_CACHE if it is set, which the cluster job scripts point at the work
folder, and otherwise to `nesg_experiments/cache`.
"""

from __future__ import annotations

import os
from pathlib import Path

def _find_root() -> Path:
    env = os.environ.get("NESG_PROJECT_ROOT")
    if env:
        return Path(env)
    for parent in Path(__file__).resolve().parents:
        if (parent / "nesg_primary").is_dir() and (parent / "nesg_experiments").is_dir():
            return parent
    raise RuntimeError("Project root not found. Set NESG_PROJECT_ROOT to the repo folder.")


PROJECT_ROOT = _find_root()

# ------------------------------------------------- frozen legacy (read only)
# Never write code into these folders: the pipeline's Hugging Face cache keys
# are hashes of the script files.
LEGACY = PROJECT_ROOT / "nesg_primary"
PIPELINE = LEGACY / "esm_layer_probing"          # scripts + data/ of the frozen pipeline
LEGACY_RESULTS = LEGACY / "results"
DEV_RESULTS = LEGACY_RESULTS / "unified_development_analysis"
TEST_RESULTS = LEGACY_RESULTS / "final_test_three_figures_v1"

# Pfam hits (GA-passing) for every NESG protein, development and test alike. The
# frozen test analysis resolved its test families from this table.
DOMAIN_TABLE = PROJECT_ROOT / "dataset_comparison" / "results" / "domains_with_clans.tsv.gz"

# development inputs
PFAM_RAW = PIPELINE / "data" / "pfam_memberships.tsv"            # every GA-passing hit
PFAM_RESOLVED = DEV_RESULTS / "pfam_primary_memberships.tsv"     # after clan-overlap resolution

# saved development (validation) outputs of the frozen pipeline
DEV_PFAM_PROBE = DEV_RESULTS / "pfam_membership_probe_summary.tsv"   # family probes, all 33 layers
FAMILY_CATALOG = PIPELINE / "data" / "uncontrolled" / "family_catalog.tsv"

# pooled ESM-2 embeddings, nine layers, one row per protein
EMBED_DEV = TEST_RESULTS / "embedding_cache" / "original_development_9layers.npz"
EMBED_TEST = TEST_RESULTS / "embedding_cache" / "test_9layers.npz"

# saved test-set outputs (the record the clean code is checked against)
TEST_SCORES = TEST_RESULTS / "test_solubility_scores.tsv"
TEST_PFAM = TEST_RESULTS / "test_pfam_novelty_membership.tsv"
TEST_SOL_AUROC = TEST_RESULTS / "test_solubility_auroc.tsv"
TEST_SOL_NOVELTY = TEST_RESULTS / "test_solubility_by_family_novelty.tsv"
TEST_WITHIN = TEST_RESULTS / "test_within_pfam_by_family_novelty.tsv"
TEST_WITHIN_SUPPORT = TEST_RESULTS / "test_within_pfam_by_family_novelty_support.tsv"
TEST_PROPERTY_MAE = TEST_RESULTS / "test_property_mae_by_family_novelty.tsv"
TEST_CONDITIONAL = TEST_RESULTS / "conditional_auroc_results.tsv"
TEST_CONDITIONAL_SUPPORT = TEST_RESULTS / "conditional_auroc_support.tsv"

# ------------------------------------------------------------ new workspace
EXPERIMENTS = PROJECT_ROOT / "nesg_experiments"
RESULTS = EXPERIMENTS / "results"                # one subfolder per notebook, tracked in git
CACHE = Path(os.environ.get("NESG_CACHE", EXPERIMENTS / "cache"))   # large intermediates, not in git
SAE_LEGACY_REFERENCE = EXPERIMENTS / "data" / "sae_ablation_legacy_reference.tsv"
TEST_ACCESS_LOG = EXPERIMENTS / "TEST_ACCESS_LOG.jsonl"

# ------------------------------------------------------------- Hugging Face
HF_DATASET = "PLM-Interp/nesg-esm2-layerwise"    # private dataset; needs a token (see auth.py)
HF_DATASET_REVISION = "52f597b21344bbcc37d9b61b054b11ca78c1bfa2"
MAP_PREFIX = "esm_stage1/full_maps_float16_v1/"  # per-residue maps, train + validation only
SAE_REPO = "liambai/InterProt-ESM2-SAEs"
SAE_REVISION = "3ded2e51641df84d6b89f25430874e3a8eb42c24"
SAE_FILE = "esm2_plm1280_l{layer}_sae4096.safetensors"

# ---------------------------------------------------------------- constants
LAYERS = (4, 8, 12, 16, 20, 24, 28, 32, 33)      # ESM-2 layers that have an InterProt SAE
PROPERTIES = ("hydrophobicity", "charge_proxy", "log_length", "aggregation_Na4vSS", "apr_fraction")
PROPERTY_LABELS = {
    "hydrophobicity": "Hydrophobicity",
    "charge_proxy": "Signed charge",
    "log_length": "Log sequence length",
    "aggregation_Na4vSS": "AGGRESCAN Na4vSS",
    "apr_fraction": "APR fraction",
}


def rel(path) -> str:
    """A path relative to the project root, for printing and run records."""
    try:
        return str(Path(path).relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def check() -> bool:
    """Print which inputs are present; return True if none is missing."""
    items = {
        "frozen pipeline": PIPELINE,
        "raw Pfam memberships": PFAM_RAW,
        "resolved Pfam memberships": PFAM_RESOLVED,
        "development embeddings": EMBED_DEV,
        "test embeddings": EMBED_TEST,
        "saved test scores": TEST_SCORES,
        "saved test Pfam status": TEST_PFAM,
    }
    width = max(map(len, items))
    for name, path in items.items():
        print(f"  {'ok  ' if path.exists() else 'MISS'} {name:<{width}}  {rel(path)}")
    return all(path.exists() for path in items.values())
