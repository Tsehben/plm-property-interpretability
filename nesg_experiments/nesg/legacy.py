"""The one bridge to the frozen pipeline code in `nesg_primary/esm_layer_probing`.

The pipeline's own loader checks every development input against its recorded
SHA-256 before returning it. Calling it, instead of re-reading the files, means
new experiments start from exactly the inputs the pipeline validated.

Nothing else is imported from the frozen folder, and nothing is written there
(bytecode caching is switched off for the import).
"""

from __future__ import annotations

import sys

from . import paths


def load_inputs():
    """Return the pipeline's `(data, properties, memberships, catalog)`.

    data         3,052 development proteins: record_id, sha256, split, length,
                 sequence, label (1 = soluble), audit_cluster (homology group),
                 inner_cv_fold.
    properties   the five biochemical descriptors, same row order as `data`.
    memberships  every GA-passing Pfam hit, one row per (protein, family).
    catalog      per-family training support.
    """
    folder = str(paths.PIPELINE)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, folder)
    try:
        import property_inputs  # the frozen module; imports its sibling `common`

        return property_inputs.load_inputs()
    finally:
        sys.path.remove(folder)
        sys.dont_write_bytecode = previous
