"""Loading the frozen project data.

A protein is identified everywhere by `sha256`, the SHA-256 of its sequence.
Labels are 1 = soluble, 0 = insoluble. `homology_group` is the MMseqs2
component used to keep related proteins in the same split.

Development data (train + validation) loads freely. Test labels load only
through `load_test_cohort`, which records the access (see the project's
test-lock rule in `nesg_primary/TEST_LABEL_EXPOSURE.md`).
"""

from __future__ import annotations

import datetime
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import legacy, paths


# ------------------------------------------------------------- development
@lru_cache(maxsize=1)
def _development() -> pd.DataFrame:
    data, properties, _, _ = legacy.load_inputs()
    out = data.rename(columns={"audit_cluster": "homology_group", "inner_cv_fold": "cv_fold"})
    out = out[["record_id", "sha256", "split", "label", "homology_group", "cv_fold", "length", "sequence"]]
    for name in paths.PROPERTIES:
        out[name] = properties[name].to_numpy()
    return out.reset_index(drop=True)


def load_development() -> pd.DataFrame:
    """The 3,052 development proteins (2,361 train, 691 validation).

    Columns: record_id, sha256, split, label, homology_group, cv_fold, length,
    sequence, and the five properties in `paths.PROPERTIES`. Three sequences
    contain X and have no value for four of the properties.
    """
    return _development().copy()


def load_pfam(kind: str) -> pd.DataFrame:
    """Pfam memberships of development proteins: columns sha256, pfam.

    kind="raw"       every GA-passing hit (4,895 rows). Used by the SAE
                     ablation analysis and the pipeline's property probes.
    kind="resolved"  one family per overlapping clan region (3,580 rows). Used
                     by the within-family probing figures.

    The two differ enough to change which proteins count as sharing a family,
    so the choice is always explicit.
    """
    if kind == "raw":
        _, _, memberships, _ = legacy.load_inputs()
        out = memberships[["sha256", "pfam"]].copy()
    elif kind == "resolved":
        out = pd.read_csv(paths.PFAM_RESOLVED, sep="\t").rename(columns={"key": "sha256"})
    else:
        raise ValueError("kind must be 'raw' or 'resolved'")
    out["pfam"] = out["pfam"].str.split(".").str[0]  # drop any version suffix
    return out.drop_duplicates().reset_index(drop=True)


def families_of(memberships: pd.DataFrame, sha256) -> list[frozenset]:
    """The set of families of each protein in `sha256` (empty if unannotated)."""
    lookup = memberships.groupby("sha256").pfam.agg(frozenset).to_dict()
    return [lookup.get(s, frozenset()) for s in sha256]


# -------------------------------------------------------------- embeddings
@dataclass(frozen=True)
class Embeddings:
    """Mean-pooled ESM-2 650M representations (BOS, EOS and padding excluded).

    sha256  (n,) protein IDs in row order
    layers  (L,) ESM-2 layer numbers
    values  (n, L, 1280) float32
    """

    sha256: np.ndarray
    layers: np.ndarray
    values: np.ndarray

    def rows(self, sha256, layer: int) -> np.ndarray:
        """The (len(sha256), 1280) matrix for one layer, in the order asked for."""
        position = {s: i for i, s in enumerate(self.sha256)}
        missing = [s for s in sha256 if s not in position]
        if missing:
            raise KeyError(f"{len(missing)} proteins are not in the cache, e.g. {missing[0]}")
        column = int(np.flatnonzero(self.layers == layer)[0])
        return self.values[[position[s] for s in sha256], column]


@lru_cache(maxsize=2)
def load_embeddings(which: str) -> Embeddings:
    """Pooled embeddings for which="development" (3,052) or "test" (710)."""
    path = {"development": paths.EMBED_DEV, "test": paths.EMBED_TEST}[which]
    with np.load(path) as z:
        return Embeddings(z["sha256"].astype(str), z["layers"], z["embeddings"].astype(np.float32))


# -------------------------------------------------------------------- test
def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _log_test_access(purpose: str, files) -> None:
    """Append one line per distinct (purpose, file contents) to the access log."""
    entry = {"purpose": purpose, "files": {paths.rel(f): _sha256(f) for f in files}}
    log = paths.TEST_ACCESS_LOG
    if log.exists():
        for line in log.read_text().splitlines():
            previous = json.loads(line)
            if (previous["purpose"], previous["files"]) == (entry["purpose"], entry["files"]):
                return
    entry = {"date": datetime.date.today().isoformat(), **entry}
    with open(log, "a") as handle:
        handle.write(json.dumps(entry) + "\n")


def load_test_pfam(kind: str, purpose: str) -> pd.DataFrame:
    """Pfam memberships of the 710 test proteins: columns sha256, pfam.

    kind="raw"       every GA-passing hit, read from the project's domain table
                     (the same table reproduces the development `raw` memberships
                     exactly, so the two are defined identically).
    kind="resolved"  the families the frozen test analysis resolved.

    Reads no solubility labels, but it is still a new use of the test set, so
    the access is logged with its purpose. Proteins without a family are absent.
    """
    if not purpose or not purpose.strip():
        raise ValueError("State the purpose of this test-set access.")
    test_ids = pd.read_csv(paths.TEST_PFAM, sep="\t", keep_default_na=False, usecols=["key", "resolved_pfams"])
    test_ids = test_ids.rename(columns={"key": "sha256"})
    if kind == "resolved":
        _log_test_access(purpose, [paths.TEST_PFAM])
        table = test_ids.assign(pfam=test_ids.resolved_pfams.str.split(";")).explode("pfam")
        table = table.loc[table.pfam != "", ["sha256", "pfam"]]
    elif kind == "raw":
        _log_test_access(purpose, [paths.TEST_PFAM, paths.DOMAIN_TABLE])
        hits = pd.read_csv(paths.DOMAIN_TABLE, sep="\t", low_memory=False,
                           usecols=["sha256", "pfam", "sequence_score", "sequence_ga", "domain_score", "domain_ga"])
        passes = (hits.sequence_score >= hits.sequence_ga - 1e-7) & (hits.domain_score >= hits.domain_ga - 1e-7)
        table = hits.loc[passes & hits.sha256.isin(test_ids.sha256), ["sha256", "pfam"]]
    else:
        raise ValueError("kind must be 'raw' or 'resolved'")
    return table.drop_duplicates().sort_values(["sha256", "pfam"]).reset_index(drop=True)


def load_test_cohort(purpose: str) -> pd.DataFrame:
    """The 710 held-out test proteins with labels. The access is logged.

    `purpose` says why test labels are needed, e.g. "replot saved figures".
    Test labels must not drive feature selection, tuning or new hypotheses.

    Columns: sha256, label, homology_group, layer_4 ... layer_33 (the saved
    frozen-probe decision scores), pfam_status (unseen_only / seen_only / mixed
    / unannotated, relative to the development families) and resolved_pfams
    (a frozenset of resolved Pfam accessions).
    """
    if not purpose or not purpose.strip():
        raise ValueError("State the purpose of this test-label access.")
    _log_test_access(purpose, [paths.TEST_SCORES, paths.TEST_PFAM])
    scores = pd.read_csv(paths.TEST_SCORES, sep="\t")
    pfam = pd.read_csv(paths.TEST_PFAM, sep="\t", keep_default_na=False).rename(columns={"key": "sha256"})
    out = scores.merge(pfam[["sha256", "pfam_status", "resolved_pfams"]], on="sha256", validate="one_to_one")
    assert len(out) == len(scores) == 710
    out["resolved_pfams"] = out.resolved_pfams.map(lambda s: frozenset(filter(None, s.split(";"))))
    return out
