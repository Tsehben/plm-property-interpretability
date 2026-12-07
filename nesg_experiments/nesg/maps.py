"""Per-residue ESM-2 activation maps stored on Hugging Face.

One safetensors file per development protein (train and validation only; no
test maps exist):

    esm_stage1/full_maps_float16_v1/proteins/<sha256>.safetensors
    tensor "activations", float16, shape (33, residues, 1280)

Index 0 along the first axis is ESM-2 layer 1, so layer L is slice L - 1.
Residues only: no BOS, EOS or padding.

A whole file is about 19 MB; one layer of it about 0.5 MB. `MapStore` reads a
single layer with an HTTP range request. The first read of a protein also
fetches the file header to learn where the data starts; that offset is kept in
`map_index.json` in the cache folder, so every later read of that protein is one request.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time

import numpy as np

from . import auth, paths

WIDTH = 1280
N_LAYERS = 33
RETRY_STATUS = (429, 500, 502, 503, 504)


class MapStore:
    """Read single layers of per-residue maps.

    revision  dataset commit to read from (pinned by default, so results do
              not change if the dataset is updated).
    session   anything with a requests-style `get(url, headers=, timeout=)`;
              tests pass a fake one.
    """

    def __init__(self, revision: str = paths.HF_DATASET_REVISION, session=None, index_path=None):
        self.revision = revision
        self.base = f"https://huggingface.co/datasets/{paths.HF_DATASET}/resolve/{revision}/{paths.MAP_PREFIX}proteins/"
        self._session = session
        self._local = threading.local()
        self._lock = threading.Lock()
        self.index_path = paths.CACHE / "map_index.json" if index_path is None else index_path
        self.index: dict[str, list] = {}
        if self.index_path.exists():
            saved = json.loads(self.index_path.read_text())
            if saved.get("revision") == revision:
                self.index = saved["proteins"]

    # ------------------------------------------------------------ plumbing
    def _http(self):
        if self._session is not None:
            return self._session
        if not hasattr(self._local, "session"):
            import requests

            self._local.session = requests.Session()
            self._local.session.headers["Authorization"] = f"Bearer {auth.hf_token()}"
        return self._local.session

    def _get(self, url: str, first: int, last: int, tries: int = 6) -> bytes:
        """Bytes first..last of `url`, waiting and retrying when rate-limited."""
        status = None
        for attempt in range(tries):
            response = self._http().get(url, headers={"Range": f"bytes={first}-{last}"}, timeout=120)
            status = response.status_code
            if status in RETRY_STATUS:
                wait = float(response.headers.get("Retry-After", 0)) or min(60, 2 ** attempt)
                time.sleep(wait + random.random())
                continue
            if status >= 400:
                break
            return response.content
        # Only the status code is reported: the full error text can contain signed URLs.
        hint = " (is the pinned revision still available? try MapStore(revision='main'))" if status == 404 else ""
        raise RuntimeError(f"Hugging Face returned HTTP {status} for a map file{hint}")

    def _locate(self, sha256: str, url: str) -> list:
        """[data_start, residues] for one file, from the index or the file header."""
        if sha256 in self.index:
            return self.index[sha256]
        raw = self._get(url, 0, 65535)
        header_length = int.from_bytes(raw[:8], "little")
        header = json.loads(raw[8:8 + header_length])
        tensor = next(v for k, v in header.items() if k != "__metadata__" and len(v["shape"]) == 3)
        layers, residues, width = tensor["shape"]
        assert (layers, width, tensor["dtype"]) == (N_LAYERS, WIDTH, "F16"), "unexpected map layout"
        entry = [8 + header_length + tensor["data_offsets"][0], residues]
        with self._lock:
            self.index[sha256] = entry
        return entry

    # -------------------------------------------------------------- public
    def read_layer(self, sha256: str, layer: int) -> np.ndarray:
        """The (residues, 1280) float32 activations of one protein at one ESM-2 layer."""
        if not 1 <= layer <= N_LAYERS:
            raise ValueError("layer must be between 1 and 33")
        url = f"{self.base}{sha256}.safetensors"
        data_start, residues = self._locate(sha256, url)
        size = residues * WIDTH * 2
        first = data_start + (layer - 1) * size
        raw = self._get(url, first, first + size - 1)
        if len(raw) != size:
            raise RuntimeError(f"short read for a map file: {len(raw)} of {size} bytes")
        return np.frombuffer(raw, dtype=np.float16).reshape(residues, WIDTH).astype(np.float32)

    def save_index(self) -> None:
        """Persist the offsets learned so far."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        # One temporary file per process: jobs for different layers share this index and may save it
        # at the same moment; with a shared name one job's replace would remove the other's file.
        temporary = self.index_path.with_suffix(f".{os.getpid()}.tmp")
        with self._lock:
            temporary.write_text(json.dumps({"revision": self.revision, "proteins": self.index}))
        temporary.replace(self.index_path)
