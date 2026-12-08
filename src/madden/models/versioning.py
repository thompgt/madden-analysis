"""Data and feature versioning: content fingerprints that tie every model to the exact inputs.

Three hashes, logged to MLflow with each run and stored with each registered model:

* ``raw``: the provenance manifest (sha256 of every raw file), i.e. the source data version
* ``features``: the training frame's content (rows x feature columns + target + weight)
* ``feature_set``: the ordered list of feature names, i.e. the schema the model expects

Same three hashes = same inputs, so a result can be reproduced or a stale model detected.
DVC (``dvc.yaml``) versions the files themselves; these hashes are the in-code check.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd

from madden.ingest import manifest


def _digest(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()[:16]


def frame_hash(df: pd.DataFrame) -> str:
    """Order-independent content hash of a frame (row order and index don't matter)."""
    rows = pd.util.hash_pandas_object(df.reset_index(drop=True), index=False).sort_values()
    return _digest(rows.to_numpy().tobytes() + ",".join(map(str, df.columns)).encode())


def fingerprint(df: pd.DataFrame, features: list[str], extra: list[str]) -> dict[str, Any]:
    raw = manifest.load()
    return {
        "raw": _digest(json.dumps({k: v.get("sha256") for k, v in raw.items()}, sort_keys=True).encode()),
        "raw_files": len(raw),
        "features": frame_hash(df[[*features, *extra]]),
        "feature_set": _digest(",".join(features).encode()),
        "n_rows": len(df),
        "n_features": len(features),
    }
