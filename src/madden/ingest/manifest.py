"""Provenance manifest for raw extracts: what was fetched, when, from where, and its checksum."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from madden.config import get_settings


def _manifest_path() -> Path:
    return get_settings().raw_dir / "_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load() -> dict[str, Any]:
    path = _manifest_path()
    return json.loads(path.read_text()) if path.exists() else {}


def record(path: Path, rows: int, source: str) -> None:
    """Add or replace the manifest entry for one raw file."""
    manifest = load()
    key = path.relative_to(get_settings().raw_dir).as_posix()
    manifest[key] = {
        "source": source,
        "rows": rows,
        "sha256": sha256(path),
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out = _manifest_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(sorted(manifest.items())), indent=2) + "\n")
