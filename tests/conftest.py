from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from madden.config import get_settings


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Point every settings-derived path (raw, warehouse, models) at an empty temp directory."""
    monkeypatch.setenv("MADDEN_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def warehouse_built() -> bool:
    return get_settings().warehouse_path.exists()


requires_warehouse = pytest.mark.skipif(
    not warehouse_built(), reason="local warehouse not built (madden build)"
)
