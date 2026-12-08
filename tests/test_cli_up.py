"""`madden up`: stage detection and port fallback."""

from __future__ import annotations

import socket
from pathlib import Path

from madden.cli import _free_port, _missing_stages


def test_empty_data_dir_needs_every_stage(data_dir: Path) -> None:
    assert _missing_stages() == ["ingest", "build", "train"]


def test_free_port_skips_a_taken_port() -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        taken = busy.getsockname()[1]
        assert _free_port("127.0.0.1", taken) != taken
