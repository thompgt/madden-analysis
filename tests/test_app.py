"""Streamlit app smoke test (runs the whole script headlessly against the real warehouse)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.conftest import requires_warehouse

pytestmark = [pytest.mark.integration, requires_warehouse]

APP = Path(__file__).parents[1] / "src" / "madden" / "app" / "streamlit_app.py"


def test_app_renders_and_searches() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception and not at.error
    at.text_input[0].input("Mahomes").run()
    assert not at.exception
    assert any(m.label == "Forecast impact z" for m in at.metric)
