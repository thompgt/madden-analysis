"""Web UI smoke test against the real warehouse: every tab renders and a player search finds a card."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from madden.api import main
from tests.conftest import requires_warehouse

pytestmark = [pytest.mark.integration, requires_warehouse]


def test_every_tab_renders_and_search_opens_a_card() -> None:
    main._connection.cache_clear()
    c = TestClient(main.app)
    for tab in ("player", "gap", "contract", "model"):
        r = c.get(f"/ui/{tab}")
        assert r.status_code == 200, tab
    hits = c.get("/ui/player/search?q=Mahomes", headers={"HX-Request": "true"}).text
    m = re.search(r'hx-get="(/ui/player/card\?id=[^"]+)"', hits)
    assert m, "no search hit"
    card = c.get(m.group(1).replace("&amp;", "&")).text
    assert "Forecast impact z" in card and "Madden attributes" in card
