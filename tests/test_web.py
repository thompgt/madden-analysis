"""Web UI tests: pages and HTMX fragments rendered against the fixture warehouse."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import SNAP

HX = {"HX-Request": "true"}


def test_root_redirects_to_player_page(client: TestClient) -> None:
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/ui/player"


def test_layout_has_release_picker_and_family_units(client: TestClient) -> None:
    r = client.get("/ui/player")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert f'value="{SNAP}"' in r.text and "selected" in r.text
    assert "Impact units by family" in r.text
    assert "/static/htmx.min.js" in r.text and "/static/alpine.min.js" in r.text


def test_static_assets_served(client: TestClient) -> None:
    for name in ("htmx.min.js", "alpine.min.js", "app.js", "app.css"):
        assert client.get(f"/static/{name}").status_code == 200


def test_unknown_snapshot_renders_html_error(client: TestClient) -> None:
    r = client.get("/ui/player?snapshot=nope")
    assert r.status_code == 404 and "unknown snapshot" in r.text and "<html" in r.text


def test_htmx_error_retargets_to_toast(client: TestClient) -> None:
    r = client.get("/ui/player?snapshot=nope", headers=HX)
    assert r.status_code == 404 and r.headers["HX-Retarget"] == "#toast"
    assert "<html" not in r.text


def test_json_api_errors_stay_json(client: TestClient) -> None:
    r = client.get("/players/nope")
    assert r.status_code == 404 and r.json() == {"detail": "no player 'nope'"}
