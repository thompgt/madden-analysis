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


def test_player_search_fragment_lists_hits_with_card_links(client: TestClient) -> None:
    r = client.get("/ui/player/search?q=allen", headers=HX)
    assert r.status_code == 200 and "<html" not in r.text
    assert "Josh Allen" in r.text and "Drake Maye" not in r.text
    assert 'hx-get="/ui/player/card?id=m26_wk15%3A1"' in r.text
    assert "No players match" in client.get("/ui/player/search?q=zzz").text


def test_player_card_shows_forecast_outcome_contract_and_attributes(client: TestClient) -> None:
    r = client.get("/ui/player/card?id=m26_wk15:1", headers=HX)
    t = r.text
    assert r.status_code == 200 and "Josh Allen" in t
    assert "+1.00" in t and "+0.40" in t  # forecast impact z, Madden gap
    assert "prod_blend_z" in t and "What actually happened" in t
    assert "Cap share (APY)" in t and "+9.0%" in t
    assert "throw power" in t and "/ui/player/similar?id=m26_wk15%3A1" in t


def test_unmodelled_player_card(client: TestClient) -> None:
    t = client.get("/ui/player/card?id=m26_wk15:4").text
    assert "ST players aren't modelled" in t and "similar" not in t


def test_player_page_deep_link_renders_search_and_card(client: TestClient) -> None:
    t = client.get(f"/ui/player?snapshot={SNAP}&q=allen&id=m26_wk15:1").text
    assert "<html" in t and 'value="allen"' in t and "Why the model says this" in t


def test_similar_fragment(client: TestClient) -> None:
    t = client.get("/ui/player/similar?id=m26_wk15:1", headers=HX).text
    assert "Most similar rating profiles" in t and "Drake Maye" in t


def test_missing_player_card_goes_to_toast(client: TestClient) -> None:
    r = client.get("/ui/player/card?id=nope", headers=HX)
    assert r.status_code == 404 and r.headers["HX-Retarget"] == "#toast"


def test_gap_page_defaults_to_overrated(client: TestClient) -> None:
    t = client.get("/ui/gap").text
    assert "<html" in t and 'value="overrated" checked' in t
    assert t.index("Vita Vea") < t.index("Josh Allen")  # biggest positive gap first
    assert 'x-data="sortable"' in t and 'data-v="1.5"' in t


def test_gap_htmx_filter_returns_table_only(client: TestClient) -> None:
    r = client.get("/ui/gap?direction=underrated&family=QB&min_rating=50", headers=HX)
    assert "<html" not in r.text and "<table" in r.text
    assert r.text.index("Drake Maye") < r.text.index("Josh Allen") and "Vita Vea" not in r.text


def test_gap_empty_and_invalid_filters(client: TestClient) -> None:
    assert "No players match these filters" in client.get("/ui/gap?min_rating=95&family=FRONT").text
    assert client.get("/ui/gap?min_rating=20").status_code == 422


def test_contract_page_ranked_by_surplus(client: TestClient) -> None:
    t = client.get("/ui/contract").text
    assert "<html" in t and t.index("Drake Maye") < t.index("Josh Allen")
    assert "+15.0%" in t and "-6.0%" in t


def test_contract_htmx_family_filter(client: TestClient) -> None:
    r = client.get("/ui/contract?family=FRONT", headers=HX)
    assert "<html" not in r.text and "Vita Vea" in r.text and "Josh Allen" not in r.text


def test_model_scorecard_has_fold_columns(client: TestClient) -> None:
    t = client.get("/ui/model").text
    assert "lightgbm_all" in t and "m23_launch" in t and "m24_wk13" in t and "0.335" in t


def test_release_picker_keeps_current_filters(client: TestClient) -> None:
    t = client.get("/ui/gap?direction=underrated&min_rating=60").text
    assert '<form class="release" method="get" action="/ui/gap">' in t
    assert '<input type="hidden" name="direction" value="underrated">' in t
    assert '<input type="hidden" name="min_rating" value="60">' in t


def test_history_restore_gets_full_page(client: TestClient) -> None:
    r = client.get("/ui/gap", headers={**HX, "HX-History-Restore-Request": "true"})
    assert "<html" in r.text


def test_gap_csv_export(client: TestClient) -> None:
    r = client.get("/ui/gap.csv?direction=underrated&min_rating=50")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert f"madden-gap_{SNAP}_underrated.csv" in r.headers["content-disposition"]
    header, *rows = r.text.strip().splitlines()
    assert "madden_gap" in header and len(rows) >= 1


def test_contract_csv_export(client: TestClient) -> None:
    r = client.get("/ui/contract.csv")
    assert r.status_code == 200
    assert "contract_surplus_cap_pct" in r.text.splitlines()[0]


def test_leaderboard_pages_link_csv(client: TestClient) -> None:
    assert "/ui/gap.csv" in client.get("/ui/gap").text
    assert "/ui/contract.csv" in client.get("/ui/contract").text
