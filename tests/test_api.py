"""API contract tests against a tiny fixture warehouse (no real data needed)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.conftest import SNAP


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body == {"status": "ok", "warehouse": True, "model_run_id": "run-123", "snapshots_scored": [SNAP]}


def test_search_defaults_to_latest_scored_snapshot_and_sorts_by_rating(client: TestClient) -> None:
    names = [p["name"] for p in client.get("/players").json()]
    assert names[0] in {"Josh Allen", "Jake Elliott"} and len(names) == 4
    assert [p["name"] for p in client.get("/players", params={"q": "maye"}).json()] == ["Drake Maye"]
    assert client.get("/players", params={"snapshot": "m99"}).status_code == 404


def test_player_detail_has_forecast_outcome_and_contract(client: TestClient) -> None:
    d = client.get("/players/m26_wk15:2").json()
    assert d["unit"] == "EPA per dropback"
    assert d["prediction"]["interval_80"] == [-0.5, 3.5]
    assert d["prediction"]["top_factors"][0]["feature"] == "prod_blend_z"
    assert d["contract"]["surplus_cap_pct"] == pytest.approx(0.15)


def test_unmodelled_position_has_no_prediction(client: TestClient) -> None:
    d = client.get("/players/m26_wk15:4").json()
    assert d["prediction"] is None and d["family"] is None


def test_missing_player_404(client: TestClient) -> None:
    assert client.get("/players/nope").status_code == 404


def test_madden_gap_leaderboard_directions(client: TestClient) -> None:
    over = client.get("/leaderboards/madden-gap").json()
    under = client.get("/leaderboards/madden-gap", params={"direction": "underrated"}).json()
    assert over[0]["name"] == "Vita Vea"
    assert under[0]["name"] == "Drake Maye"


def test_similar_players_same_position_group(client: TestClient) -> None:
    sim = client.get("/players/m26_wk15:1/similar", params={"k": 3}).json()
    assert [s["name"] for s in sim] == ["Drake Maye"]


def test_contract_surplus_ranked(client: TestClient) -> None:
    names = [p["name"] for p in client.get("/leaderboards/contract-surplus").json()]
    assert names == ["Drake Maye", "Josh Allen", "Vita Vea"]


def test_model_summary(client: TestClient) -> None:
    s = client.get("/model/summary").json()
    assert s[0]["model"] == "lightgbm_all" and s[0]["mean_pearson"] == pytest.approx(0.335)
