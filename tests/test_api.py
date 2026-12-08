"""API contract tests against a tiny fixture warehouse (no real data needed)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from madden.api import main
from madden.api.main import ATTRIBUTES_SHOWN
from madden.config import get_settings

SNAP = "m26_wk15"


def _players() -> pd.DataFrame:
    rows = [
        ("m26_wk15:1", "Josh Allen", "BUF", "Quarterback", "QB", 99.0, "g1", 29.0),
        ("m26_wk15:2", "Drake Maye", "NE", "Quarterback", "QB", 89.0, "g2", 23.0),
        ("m26_wk15:3", "Vita Vea", "TB", "Defensive Tackle", "DL", 94.0, "g3", 30.0),
        ("m26_wk15:4", "Lane Johnson", "PHI", "Right Tackle", "OL", 99.0, "g4", 35.0),
    ]
    df = pd.DataFrame(rows, columns=["madden_id", "name", "team_abbr", "position", "position_group", "rating",
                                     "gsis_id", "age"])  # fmt: skip
    df["snapshot_id"] = SNAP
    for a in ATTRIBUTES_SHOWN:
        if a != "rating":
            df[a] = 70.0
    return df


def _predictions() -> pd.DataFrame:
    factors = json.dumps([{"feature": "prod_blend_z", "value": 1.2, "shap": 0.5}])
    rows = [
        ("m26_wk15:1", "QB", 1.0, 1.4, 0.4, 0.06, 0.15, 0.09),
        ("m26_wk15:2", "QB", 1.5, 0.5, -1.0, 0.03, 0.18, 0.15),
        ("m26_wk15:3", "FRONT", -0.2, 1.3, 1.5, 0.08, 0.02, -0.06),
    ]
    df = pd.DataFrame(rows, columns=["madden_id", "family", "pred_z", "rating_implied_z", "madden_gap",
                                     "mkt_apy_cap_pct", "fair_cap_pct", "cap_surplus_pct"])  # fmt: skip
    df["snapshot_id"] = SNAP
    df["pred_lo"], df["pred_hi"] = df["pred_z"] - 2, df["pred_z"] + 2
    df["target_z"], df["target_z_shrunk"], df["target_weight"] = 0.5, 0.2, 0.3
    df["target_rate"], df["target_n"], df["target_games"] = 0.1, 150.0, 4.0
    df["top_factors"], df["model_run_id"] = factors, "run-123"
    return df


def _features() -> pd.DataFrame:
    df = _players()[["madden_id", "snapshot_id", "name", "team_abbr", "position", "position_group"]].copy()
    df = df[df["position_group"] != "OL"]
    df["mad_rating_raw"] = [99.0, 89.0, 94.0]
    df["mad_rating_z"], df["mad_speed_z"] = [1.5, 0.8, 1.2], [0.2, 0.3, -1.0]
    return df


@pytest.fixture
def client(data_dir: Path) -> Iterator[TestClient]:
    path = get_settings().warehouse_path
    path.parent.mkdir(parents=True)
    con = duckdb.connect(str(path))
    con.execute("CREATE SCHEMA marts")
    tables = {"player_snapshot": _players(), "predictions": _predictions(), "features": _features()}
    for name, df in tables.items():
        con.register("df", df)
        con.execute(f"CREATE TABLE marts.{name} AS SELECT * FROM df")
        con.unregister("df")
    con.close()
    models = get_settings().models_dir
    models.mkdir(parents=True)
    pd.DataFrame([
        {"fold": "m23_launch", "model": "lightgbm_all", "family": "ALL", "pearson": 0.38, "rmse": 1.8},
        {"fold": "m24_wk13", "model": "lightgbm_all", "family": "ALL", "pearson": 0.29, "rmse": 1.9},
    ]).to_csv(models / "metrics.csv", index=False)  # fmt: skip
    main._connection.cache_clear()
    yield TestClient(main.app)
    main._connection().close()
    main._connection.cache_clear()


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body == {"status": "ok", "warehouse": True, "model_run_id": "run-123", "snapshots_scored": [SNAP]}


def test_search_defaults_to_latest_scored_snapshot_and_sorts_by_rating(client: TestClient) -> None:
    names = [p["name"] for p in client.get("/players").json()]
    assert names[0] in {"Josh Allen", "Lane Johnson"} and len(names) == 4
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
