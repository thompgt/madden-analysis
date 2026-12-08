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


# --------------------------------------------------------------------------- fixture warehouse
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
