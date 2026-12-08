"""Madden vs Reality REST API.

Every number served is an out-of-time forecast: snapshot S is scored by a model
trained only on snapshots published before S (see ``madden.models.train``).

Run with ``madden api`` and open http://127.0.0.1:8000/docs.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from enum import StrEnum
from functools import lru_cache
from typing import Annotated, Any

import duckdb
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query

from madden import __version__
from madden.api.cache import cached
from madden.api.schemas import (
    AutoMLChoice,
    Contract,
    Coverage,
    DriftSummary,
    Factor,
    Family,
    Health,
    ModelSummary,
    Outcome,
    PipelineStatus,
    PlayerDetail,
    PlayerSummary,
    Prediction,
    SimilarPlayer,
    Snapshot,
)
from madden.config import SNAPSHOTS, SNAPSHOTS_BY_ID, get_settings
from madden.features.impact import FAMILIES, FAMILY, UNITS
from madden.logs import RequestLogMiddleware

app = FastAPI(
    title="Madden vs Reality",
    version=__version__,
    description="Do Madden ratings know something the box score doesn't? Out-of-time impact forecasts, "
    "the gap between what a player's Madden rating implies and what the full model expects, "
    "and the contract value of that forecast.",
)
app.add_middleware(RequestLogMiddleware)

ATTRIBUTES_SHOWN = [
    "rating", "speed", "acceleration", "agility", "strength", "awareness", "play_recognition",
    "throw_power", "throw_accuracy_short", "throw_accuracy_mid", "throw_accuracy_deep", "catching",
    "short_route_running", "deep_route_running", "ball_carrier_vision", "power_moves", "finesse_moves",
    "block_shedding", "man_coverage", "zone_coverage", "tackle", "pass_block", "run_block", "injury",
]  # fmt: skip


class Direction(StrEnum):
    overrated = "overrated"
    underrated = "underrated"


@lru_cache(maxsize=1)
def _connection() -> duckdb.DuckDBPyConnection:
    path = get_settings().warehouse_path
    if not path.exists():
        raise HTTPException(503, "warehouse not built: run `madden build && madden train`")
    return duckdb.connect(str(path), read_only=True)


def get_db() -> Iterator[duckdb.DuckDBPyConnection]:
    """One read-only connection per process; a cursor per request (DuckDB cursors are thread-local)."""
    cur = _connection().cursor()
    try:
        yield cur
    finally:
        cur.close()


DB = Annotated[duckdb.DuckDBPyConnection, Depends(get_db)]


@cached
def _latest_scored(db: duckdb.DuckDBPyConnection) -> str:
    scored = {r[0] for r in db.execute("SELECT DISTINCT snapshot_id FROM marts.predictions").fetchall()}
    for snap in reversed(SNAPSHOTS):
        if snap.snapshot_id in scored:
            return snap.snapshot_id
    raise HTTPException(503, "no predictions yet: run `madden train`")


def _resolve_snapshot(db: duckdb.DuckDBPyConnection, snapshot: str | None) -> str:
    if snapshot is None:
        return _latest_scored(db)
    if snapshot not in SNAPSHOTS_BY_ID:
        raise HTTPException(404, f"unknown snapshot {snapshot!r}; see /snapshots")
    return snapshot


def _f(x: Any) -> float | None:
    if x is None or (isinstance(x, float) and math.isnan(x)) or x is pd.NA:
        return None
    return float(x)


# player_snapshot rows joined to their (optional) out-of-time prediction
_PLAYER_SQL = """
    SELECT s.madden_id, s.snapshot_id, s.name, s.team_abbr, s.position, s.position_group, s.rating,
           s.gsis_id, s.age, p.family, p.pred_z, p.pred_lo, p.pred_hi, p.rating_implied_z, p.madden_gap,
           p.target_z, p.target_z_shrunk, p.target_weight, p.target_rate, p.target_n, p.target_games,
           p.mkt_apy_cap_pct, p.fair_cap_pct, p.cap_surplus_pct, p.top_factors
    FROM marts.player_snapshot s
    LEFT JOIN marts.predictions p USING (madden_id)
"""


def _int(x: Any) -> int | None:
    v = _f(x)
    return int(v) if v is not None else None


def _summary(r: Mapping[Any, Any]) -> PlayerSummary:
    return PlayerSummary(
        madden_id=r["madden_id"], snapshot_id=r["snapshot_id"], name=r["name"], team=r["team_abbr"],
        position=r["position"], position_group=r["position_group"],
        family=r["family"] if isinstance(r["family"], str) else FAMILY.get(r["position_group"]),
        madden_rating=float(r["rating"]), impact_z=_f(r["pred_z"]), madden_gap=_f(r["madden_gap"]),
    )  # fmt: skip


@app.get("/health", response_model=Health, tags=["meta"])
def health() -> Health:
    settings = get_settings()
    if not settings.warehouse_path.exists():
        return Health(status="degraded", warehouse=False, model_run_id=None, snapshots_scored=[])
    db = _connection().cursor()
    try:
        rows = db.execute("SELECT DISTINCT snapshot_id, model_run_id FROM marts.predictions").fetchall()
    except duckdb.CatalogException:
        rows = []
    finally:
        db.close()
    return Health(
        status="ok" if rows else "degraded",
        warehouse=True,
        model_run_id=rows[0][1] if rows else None,
        snapshots_scored=sorted({r[0] for r in rows}),
    )


@app.get("/snapshots", response_model=list[Snapshot], tags=["meta"])
@cached
def snapshots(db: DB) -> list[Snapshot]:
    counts = dict(db.execute("SELECT snapshot_id, COUNT(*) FROM marts.player_snapshot GROUP BY 1").fetchall())
    scored = dict(db.execute("SELECT snapshot_id, COUNT(*) FROM marts.predictions GROUP BY 1").fetchall())
    return [
        Snapshot(snapshot_id=s.snapshot_id, madden_version=s.madden_version, season=s.season,
                 kind=s.kind.value, cutoff_week=s.cutoff_week, players=counts.get(s.snapshot_id, 0),
                 scored_players=scored.get(s.snapshot_id, 0))
        for s in SNAPSHOTS
    ]  # fmt: skip


@app.get("/families", response_model=list[Family], tags=["meta"])
def families() -> list[Family]:
    return [
        Family(family=f, position_groups=[g for g, fam in FAMILY.items() if fam == f], unit=UNITS[f])
        for f in FAMILIES
    ]


@app.get("/players", response_model=list[PlayerSummary], tags=["players"])
@cached
def search_players(
    db: DB,
    q: Annotated[str | None, Query(description="Case-insensitive name search")] = None,
    snapshot: str | None = None,
    team: str | None = None,
    position_group: str | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[PlayerSummary]:
    snap = _resolve_snapshot(db, snapshot)
    where, params = ["s.snapshot_id = ?"], [snap]
    if q:
        where.append("s.name ILIKE ?")
        params.append(f"%{q}%")
    if team:
        where.append("s.team_abbr = ?")
        params.append(team.upper())
    if position_group:
        where.append("s.position_group = ?")
        params.append(position_group.upper())
    sql = f"{_PLAYER_SQL} WHERE {' AND '.join(where)} ORDER BY s.rating DESC, s.name LIMIT ? OFFSET ?"
    rows = db.execute(sql, [*params, limit, offset]).df().to_dict("records")
    return [_summary(r) for r in rows]


@app.get("/players/{madden_id}", response_model=PlayerDetail, tags=["players"])
@cached
def player(madden_id: str, db: DB) -> PlayerDetail:
    df = db.execute(f"{_PLAYER_SQL} WHERE s.madden_id = ?", [madden_id]).df()
    if df.empty:
        raise HTTPException(404, f"no player {madden_id!r}")
    r = df.iloc[0].to_dict()
    attrs = db.execute(
        f"SELECT {', '.join(ATTRIBUTES_SHOWN)} FROM marts.player_snapshot WHERE madden_id = ?", [madden_id]
    ).df()
    base = _summary(r)
    pred = outcome = contract = None
    if _f(r["pred_z"]) is not None:
        factors = [Factor(**f) for f in json.loads(r["top_factors"] or "[]")]
        pred = Prediction(impact_z=float(r["pred_z"]), interval_80=(float(r["pred_lo"]), float(r["pred_hi"])),
                          rating_implied_z=float(r["rating_implied_z"]), madden_gap=float(r["madden_gap"]),
                          top_factors=factors)  # fmt: skip
        outcome = Outcome(impact_z=_f(r["target_z"]), impact_z_shrunk=_f(r["target_z_shrunk"]),
                          reliability=_f(r["target_weight"]), rate=_f(r["target_rate"]),
                          opportunities=_f(r["target_n"]), games=_int(r["target_games"]))  # fmt: skip
        contract = Contract(apy_cap_pct=_f(r["mkt_apy_cap_pct"]), fair_cap_pct=_f(r["fair_cap_pct"]),
                            surplus_cap_pct=_f(r["cap_surplus_pct"]))  # fmt: skip
    return PlayerDetail(
        **base.model_dump(), gsis_id=r["gsis_id"] if isinstance(r["gsis_id"], str) else None,
        age=_f(r["age"]), unit=UNITS.get(base.family) if base.family else None,
        attributes={str(k): _f(v) for k, v in attrs.iloc[0].items()},
        prediction=pred, outcome=outcome, contract=contract,
    )  # fmt: skip


@app.get("/players/{madden_id}/similar", response_model=list[SimilarPlayer], tags=["players"])
@cached
def similar(madden_id: str, db: DB, k: Annotated[int, Query(ge=1, le=25)] = 5) -> list[SimilarPlayer]:
    """Nearest players at the same position group in the same Madden release, by z-scored rating profile."""
    target = db.execute(
        "SELECT snapshot_id, position_group FROM marts.features WHERE madden_id = ?", [madden_id]
    ).fetchone()
    if target is None:
        raise HTTPException(404, f"no modelled player {madden_id!r} (special teams aren't modelled)")
    pool = db.execute(
        "SELECT * FROM marts.features WHERE snapshot_id = ? AND position_group = ?", list(target)
    ).df()
    cols = [c for c in pool.columns if c.startswith("mad_") and c.endswith("_z")]
    x = pool[cols].astype(float).fillna(0.0).to_numpy()
    me = x[pool.index[pool["madden_id"] == madden_id][0]]
    dist = np.sqrt(((x - me) ** 2).mean(axis=1))
    pool = pool.assign(distance=dist).query("madden_id != @madden_id").nsmallest(k, "distance")
    return [
        SimilarPlayer(madden_id=str(r["madden_id"]), name=str(r["name"]), team=str(r["team_abbr"]),
                      position=str(r["position"]), madden_rating=float(r["mad_rating_raw"]),
                      distance=round(float(r["distance"]), 4))
        for r in pool.to_dict("records")
    ]  # fmt: skip


@app.get("/leaderboards/madden-gap", response_model=list[PlayerSummary], tags=["leaderboards"])
@cached
def madden_gap(
    db: DB,
    direction: Direction = Direction.overrated,
    snapshot: str | None = None,
    family: str | None = None,
    min_rating: Annotated[float, Query(ge=0, le=99)] = 70,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> list[PlayerSummary]:
    """Players whose Madden rating implies the most more (overrated) or less (underrated) impact
    than the full model forecasts. Restricted to rated starters by default (min_rating)."""
    snap = _resolve_snapshot(db, snapshot)
    where, params = ["s.snapshot_id = ?", "p.pred_z IS NOT NULL", "s.rating >= ?"], [snap, min_rating]
    if family:
        where.append("p.family = ?")
        params.append(family.upper())
    order = "DESC" if direction == Direction.overrated else "ASC"
    sql = f"{_PLAYER_SQL} WHERE {' AND '.join(where)} ORDER BY p.madden_gap {order} LIMIT ?"
    return [_summary(r) for r in db.execute(sql, [*params, limit]).df().to_dict("records")]


@app.get("/leaderboards/contract-surplus", response_model=list[PlayerDetail], tags=["leaderboards"])
@cached
def contract_surplus(
    db: DB,
    snapshot: str | None = None,
    family: str | None = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> list[PlayerDetail]:
    """Best value contracts: forecast impact priced at veteran-market rates minus actual cap share."""
    snap = _resolve_snapshot(db, snapshot)
    where, params = ["p.snapshot_id = ?", "p.cap_surplus_pct IS NOT NULL"], [snap]
    if family:
        where.append("p.family = ?")
        params.append(family.upper())
    ids = db.execute(
        f"SELECT madden_id FROM marts.predictions p WHERE {' AND '.join(where)} "
        "ORDER BY cap_surplus_pct DESC LIMIT ?",
        [*params, limit],
    ).fetchall()
    return [player(i[0], db) for i in ids]


@app.get("/model/summary", response_model=list[ModelSummary], tags=["model"])
@cached
def model_summary() -> list[ModelSummary]:
    path = get_settings().models_dir / "metrics.csv"
    if not path.exists():
        raise HTTPException(503, "no evaluation yet: run `madden train`")
    m = pd.read_csv(path)
    m = m[m["family"] == "ALL"]
    out = []
    for model, g in m.groupby("model"):
        folds = dict(zip(g["fold"], g["pearson"].round(4), strict=True))
        out.append(ModelSummary(model=str(model), folds=folds,
                                mean_pearson=round(float(g["pearson"].mean()), 4),
                                mean_rmse=round(float(g["rmse"].mean()), 4)))  # fmt: skip
    return sorted(out, key=lambda s: -s.mean_pearson)


@app.get("/model/pipeline", response_model=PipelineStatus, tags=["model"])
@cached
def model_pipeline() -> PipelineStatus:
    """Latest training run: selection and registry decision, AutoML picks, calibration, drift."""
    d = get_settings().models_dir
    if not (d / "selection.json").exists():
        raise HTTPException(503, "no AutoML training run yet: run `madden train`")
    sel = json.loads((d / "selection.json").read_text())
    automl = pd.read_csv(d / "automl.csv")
    learners = [c for c in automl.columns if c not in ("fold", "learner")]
    cov = pd.read_csv(d / "calibration.csv")
    drift = pd.read_csv(d / "drift.csv")
    checked = drift[drift["psi"].notna() | (drift["missing_shift"] > 0.5)]
    drift_rows = [DriftSummary(snapshot_id=str(s), checked=len(g), major=int(g["major"].sum()),
                               share=round(float(g["major"].mean()), 3))
                  for s, g in checked.groupby("snapshot_id", sort=False)]  # fmt: skip
    return PipelineStatus(
        **sel,
        automl=[AutoMLChoice(fold=r["fold"], learner=r["learner"],
                             validation_pearson={k: float(r[k]) for k in learners if pd.notna(r[k])})
                for r in automl.to_dict(orient="records")],
        coverage=[Coverage.model_validate(r) for r in cov.to_dict(orient="records")],
        drift=drift_rows,
    )  # fmt: skip


# --------------------------------------------------------------------------- web UI
# Imported last: the UI routes call the API functions defined above.
from fastapi.exception_handlers import http_exception_handler  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402
from starlette.exceptions import HTTPException as StarletteHTTPException  # noqa: E402
from starlette.requests import Request  # noqa: E402
from starlette.responses import Response  # noqa: E402

from madden.web import routes as web  # noqa: E402

app.include_router(web.router)
app.mount("/static", web.static, name="static")


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/ui/player")


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException) -> Response:
    if request.url.path.startswith("/ui"):
        return web.ui_exception_handler(request, exc)
    return await http_exception_handler(request, exc)
