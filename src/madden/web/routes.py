"""Web UI routes: full pages for plain requests, HTML fragments for HTMX requests.

Every page calls the same route functions as the JSON API, in-process, so the UI and the API
can never disagree. Imported at the bottom of ``madden.api.main`` (after the API is defined).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from madden.api import main as api
from madden.config import SNAPSHOTS_BY_ID

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")
static = StaticFiles(directory=HERE / "static")
router = APIRouter(prefix="/ui", include_in_schema=False, default_response_class=HTMLResponse)

DB = Annotated[Any, Depends(api.get_db)]


# --------------------------------------------------------------------------- formatting filters
def signed(x: float | None, digits: int = 2) -> str:
    return "–" if x is None else f"{x:+.{digits}f}"


def num(x: float | None, digits: int = 0) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def pct(x: float | None, sign: bool = False) -> str:
    return "–" if x is None else (f"{x:+.1%}" if sign else f"{x:.1%}")


def pctile(z: float | None) -> str:
    """Impact z as "better than N% of the position", which people read faster than a z-score."""
    if z is None:
        return "–"
    p = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return f"{min(max(round(p * 100), 1), 99)}%"


def yard(z: float | None) -> float:
    """Place an impact z on the field graphic: -2.5 .. +2.5 maps to the 7%..93% span between end zones."""
    z = max(-2.5, min(2.5, z or 0.0))
    return round(7 + (z + 2.5) / 5 * 86, 1)


GAP_CUTOFF = 0.25  # |gap| below this is "about right": smaller than typical forecast noise


def verdict(gap: float | None) -> dict[str, str]:
    if gap is None:
        return {"key": "fair", "icon": "•", "label": "No call"}
    if gap > GAP_CUTOFF:
        return {"key": "over", "icon": "▼", "label": "Overrated"}
    if gap < -GAP_CUTOFF:
        return {"key": "under", "icon": "▲", "label": "Underrated"}
    return {"key": "fair", "icon": "=", "label": "About right"}


templates.env.filters.update(signed=signed, num=num, pct=pct, pctile=pctile, yard=yard, verdict=verdict)


# --------------------------------------------------------------------------- helpers
def is_htmx(request: Request) -> bool:
    return request.headers.get("HX-Request") == "true"


def page(request: Request, db: Any, template: str, snapshot: str | None, **ctx: Any) -> Response:
    """Render a full page with the shared layout context (release picker, family units)."""
    scored = [s for s in api.snapshots(db) if s.scored_players > 0]
    if not scored:
        raise HTTPException(503, "No predictions in the warehouse yet: run `madden all`.")
    snap_id = api._resolve_snapshot(db, snapshot)
    snap = SNAPSHOTS_BY_ID[snap_id]
    window = "weeks 1–17" if snap.cutoff_week == 0 else f"weeks {snap.cutoff_week + 1}–end"
    return templates.TemplateResponse(
        request, template,
        {"snapshots": scored[::-1], "snapshot": snap_id, "window": f"{snap.season} regular season, {window}",
         "families": api.families(), **ctx},
    )  # fmt: skip


def ui_exception_handler(request: Request, exc: StarletteHTTPException) -> Response:
    """API errors on /ui render as an HTML message (a toast for HTMX swaps, a page otherwise)."""
    ctx = {"status": exc.status_code, "detail": exc.detail}
    if is_htmx(request):
        headers = {"HX-Retarget": "#toast", "HX-Reswap": "innerHTML"}
        return templates.TemplateResponse(request, "partials/_error.html", ctx, exc.status_code, headers)
    return templates.TemplateResponse(request, "error.html", ctx, exc.status_code)


# --------------------------------------------------------------------------- pages
@router.get("")
@router.get("/")
def index() -> RedirectResponse:
    return RedirectResponse("/ui/player")


# --------------------------------------------------------------------------- player card
IMPACT_HELP = (
    "Impact z: next-window on-field impact, standardised within position family "
    "(0 = average rated player, +1 = one standard deviation better). Units per family are in the sidebar."
)


def _search(db: Any, q: str | None, snapshot: str | None) -> list[Any] | None:
    return api.search_players(db, q=q, snapshot=snapshot, limit=25) if q else None


def _card(db: Any, madden_id: str) -> dict[str, Any]:
    d = api.player(madden_id, db)
    bars: list[dict[str, Any]] = []
    if d.prediction and d.prediction.top_factors:
        top = max(abs(f.shap) for f in d.prediction.top_factors) or 1.0
        for f in sorted(d.prediction.top_factors, key=lambda f: f.shap):
            w = abs(f.shap) / top * 50
            bars.append({"factor": f, "left": 50 - w if f.shap < 0 else 50, "width": w})
    outcome = d.outcome if d.outcome and d.outcome.impact_z is not None else None
    miss = (outcome.impact_z_shrunk or 0) - d.prediction.impact_z if outcome and d.prediction else None
    attrs = {k: v for k, v in d.attributes.items() if v is not None}
    return {"d": d, "bars": bars, "outcome": outcome, "miss": miss, "attrs": attrs, "help": IMPACT_HELP}


@router.get("/player")
def player_page(
    request: Request, db: DB, snapshot: str | None = None, q: str | None = None, id: str | None = None
) -> Response:
    card = _card(db, id) if id else {}
    picks = {}
    if not id and not q:  # empty state: give people somewhere to start instead of a blank page
        picks = {d.value: api.madden_gap(db, direction=d, snapshot=snapshot, family=None,
                                         min_rating=75.0, limit=5)
                 for d in api.Direction}  # fmt: skip
    return page(request, db, "player.html", snapshot, tab="player", q=q or "",
                hits=_search(db, q, snapshot), selected=id, picks=picks, **card)  # fmt: skip


@router.get("/player/search")
def player_search(request: Request, db: DB, snapshot: str | None = None, q: str | None = None) -> Response:
    snap = api._resolve_snapshot(db, snapshot)
    ctx = {"hits": _search(db, q, snap), "q": q or "", "snapshot": snap, "selected": None}
    return templates.TemplateResponse(request, "partials/_search_results.html", ctx)


@router.get("/player/card")
def player_card(request: Request, db: DB, id: str) -> Response:
    return templates.TemplateResponse(request, "partials/_player_card.html", _card(db, id))


@router.get("/player/similar")
def player_similar(request: Request, db: DB, id: str) -> Response:
    rows = api.similar(id, db, k=5)
    return templates.TemplateResponse(request, "partials/_similar.html", {"rows": rows})


# --------------------------------------------------------------------------- leaderboards
def board(request: Request, db: Any, template: str, snapshot: str | None, **ctx: Any) -> Response:
    """Full page for plain requests; just the table fragment for HTMX filter changes."""
    if is_htmx(request) and not request.headers.get("HX-History-Restore-Request"):
        return templates.TemplateResponse(request, f"partials/_{template}", ctx)
    return page(request, db, template, snapshot, **ctx)


@router.get("/gap")
def gap_page(
    request: Request,
    db: DB,
    snapshot: str | None = None,
    direction: api.Direction = api.Direction.overrated,
    family: str = "",
    min_rating: Annotated[int, Query(ge=50, le=95)] = 70,
) -> Response:
    rows = api.madden_gap(db, direction=direction, snapshot=snapshot, family=family or None,
                          min_rating=float(min_rating), limit=25)  # fmt: skip
    return board(request, db, "gap.html", snapshot, tab="gap", rows=rows, direction=direction.value,
                 family=family, min_rating=min_rating)  # fmt: skip


@router.get("/contract")
def contract_page(request: Request, db: DB, snapshot: str | None = None, family: str = "") -> Response:
    rows = api.contract_surplus(db, snapshot=snapshot, family=family or None, limit=25)
    return board(request, db, "contract.html", snapshot, tab="contract", rows=rows, family=family)


# --------------------------------------------------------------------------- model scorecard
@router.get("/model")
def model_page(request: Request, db: DB, snapshot: str | None = None) -> Response:
    models = api.model_summary()
    folds = list(dict.fromkeys(f for m in models for f in m.folds))
    return page(request, db, "model.html", snapshot, tab="model", models=models, folds=folds)


# --------------------------------------------------------------------------- CSV export
EXPORT_LIMIT = 100  # the API's max page size for leaderboards


def csv_response(records: list[dict[str, Any]], filename: str) -> Response:
    import pandas as pd

    body = pd.DataFrame.from_records(records).to_csv(index=False)
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    return Response(body, media_type="text/csv; charset=utf-8", headers=headers)


@router.get("/gap.csv")
def gap_csv(
    db: DB,
    snapshot: str | None = None,
    direction: api.Direction = api.Direction.overrated,
    family: str = "",
    min_rating: Annotated[int, Query(ge=50, le=95)] = 70,
) -> Response:
    snap = api._resolve_snapshot(db, snapshot)
    rows = api.madden_gap(db, direction=direction, snapshot=snap, family=family or None,
                          min_rating=float(min_rating), limit=EXPORT_LIMIT)  # fmt: skip
    return csv_response([r.model_dump() for r in rows], f"madden-gap_{snap}_{direction.value}.csv")


@router.get("/contract.csv")
def contract_csv(db: DB, snapshot: str | None = None, family: str = "") -> Response:
    snap = api._resolve_snapshot(db, snapshot)
    rows = api.contract_surplus(db, snapshot=snap, family=family or None, limit=EXPORT_LIMIT)
    records = []
    for d in rows:
        rec = d.model_dump(exclude={"attributes", "prediction", "outcome", "contract", "unit"})
        if d.prediction:
            rec["interval_80_lo"], rec["interval_80_hi"] = d.prediction.interval_80
        if d.contract:
            rec.update({f"contract_{k}": v for k, v in d.contract.model_dump().items()})
        records.append(rec)
    return csv_response(records, f"contract-surplus_{snap}.csv")
