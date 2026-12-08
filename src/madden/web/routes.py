"""Web UI routes: full pages for plain requests, HTML fragments for HTMX requests.

Every page calls the same route functions as the JSON API, in-process, so the UI and the API
can never disagree. Imported at the bottom of ``madden.api.main`` (after the API is defined).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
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


templates.env.filters.update(signed=signed, num=num, pct=pct)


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


@router.get("/player")
def player_page(request: Request, db: DB, snapshot: str | None = None) -> Response:
    return page(request, db, "player.html", snapshot, tab="player")
