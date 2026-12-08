"""`madden` command line: the one entry point for every pipeline stage.

madden ingest      pull raw data (Kaggle ratings + nflverse) to data/raw
madden build       rebuild the DuckDB warehouse from raw data
madden train       drift gate, AutoML + model zoo out of time, MLflow registry, predictions
madden all         ingest + build + train
madden notebooks   re-execute every analysis notebook in place
madden api         serve the REST API and the web UI (http://127.0.0.1:8000)
madden up          run whatever pipeline stages are missing, then serve (one-command start)
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from typing import Annotated

import typer

from madden.config import REPO_ROOT

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


LogFormat = Annotated[str | None, typer.Option(help="text or json (default: MADDEN_LOG_FORMAT, else text).")]


@app.callback()
def _setup(
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False, log_format: LogFormat = None
) -> None:
    from madden.config import get_settings
    from madden.logs import configure

    configure(log_format or get_settings().log_format, logging.DEBUG if verbose else logging.INFO)


@app.command()
def ingest(
    refresh: Annotated[bool, typer.Option(help="Re-download partitions that already exist.")] = False,
    skip_kaggle: Annotated[
        bool, typer.Option(help="Only pull nflverse (no Kaggle credentials needed).")
    ] = False,
) -> None:
    """Pull Madden snapshots from Kaggle and nflverse tables to data/raw."""
    from madden.ingest import madden as madden_ingest
    from madden.ingest import nflverse

    madden_ingest.migrate_legacy_layout()
    if not skip_kaggle:
        madden_ingest.download(refresh=refresh)
    nflverse.extract(refresh=refresh)


@app.command()
def build() -> None:
    """Rebuild the DuckDB warehouse (staging -> core -> marts -> features)."""
    from madden.pipeline import build as build_warehouse

    typer.echo(json.dumps(build_warehouse(), indent=2))


AllowDrift = Annotated[bool, typer.Option(help="Score even if the newest release fails the drift gate.")]
TimeBudget = Annotated[
    float | None, typer.Option(help="Seconds of AutoML search per training window (default from settings).")
]


@app.command()
def train(allow_drift: AllowDrift = False, time_budget: TimeBudget = None) -> None:
    """Drift gate, rolling-origin evaluation + AutoML, registry promotion, out-of-time predictions."""
    from madden.models.drift import DriftError
    from madden.models.train import train_and_register

    try:
        result = train_and_register(allow_drift=allow_drift, time_budget=time_budget)
    except DriftError as e:
        typer.echo(f"drift gate failed: {e}", err=True)
        raise typer.Exit(2) from e
    typer.echo(json.dumps(result, indent=2))


@app.command(name="all")
def run_all(
    skip_kaggle: bool = False, allow_drift: AllowDrift = False, time_budget: TimeBudget = None
) -> None:
    """Ingest, build, and train in one go."""
    ingest(refresh=False, skip_kaggle=skip_kaggle)
    build()
    train(allow_drift=allow_drift, time_budget=time_budget)


@app.command()
def notebooks() -> None:
    """Re-execute every notebook in place so outputs always match the current data."""
    for nb in sorted((REPO_ROOT / "notebooks").glob("0*.ipynb")):
        typer.echo(f"executing {nb.name}")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                "--ExecutePreprocessor.timeout=900",
                str(nb),
            ],
            check=True,
        )


@app.command()
def api(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Serve the REST API (docs at /docs) and the web UI (at /)."""
    import uvicorn

    uvicorn.run("madden.api.main:app", host=host, port=port, reload=reload, log_config=None)


def _free_port(host: str, preferred: int, tries: int = 20) -> int:
    import socket

    for port in range(preferred, preferred + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise typer.BadParameter(f"no free port in {preferred}-{preferred + tries - 1}")


def _missing_stages() -> list[str]:
    """Pipeline stages whose outputs aren't on disk yet, in run order."""
    import duckdb

    from madden.config import SNAPSHOTS, get_settings

    s = get_settings()
    stages = []
    have_raw = all(snap.path.exists() for snap in SNAPSHOTS) and any(s.nflverse_dir.glob("**/*.parquet"))
    if not have_raw:
        stages.append("ingest")
    if not have_raw or not s.warehouse_path.exists():
        return [*stages, "build", "train"]
    try:
        with duckdb.connect(str(s.warehouse_path), read_only=True) as con:
            scored = con.execute("SELECT COUNT(*) FROM marts.predictions").fetchone()[0]  # type: ignore[index]
    except duckdb.Error:
        return [*stages, "build", "train"]
    if not scored or not (s.models_dir / "selection.json").exists():
        stages.append("train")
    return stages


@app.command()
def up(
    host: str = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Preferred port; the next free one is used if taken.")] = 8000,
    skip_kaggle: Annotated[bool, typer.Option(help="Don't download Madden ratings from Kaggle.")] = False,
    rebuild: Annotated[bool, typer.Option(help="Rebuild and retrain even if outputs exist.")] = False,
    allow_drift: AllowDrift = False,
    time_budget: TimeBudget = None,
    open_browser: Annotated[bool, typer.Option("--open", help="Open the web UI in a browser.")] = False,
) -> None:
    """One-command start: run only the pipeline stages whose outputs are missing, then serve the app."""
    log = logging.getLogger("madden.up")
    stages = ["build", "train"] if rebuild else _missing_stages()
    if rebuild and "ingest" in _missing_stages():
        stages.insert(0, "ingest")
    log.info("pipeline stages to run: %s", ", ".join(stages) or "none (everything is up to date)")
    if "ingest" in stages:
        ingest(refresh=False, skip_kaggle=skip_kaggle)
    if "build" in stages:
        build()
    if "train" in stages:
        train(allow_drift=allow_drift, time_budget=time_budget)

    chosen = _free_port(host, port)
    if chosen != port:
        log.warning("port %d is in use, serving on %d instead", port, chosen)
    url = f"http://{host}:{chosen}/ui"
    typer.secho(f"\n  Madden vs Reality: {url}  (API docs: http://{host}:{chosen}/docs)\n", bold=True)
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.5, webbrowser.open, [url]).start()
    api(host=host, port=chosen, reload=False)


if __name__ == "__main__":
    app()
