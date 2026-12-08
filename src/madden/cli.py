"""`madden` command line: the one entry point for every pipeline stage.

madden ingest      pull raw data (Kaggle ratings + nflverse) to data/raw
madden build       rebuild the DuckDB warehouse from raw data
madden train       drift gate, AutoML + model zoo out of time, MLflow registry, predictions
madden all         ingest + build + train
madden notebooks   re-execute every analysis notebook in place
madden api         serve the REST API and the web UI (http://127.0.0.1:8000)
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


if __name__ == "__main__":
    app()
