"""`madden` command line: the one entry point for every pipeline stage.

madden ingest      pull raw data (Kaggle ratings + nflverse) to data/raw
madden build       rebuild the DuckDB warehouse from raw data
madden train       evaluate models out of time, log to MLflow, write predictions
madden all         ingest + build + train
madden notebooks   re-execute every analysis notebook in place
madden api         serve the REST API
madden app         launch the Streamlit app
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from madden.config import REPO_ROOT

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


@app.callback()
def _setup(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("mlflow", "alembic", "urllib3", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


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


@app.command()
def train() -> None:
    """Rolling-origin evaluation + MLflow logging + out-of-time predictions."""
    from madden.models.train import train_and_register

    result = train_and_register()
    typer.echo(json.dumps(result, indent=2))


@app.command(name="all")
def run_all(skip_kaggle: bool = False) -> None:
    """Ingest, build, and train in one go."""
    ingest(refresh=False, skip_kaggle=skip_kaggle)
    build()
    train()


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
    """Serve the REST API (OpenAPI docs at /docs)."""
    import uvicorn

    uvicorn.run("madden.api.main:app", host=host, port=port, reload=reload)


@app.command(name="app")
def streamlit_app(port: int = 8501) -> None:
    """Launch the Streamlit app."""
    script = Path(__file__).parent / "app" / "streamlit_app.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(port)], check=True
    )


if __name__ == "__main__":
    app()
