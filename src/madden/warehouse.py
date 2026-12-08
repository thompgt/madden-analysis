"""DuckDB warehouse: the single queryable store behind notebooks, models, API, and UI.

Layers (DuckDB schemas):

* ``raw``      zero-copy views over the Parquet extracts in ``data/raw``
* ``staging``  typed, regular-season-only tables (``sql/staging.sql``)
* ``core``     resolved entities: Madden snapshots, player matches
* ``marts``    analysis/model-ready tables: player-snapshot facts, features, predictions

The database file is a build artifact (gitignored); ``madden build`` recreates it
from raw data in about a minute.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import resources

import duckdb
import pandas as pd

from madden.config import get_settings

log = logging.getLogger(__name__)


@contextmanager
def connect(read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    path = get_settings().warehouse_path
    if read_only and not path.exists():
        raise FileNotFoundError(f"warehouse not built: {path} (run `madden build`)")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path), read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def query(sql: str, params: list[object] | None = None) -> pd.DataFrame:
    """Run a read-only query and return a DataFrame (convenience for notebooks and the API)."""
    with connect(read_only=True) as con:
        return con.execute(sql, params or []).df()


def create_raw_views(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")
    root = get_settings().nflverse_dir
    for table_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        glob = (table_dir / "*.parquet").as_posix()
        con.execute(
            f"CREATE OR REPLACE VIEW raw.{table_dir.name} AS "
            f"SELECT * FROM read_parquet('{glob}', union_by_name = true)"
        )
        log.info("raw.%s -> %s", table_dir.name, glob)


def run_sql_file(con: duckdb.DuckDBPyConnection, name: str) -> None:
    sql = resources.files("madden.sql").joinpath(name).read_text(encoding="utf-8")
    con.execute(sql)


def write_table(con: duckdb.DuckDBPyConnection, schema: str, name: str, df: pd.DataFrame) -> None:
    """Replace ``schema.name`` with the contents of ``df``."""
    con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    con.register("_df", df)
    try:
        con.execute(f"CREATE OR REPLACE TABLE {schema}.{name} AS SELECT * FROM _df")
    finally:
        con.unregister("_df")
    log.info("%s.%s: %d rows", schema, name, len(df))


def read_table(con: duckdb.DuckDBPyConnection, qualified_name: str) -> pd.DataFrame:
    return con.execute(f"SELECT * FROM {qualified_name}").df()
