"""Build the warehouse end to end: raw views -> staging -> core -> marts.

Each step is a pure function of the previous layer, so the warehouse can always
be rebuilt from ``data/raw``. Pandera contracts guard each boundary.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import duckdb
import pandas as pd

from madden import schemas, warehouse
from madden.config import SNAPSHOTS, MaddenSnapshot, SnapshotKind, get_settings
from madden.ingest.madden import load_snapshot
from madden.matching import match_snapshot
from madden.names import normalize_name

log = logging.getLogger(__name__)


def build_staging(con: duckdb.DuckDBPyConnection) -> None:
    warehouse.create_raw_views(con)
    warehouse.run_sql_file(con, "staging.sql")
    warehouse.run_sql_file(con, "contract_season.sql")


def build_madden_ratings(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    ratings = pd.concat([load_snapshot(s) for s in SNAPSHOTS if s.path.exists()], ignore_index=True)
    ratings = schemas.madden_ratings.validate(ratings)
    warehouse.write_table(con, "core", "madden_ratings", ratings)
    return ratings


def _players_universe(con: duckdb.DuckDBPyConnection, season: int) -> pd.DataFrame:
    players = con.execute(
        """
        SELECT gsis_id, display_name, birth_date
        FROM staging.players
        WHERE COALESCE(last_season, 0) >= ? - 1 AND COALESCE(rookie_season, ?) <= ?
        """,
        [season, season, season],
    ).df()
    players["birth_date"] = pd.to_datetime(players["birth_date"]).dt.date
    players["name_norm"] = players["display_name"].map(normalize_name)
    return players


def _team_rosters(con: duckdb.DuckDBPyConnection, snapshot: MaddenSnapshot) -> pd.DataFrame:
    """Who played where around the snapshot: snap counts cover linemen that box scores miss.

    Launch ratings precede their season, so the prior season's rosters count too.
    """
    seasons = (
        [snapshot.season - 1, snapshot.season] if snapshot.kind == SnapshotKind.LAUNCH else [snapshot.season]
    )
    return con.execute(
        f"""
        SELECT DISTINCT gsis_id, team_abbr, position FROM staging.snaps
        WHERE season IN ({",".join("?" * len(seasons))})
        UNION
        SELECT DISTINCT gsis_id, team_abbr, position FROM staging.player_week
        WHERE season IN ({",".join("?" * len(seasons))})
        """,
        seasons + seasons,
    ).df()


def build_player_match(con: duckdb.DuckDBPyConnection, ratings: pd.DataFrame) -> pd.DataFrame:
    out = []
    for snap in SNAPSHOTS:
        snap_ratings = ratings[ratings["snapshot_id"] == snap.snapshot_id]
        if snap_ratings.empty:
            continue
        matches = match_snapshot(snap_ratings, _players_universe(con, snap.season), _team_rosters(con, snap))
        matches["snapshot_id"] = snap.snapshot_id
        out.append(matches)
        log.info("%s: matched %d / %d", snap.snapshot_id, len(matches), len(snap_ratings))
    match = schemas.player_match.validate(pd.concat(out, ignore_index=True))
    schemas.check_match_coverage(ratings.merge(match[["madden_id", "gsis_id"]], on="madden_id", how="left"))
    warehouse.write_table(con, "core", "player_match", match)
    return match


def build_player_snapshot(con: duckdb.DuckDBPyConnection) -> None:
    """marts.player_snapshot: one row per Madden player per snapshot, joined to identity,
    bio/draft info, and the contract in force that season."""
    con.execute("CREATE SCHEMA IF NOT EXISTS marts")
    con.execute(
        """
        CREATE OR REPLACE TABLE marts.player_snapshot AS
        SELECT
            r.*,
            m.gsis_id, m.match_tier, m.match_score,
            p.display_name AS nfl_name, p.birth_date AS nfl_birth_date, p.position AS nfl_position,
            p.draft_year, p.draft_round, p.draft_pick, p.rookie_season,
            c.apy, c.apy_cap_pct, c.year_signed, c.contract_years, c.guaranteed,
            c.year_signed + c.contract_years - 1 AS contract_end_season
        FROM core.madden_ratings r
        LEFT JOIN core.player_match m USING (madden_id)
        LEFT JOIN staging.players p ON p.gsis_id = m.gsis_id
        LEFT JOIN staging.contract_season c ON c.gsis_id = m.gsis_id AND c.season = r.season
        """
    )


def match_diagnostics(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    rows = con.execute(
        """
        SELECT snapshot_id,
               COUNT(*)                                  AS players,
               COUNT(gsis_id)                            AS matched,
               ROUND(100.0 * COUNT(gsis_id) / COUNT(*), 2) AS match_rate_pct,
               COUNT(apy)                                AS with_contract,
               COUNT(*) FILTER (WHERE match_tier = 'name_dob')      AS tier_name_dob,
               COUNT(*) FILTER (WHERE match_tier = 'name_dob_near') AS tier_name_dob_near,
               COUNT(*) FILTER (WHERE match_tier = 'fuzzy_dob')     AS tier_fuzzy_dob,
               COUNT(*) FILTER (WHERE match_tier = 'fuzzy_team')    AS tier_fuzzy_team
        FROM marts.player_snapshot GROUP BY 1 ORDER BY 1
        """
    ).df()
    return {
        r["snapshot_id"]: {
            k: (int(v) if k != "match_rate_pct" else float(v)) for k, v in r.items() if k != "snapshot_id"
        }
        for r in rows.to_dict("records")
    }


def build() -> dict[str, Any]:
    """Rebuild the whole warehouse from raw data. Returns match diagnostics."""
    from madden.features.build import build_features  # local import: features depend on core tables

    with warehouse.connect() as con:
        build_staging(con)
        ratings = build_madden_ratings(con)
        build_player_match(con, ratings)
        build_player_snapshot(con)
        warehouse.run_sql_file(con, "marts.sql")
        build_features(con)
        diag = match_diagnostics(con)
    out = get_settings().data_dir / "processed" / "match_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(diag, indent=2) + "\n")
    return diag
