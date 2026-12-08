"""Extract nflverse tables to immutable, season-partitioned Parquet.

Layout::

    data/raw/nflverse/<table>/season=<yyyy>.parquet   season-scoped tables
    data/raw/nflverse/<table>/all.parquet             league-wide tables (players, teams, contracts)
    data/raw/_manifest.json                           row counts + sha256 per file, for provenance

Extraction is idempotent: a partition that already exists is skipped unless
``refresh=True``. Completed seasons never change, so normal runs only re-pull
the current season.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import nflreadpy as nfl
import polars as pl

from madden.config import get_settings
from madden.ingest.manifest import record

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Table:
    name: str
    loader: Callable[..., pl.DataFrame]
    seasonal: bool
    first_season: int | None = None  # earliest season the source publishes
    drop_cols: tuple[str, ...] = ()


def _player_stats(season: int) -> pl.DataFrame:
    return nfl.load_player_stats(seasons=[season], summary_level="week")


def _player_stats_reg(season: int) -> pl.DataFrame:
    return nfl.load_player_stats(seasons=[season], summary_level="reg")


def _team_stats(season: int) -> pl.DataFrame:
    return nfl.load_team_stats(seasons=[season], summary_level="week")


def _pfr(stat_type: str) -> Callable[[int], pl.DataFrame]:
    def load(season: int) -> pl.DataFrame:
        return nfl.load_pfr_advstats(seasons=[season], stat_type=stat_type, summary_level="week")

    return load


# Play-by-play is ~370 columns; keep only what the impact targets and features read.
PBP_COLUMNS = (
    "game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "play_type",
    "down", "ydstogo", "yardline_100", "qb_dropback", "pass_attempt", "rush_attempt", "sack", "qb_hit",
    "qb_scramble", "two_point_attempt", "passer_player_id", "rusher_player_id", "receiver_player_id",
    "epa", "cpoe", "air_yards", "yards_after_catch", "complete_pass", "interception", "touchdown",
    "pass_touchdown", "rush_touchdown", "first_down", "penalty",
)  # fmt: skip
PARTICIPATION_COLUMNS = (
    "nflverse_game_id", "play_id", "possession_team", "offense_players", "n_offense",
    "was_pressure", "time_to_throw", "number_of_pass_rushers",
)  # fmt: skip


def _pbp(season: int) -> pl.DataFrame:
    return nfl.load_pbp(seasons=[season]).select(PBP_COLUMNS)


def _participation(season: int) -> pl.DataFrame:
    return nfl.load_participation(seasons=[season]).select(PARTICIPATION_COLUMNS)


TABLES: tuple[Table, ...] = (
    Table("players", nfl.load_players, seasonal=False),
    Table("teams", nfl.load_teams, seasonal=False),
    # `cols` is a nested list column (raw OTC bookkeeping) with no analytic value
    Table("contracts", nfl.load_contracts, seasonal=False, drop_cols=("cols",)),
    Table("draft_picks", lambda: nfl.load_draft_picks(seasons=True), seasonal=False),
    Table("player_stats_week", _player_stats, seasonal=True),
    # official season totals (e.g. CPOE is computed from plays, so it can't be re-derived from weeks)
    Table("player_stats_reg", _player_stats_reg, seasonal=True),
    Table("team_stats_week", _team_stats, seasonal=True),
    Table("snap_counts", lambda s: nfl.load_snap_counts(seasons=[s]), seasonal=True, first_season=2012),
    Table("pfr_def_week", _pfr("def"), seasonal=True, first_season=2018),
    Table("pfr_pass_week", _pfr("pass"), seasonal=True, first_season=2018),
    Table("pfr_rec_week", _pfr("rec"), seasonal=True, first_season=2018),
    Table("pbp", _pbp, seasonal=True, first_season=1999),
    # who was on the field each play (+ NGS/FTN pressure and time to throw): blocking credit
    Table("participation", _participation, seasonal=True, first_season=2016),
    Table("schedules", lambda s: nfl.load_schedules(seasons=[s]), seasonal=True),
)


def _write(df: pl.DataFrame, path: Path, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.write_parquet(tmp, compression="zstd")
    tmp.replace(path)  # atomic: a crashed run never leaves a half-written partition
    record(path, rows=df.height, source=source)
    log.info("wrote %s (%d rows)", path, df.height)


def extract(tables: list[str] | None = None, seasons: list[int] | None = None, refresh: bool = False) -> None:
    """Pull nflverse tables to ``data/raw/nflverse``.

    Args:
        tables: subset of table names; default all.
        seasons: seasons for seasonal tables; default the configured range.
        refresh: re-download partitions that already exist.
    """
    settings = get_settings()
    seasons = seasons or settings.seasons
    for table in TABLES:
        if tables and table.name not in tables:
            continue
        out_dir = settings.nflverse_dir / table.name
        if not table.seasonal:
            path = out_dir / "all.parquet"
            if path.exists() and not refresh:
                log.info("skip %s (exists)", path)
                continue
            df = table.loader()
            _write(df.drop([c for c in table.drop_cols if c in df.columns]), path, f"nflreadpy:{table.name}")
            continue
        for season in seasons:
            if table.first_season and season < table.first_season:
                continue
            path = out_dir / f"season={season}.parquet"
            # the latest season may still be gaining weeks/contract updates: always re-pull it
            if path.exists() and not refresh and season < settings.last_season:
                log.info("skip %s (exists)", path)
                continue
            df = table.loader(season)
            _write(
                df.drop([c for c in table.drop_cols if c in df.columns]),
                path,
                f"nflreadpy:{table.name}:{season}",
            )
