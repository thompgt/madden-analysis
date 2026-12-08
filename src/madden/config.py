"""Project configuration: paths, seasons, and the registry of Madden rating snapshots.

Every setting can be overridden with an environment variable prefixed ``MADDEN_``
(e.g. ``MADDEN_DATA_DIR=/mnt/data``), which is how tests and CI point the
pipeline at fixture data without touching code.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MADDEN_", env_file=".env", extra="ignore")

    data_dir: Path = REPO_ROOT / "data"
    # MLflow 3 retired the file store; SQLite is the recommended local backend
    mlflow_tracking_uri: str = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"
    mlflow_artifact_uri: str = (REPO_ROOT / "mlartifacts").as_uri()
    mlflow_experiment: str = "madden-impact"
    registered_model: str = "madden-impact"  # MLflow Model Registry name; alias "champion" serves
    automl_time_budget: float = 60.0  # seconds of FLAML search per training window
    drift_max_share: float = 0.35  # fail scoring if more features than this shift majorly (PSI > 0.25)
    promotion_alpha: float = 0.05  # a challenger replaces the champion only if p < alpha
    # first and last NFL seasons pulled from nflverse; 2018 is the first season with PFR advanced stats
    first_season: int = 2018
    last_season: int = 2025
    name_match_threshold: float = 85.0
    log_format: str = "text"  # "text" for terminals, "json" for one JSON object per line

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def nflverse_dir(self) -> Path:
        return self.raw_dir / "nflverse"

    @property
    def kaggle_dir(self) -> Path:
        return self.raw_dir / "kaggle"

    @property
    def warehouse_path(self) -> Path:
        return self.data_dir / "warehouse" / "madden.duckdb"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"

    @property
    def seasons(self) -> list[int]:
        return list(range(self.first_season, self.last_season + 1))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


class SnapshotKind(StrEnum):
    """When in the football calendar a ratings snapshot was taken."""

    LAUNCH = "launch"  # preseason release: no information from the season it rates
    IN_SEASON = "in_season"  # weekly roster update: already reflects games played so far


@dataclass(frozen=True)
class MaddenSnapshot:
    """One published set of Madden ratings, pinned to the NFL timeline.

    ``cutoff_week`` is the last regular-season week whose games the ratings could
    have seen. Anything at or before it is *feature* territory; only weeks after
    it may be used as a prediction target. Launch ratings have cutoff 0.
    """

    snapshot_id: str
    madden_version: int
    season: int
    kind: SnapshotKind
    cutoff_week: int
    published: date
    kaggle_dataset: str
    filename: str

    @property
    def path(self) -> Path:
        return get_settings().kaggle_dir / self.kaggle_dataset.replace("/", "__") / self.filename


# Ordered by season. Evidence for each cutoff:
#  - m21: Kaggle upload 2020-08-11, before the 2020 season kicked off (2020-09-10).
#  - m23: file's own `iteration` column is "launch-ratings"; uploaded 2022-08-09.
#  - m24: uploaded Saturday 2023-12-09; the latest roster update by then was EA's mid-week Week 14
#         update, which reflects games through Week 13.
#  - m26: EA's "Week 15" roster update (filename), which reflects games through Week 14.
SNAPSHOTS: tuple[MaddenSnapshot, ...] = (
    MaddenSnapshot(
        "m21_launch",
        21,
        2020,
        SnapshotKind.LAUNCH,
        0,
        date(2020, 8, 11),
        "daniel0x5000/madden-21-player-ratings",
        "madden21_ratings.csv",
    ),
    MaddenSnapshot(
        "m23_launch",
        23,
        2022,
        SnapshotKind.LAUNCH,
        0,
        date(2022, 8, 9),
        "austinreese/madden-23-player-ratings",
        "Madden23Ratings.csv",
    ),
    MaddenSnapshot(
        "m24_wk13",
        24,
        2023,
        SnapshotKind.IN_SEASON,
        13,
        date(2023, 12, 9),
        "daniel0x5000/madden-24-player-ratings",
        "maddennfl24fullplayerratings.csv",
    ),
    MaddenSnapshot(
        "m26_wk15",
        26,
        2025,
        SnapshotKind.IN_SEASON,
        14,
        date(2025, 12, 22),
        "flynn28/madden-26-week-15-player-ratings",
        "Madden_26_Player_Ratings_Week-15.csv",
    ),
)

SNAPSHOTS_BY_ID = {s.snapshot_id: s for s in SNAPSHOTS}
LATEST_SNAPSHOT = SNAPSHOTS[-1]

# Last regular-season week by season (17-game schedule from 2021).
REGULAR_SEASON_WEEKS = {2018: 17, 2019: 17, 2020: 17, 2021: 18, 2022: 18, 2023: 18, 2024: 18, 2025: 18}
