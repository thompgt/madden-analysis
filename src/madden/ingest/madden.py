"""Download Madden ratings snapshots from Kaggle and harmonize them to one schema.

EA doesn't publish a bulk ratings export; community Kaggle mirrors do. Each
Madden release's export uses different column names, position labels, and date
formats, so :func:`load_snapshot` maps every version onto the Madden 26 schema
(snake_case attribute names) plus a derived ``position_group``.
"""

from __future__ import annotations

import logging
import re

import pandas as pd

from madden.config import SNAPSHOTS, MaddenSnapshot, get_settings
from madden.ingest.manifest import record
from madden.names import normalize_name

log = logging.getLogger(__name__)

# Canonical rating attributes (Madden 26 names). Every snapshot is reduced to these.
ATTRIBUTES: tuple[str, ...] = (
    "rating",
    "speed",
    "acceleration",
    "agility",
    "change_of_direction",
    "strength",
    "jumping",
    "stamina",
    "injury",
    "toughness",
    "awareness",
    "play_recognition",
    "carrying",
    "trucking",
    "stiff_arm",
    "spin_move",
    "juke_move",
    "break_tackle",
    "ball_carrier_vision",
    "catching",
    "catch_in_traffic",
    "spectacular_catch",
    "release",
    "short_route_running",
    "medium_route_running",
    "deep_route_running",
    "pass_block",
    "pass_block_finesse",
    "pass_block_power",
    "run_block",
    "run_block_finesse",
    "run_block_power",
    "lead_block",
    "impact_blocking",
    "tackle",
    "pursuit",
    "hit_power",
    "block_shedding",
    "power_moves",
    "finesse_moves",
    "man_coverage",
    "zone_coverage",
    "press",
    "throw_power",
    "throw_accuracy_short",
    "throw_accuracy_mid",
    "throw_accuracy_deep",
    "throw_on_the_run",
    "throw_under_pressure",
    "play_action",
    "break_sack",
    "kick_power",
    "kick_accuracy",
    "kick_return",
)

# Old-export names that don't snake_case cleanly onto the canonical name.
_ALIASES = {
    "overall_rating": "rating",
    "overall": "rating",  # Madden 23's `overall_rating` after the `_rating` suffix is stripped
    "full_name": "name",
    "full_name_for_search": "name",
    "b_cvision": "ball_carrier_vision",  # Madden 23's `bCVision_rating`
    "lead_blocking": "lead_block",
    "run_blocking": "run_block",
    "pass_blocking": "pass_block",
    "plyr_birthdate": "birthday",
    "birthdate": "birthday",
    "years_pro": "years_pro",
    "jersey_num": "number",
    "jersey_number": "number",
    "player_handedness": "dominant_hand",
    "player_handness": "dominant_hand",
    "plyr_handedness": "dominant_hand",
    "team_id": "team_id",
}

# Madden 21-24 position codes. OLBs are split by archetype in `_position_group`.
_LEGACY_POSITION_GROUP = {
    "QB": "QB",
    "HB": "RB",
    "FB": "RB",
    "WR": "WR",
    "TE": "TE",
    "LT": "OL",
    "LG": "OL",
    "C": "OL",
    "RG": "OL",
    "RT": "OL",
    "LE": "EDGE",
    "RE": "EDGE",
    "DT": "DL",
    "MLB": "LB",
    "LOLB": "LB",
    "ROLB": "LB",
    "CB": "DB",
    "FS": "DB",
    "SS": "DB",
    "K": "ST",
    "P": "ST",
    "LS": "ST",
}

MODERN_POSITION_GROUP = {
    "Quarterback": "QB",
    "Halfback": "RB",
    "Fullback": "RB",
    "Wide Receiver": "WR",
    "Tight End": "TE",
    "Left Tackle": "OL",
    "Left Guard": "OL",
    "Center": "OL",
    "Right Guard": "OL",
    "Right Tackle": "OL",
    "Left Edge": "EDGE",
    "Right Edge": "EDGE",
    "Defensive Tackle": "DL",
    "Mike Backer": "LB",
    "Sam Backer": "LB",
    "Weak Backer": "LB",
    "Cornerback": "DB",
    "Free Safety": "DB",
    "Strong Safety": "DB",
    "Kicker": "ST",
    "Punter": "ST",
    "Long Snapper": "ST",
}

POSITION_GROUPS = ("QB", "RB", "WR", "TE", "OL", "EDGE", "DL", "LB", "DB", "ST")

# Madden team nickname -> nflverse team_abbr. Covers renames/relocations across releases.
TEAM_NICK_TO_ABBR = {
    "Cardinals": "ARI",
    "Falcons": "ATL",
    "Ravens": "BAL",
    "Bills": "BUF",
    "Panthers": "CAR",
    "Bears": "CHI",
    "Bengals": "CIN",
    "Browns": "CLE",
    "Cowboys": "DAL",
    "Broncos": "DEN",
    "Lions": "DET",
    "Packers": "GB",
    "Texans": "HOU",
    "Colts": "IND",
    "Jaguars": "JAX",
    "Chiefs": "KC",
    "Raiders": "LV",
    "Chargers": "LAC",
    "Rams": "LA",
    "Dolphins": "MIA",
    "Vikings": "MIN",
    "Patriots": "NE",
    "Saints": "NO",
    "Giants": "NYG",
    "Jets": "NYJ",
    "Eagles": "PHI",
    "Steelers": "PIT",
    "49ers": "SF",
    "Seahawks": "SEA",
    "Buccaneers": "TB",
    "Titans": "TEN",
    "Commanders": "WAS",
    "Redskins": "WAS",
    "Football Team": "WAS",
}


def _snake(col: str) -> str:
    col = col.strip().removesuffix("_rating")
    col = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", col)
    return re.sub(r"[^a-z0-9]+", "_", col.lower()).strip("_")


def _position_group(position: str, archetype: object) -> str:
    if position in MODERN_POSITION_GROUP:
        return MODERN_POSITION_GROUP[position]
    group = _LEGACY_POSITION_GROUP.get(position, "Other")
    # Old releases list every outside linebacker as LOLB/ROLB; the archetype says whether
    # he's a pass rusher (an edge player in any modern scheme) or an off-ball linebacker.
    if position in {"LOLB", "ROLB"} and isinstance(archetype, str) and "PassRush" in archetype:
        return "EDGE"
    return group


def _parse_birthday(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):  # Excel serial dates (Madden 24 export)
        return pd.to_datetime(series, unit="D", origin="1899-12-30").dt.date
    text = series.astype(str).str.strip()
    parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    for fmt in ("%m/%d/%Y", "%m/%d/%y"):
        parsed = parsed.fillna(pd.to_datetime(text, format=fmt, errors="coerce"))
    # two-digit years: pandas maps 00-68 -> 20xx, which is right for every active player
    return parsed.dt.date


def _team_abbr(team: pd.Series) -> pd.Series:
    nick = team.astype(str).str.strip()
    # Madden 26 uses full names ("Cincinnati Bengals", "NY Giants"): the last token is the nickname
    nick = nick.where(nick.isin(TEAM_NICK_TO_ABBR.keys()), nick.str.split().str[-1])
    return nick.map(TEAM_NICK_TO_ABBR)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """A column, or an all-missing column when this Madden release doesn't export it."""
    return df[name] if name in df.columns else pd.Series(pd.NA, index=df.index, dtype="object")


def load_snapshot(snapshot: MaddenSnapshot) -> pd.DataFrame:
    """Read one snapshot's raw CSV and return it in the canonical schema."""
    raw = pd.read_csv(snapshot.path, low_memory=False, encoding_errors="replace")
    df = raw.rename(columns=lambda c: _ALIASES.get(_snake(c), _snake(c)))
    if "name" not in df.columns and {"first_name", "last_name"} <= set(df.columns):
        df["name"] = df["first_name"] + " " + df["last_name"]
    if "id" not in df.columns:
        key = df["primary_key"] if "primary_key" in df.columns else df.index.to_series()
        df["id"] = key.astype(str)
    df = df[
        df["position"].astype(str).str.fullmatch(r"[A-Za-z ]+")
    ].copy()  # drops junk rows (e.g. position "1")

    out = pd.DataFrame(
        {
            "snapshot_id": snapshot.snapshot_id,
            "season": snapshot.season,
            "madden_id": snapshot.snapshot_id + ":" + df["id"].astype(str),
            "name": df["name"].astype(str).str.strip(),
            "birthday": _parse_birthday(df["birthday"]),
            "team_abbr": _team_abbr(df["team"]),
            "position": df["position"].astype(str),
            "archetype": _col(df, "archetype"),
            "age": pd.to_numeric(_col(df, "age"), errors="coerce"),
            "years_pro": pd.to_numeric(_col(df, "years_pro"), errors="coerce"),
            "height_in": pd.to_numeric(_col(df, "height"), errors="coerce"),
            "weight_lb": pd.to_numeric(_col(df, "weight"), errors="coerce"),
            "college": _col(df, "college"),
            "dominant_hand": _col(df, "dominant_hand"),
        }
    )
    out["position_group"] = [
        _position_group(p, a) for p, a in zip(out["position"], out["archetype"], strict=True)
    ]
    out["name_norm"] = out["name"].map(normalize_name)
    for attr in ATTRIBUTES:
        out[attr] = pd.to_numeric(df[attr], errors="coerce") if attr in df.columns else pd.NA
    out[list(ATTRIBUTES)] = out[list(ATTRIBUTES)].astype("Float64")
    return out.reset_index(drop=True)


def download(refresh: bool = False) -> None:
    """Download every registered snapshot from Kaggle (needs KAGGLE_USERNAME/KAGGLE_KEY)."""
    from kaggle.api.kaggle_api_extended import KaggleApi  # import is slow and reads credentials

    api = KaggleApi()
    api.authenticate()
    for snap in SNAPSHOTS:
        if snap.path.exists() and not refresh:
            log.info("skip %s (exists)", snap.path)
            continue
        snap.path.parent.mkdir(parents=True, exist_ok=True)
        api.dataset_download_files(snap.kaggle_dataset, path=str(snap.path.parent), unzip=True)
        rows = sum(1 for _ in snap.path.open(encoding="utf-8", errors="replace")) - 1
        record(snap.path, rows=rows, source=f"kaggle:{snap.kaggle_dataset}")


def migrate_legacy_layout() -> None:
    """Move CSVs from the pre-package layout (data/raw/*.csv) into data/raw/kaggle/<dataset>/."""
    settings = get_settings()
    legacy = {
        "m26_wk15": settings.raw_dir / "Madden_26_Player_Ratings_Week-15.csv",
        "m21_launch": settings.raw_dir / "madden_history" / "m21" / "madden21_ratings.csv",
        "m23_launch": settings.raw_dir / "madden_history" / "m23" / "Madden23Ratings.csv",
        "m24_wk13": settings.raw_dir / "madden_history" / "m24" / "maddennfl24fullplayerratings.csv",
    }
    for snap in SNAPSHOTS:
        src = legacy.get(snap.snapshot_id)
        if src and src.exists() and not snap.path.exists():
            snap.path.parent.mkdir(parents=True, exist_ok=True)
            src.replace(snap.path)
            rows = sum(1 for _ in snap.path.open(encoding="utf-8", errors="replace")) - 1
            record(snap.path, rows=rows, source=f"kaggle:{snap.kaggle_dataset}")
            log.info("moved %s -> %s", src, snap.path)
