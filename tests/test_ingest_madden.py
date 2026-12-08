from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from madden.config import SNAPSHOTS_BY_ID
from madden.ingest.madden import _parse_birthday, _position_group, _snake, _team_abbr, load_snapshot


@pytest.mark.parametrize(
    ("col", "expected"),
    [
        ("throwAccuracyShort_rating", "throw_accuracy_short"),
        ("Throw Accuracy Short", "throw_accuracy_short"),
        ("overall_rating", "overall"),
        ("plyrBirthdate", "plyr_birthdate"),
        (" Total Salary ", "total_salary"),
    ],
)
def test_snake(col: str, expected: str) -> None:
    assert _snake(col) == expected


def test_parse_birthday_formats() -> None:
    assert _parse_birthday(pd.Series(["2000-03-01"])).iloc[0] == date(2000, 3, 1)
    assert _parse_birthday(pd.Series(["5/23/1991"])).iloc[0] == date(1991, 5, 23)
    assert _parse_birthday(pd.Series(["5/23/91"])).iloc[0] == date(1991, 5, 23)
    assert _parse_birthday(pd.Series([35825])).iloc[0] == date(1998, 1, 30)  # Excel serial (Madden 24)


def test_position_group_splits_outside_linebackers_by_archetype() -> None:
    assert _position_group("ROLB", "OLB_PassRusher") == "EDGE"
    assert _position_group("LOLB", "OLB_PassCoverage") == "LB"
    assert _position_group("Right Edge", None) == "EDGE"
    assert _position_group("HB", None) == "RB"


def test_team_abbr_handles_full_names_and_relocations() -> None:
    teams = pd.Series(["Cincinnati Bengals", "NY Giants", "San Francisco 49ers", "Redskins", "Raiders"])
    assert _team_abbr(teams).tolist() == ["CIN", "NYG", "SF", "WAS", "LV"]


def _write(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_load_snapshot_harmonizes_madden23_schema(data_dir: Path) -> None:
    snap = SNAPSHOTS_BY_ID["m23_launch"]
    _write(
        snap.path,
        pd.DataFrame(
            {
                "primaryKey": [1],
                "fullNameForSearch": ["Aaron Donald"],
                "plyrBirthdate": ["5/23/91"],
                "team": ["Rams"],
                "position": ["RE"],
                "archetype": ["DE_PowerRusher"],
                "overall_rating": [99],
                "bCVision_rating": [49],
                "powerMoves_rating": [97],
                "age": [31],
                "yearsPro": [8],
            }
        ),
    )
    out = load_snapshot(snap).iloc[0]
    assert out["madden_id"] == "m23_launch:1"
    assert out["rating"] == 99 and out["ball_carrier_vision"] == 49 and out["power_moves"] == 97
    assert out["birthday"] == date(1991, 5, 23)
    assert (out["team_abbr"], out["position_group"], out["years_pro"]) == ("LA", "EDGE", 8)
    assert pd.isna(out["throw_power"])  # attribute absent from the export -> missing, not zero
