from datetime import date

import pandas as pd

from madden.matching import MatchTier, candidate_pairs, match_snapshot, resolve
from madden.names import normalize_name


def _madden(rows: list[tuple[str, str, date, str, str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["madden_id", "name", "birthday", "team_abbr", "position_group"])
    df["name_norm"] = df["name"].map(normalize_name)
    return df


def _players(rows: list[tuple[str, str, date]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["gsis_id", "display_name", "birth_date"])
    df["name_norm"] = df["display_name"].map(normalize_name)
    return df


NO_ROSTERS = pd.DataFrame(columns=["gsis_id", "team_abbr", "position"])


def test_birth_date_separates_father_and_son() -> None:
    madden = _madden([("m1", "Patrick Surtain II", date(2000, 4, 14), "DEN", "DB")])
    players = _players(
        [("dad", "Patrick Surtain", date(1976, 6, 19)), ("son", "Pat Surtain II", date(2000, 4, 14))]
    )
    out = match_snapshot(madden, players, NO_ROSTERS)
    assert out.set_index("madden_id").loc["m1", "gsis_id"] == "son"
    assert out.set_index("madden_id").loc["m1", "match_tier"] == MatchTier.FUZZY_DOB


def test_edge_rusher_labelled_lb_by_nflverse_still_matches() -> None:
    # position is not a blocking key for birth-date tiers: nflverse calls Micah Parsons an LB
    madden = _madden([("m1", "Micah Parsons", date(1999, 5, 26), "GB", "EDGE")])
    players = _players([("p1", "Micah Parsons", date(1999, 5, 26))])
    out = match_snapshot(madden, players, NO_ROSTERS)
    assert out.iloc[0]["match_tier"] == MatchTier.NAME_DOB


def test_birth_date_typo_matches_in_near_tier() -> None:
    madden = _madden([("m1", "Quinnen Williams", date(1997, 12, 20), "DAL", "DL")])
    players = _players([("p1", "Quinnen Williams", date(1997, 12, 21))])
    assert match_snapshot(madden, players, NO_ROSTERS).iloc[0]["match_tier"] == MatchTier.NAME_DOB_NEAR


def test_fuzzy_team_tier_requires_compatible_position_family() -> None:
    madden = _madden([("m1", "Kamren Curl", date(1999, 3, 31), "LA", "DB")])
    players = _players(
        [
            ("p1", "Kam Curl", date(1999, 3, 3)),  # DOB too far for the near tier
            ("p2", "Kam Curl", date(1990, 1, 1)),  # same name, an offensive lineman
        ]
    )
    rosters = pd.DataFrame(
        [("p1", "LA", "S"), ("p2", "LA", "OT")], columns=["gsis_id", "team_abbr", "position"]
    )
    out = match_snapshot(madden, players, rosters)
    assert out.iloc[0]["gsis_id"] == "p1"
    assert out.iloc[0]["match_tier"] == MatchTier.FUZZY_TEAM


def test_resolution_is_one_to_one_and_prefers_better_tier() -> None:
    cand = pd.DataFrame(
        [
            ("m1", "p1", MatchTier.FUZZY_TEAM, 95.0),
            ("m2", "p1", MatchTier.NAME_DOB, 100.0),  # m2 has the stronger claim on p1
            ("m1", "p2", MatchTier.FUZZY_DOB, 88.0),
        ],
        columns=["madden_id", "gsis_id", "match_tier", "match_score"],
    )
    out = resolve(cand).set_index("madden_id")["gsis_id"].to_dict()
    assert out == {"m2": "p1", "m1": "p2"}


def test_no_match_below_threshold() -> None:
    madden = _madden([("m1", "Josh Allen", date(1996, 5, 21), "BUF", "QB")])
    players = _players([("p1", "Kyle Allen", date(1996, 5, 21))])
    assert candidate_pairs(madden, players, NO_ROSTERS).empty
