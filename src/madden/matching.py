"""Resolve Madden ratings rows to nflverse ``gsis_id`` player IDs.

There is no shared ID between EA's exports and nflverse, so identity is resolved
in tiers, most reliable first, and each side can be claimed at most once:

  1. ``name_dob``       exact normalized name + exact birth date
  2. ``name_dob_near``  exact normalized name + birth date off by a data-entry slip
                         (see :func:`madden.names.dob_near`)
  3. ``fuzzy_dob``      similar, nickname-aware name + exact birth date
  4. ``fuzzy_team``     similar name + played for the same team that season +
                         compatible position family

Birth date is the anchor because it separates homonyms that name+team can't
("Patrick Surtain II" vs his father; two different "Byron Young"s). Position is
*not* a hard block in tiers 1-3: nflverse labels most edge rushers ``LB``/``OLB``
and many interior linemen ``DE``, so position-blocked matching silently drops
~150 front-seven starters per season.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from enum import StrEnum

import pandas as pd

from madden.config import get_settings
from madden.names import dob_near, name_similarity


class MatchTier(StrEnum):
    NAME_DOB = "name_dob"
    NAME_DOB_NEAR = "name_dob_near"
    FUZZY_DOB = "fuzzy_dob"
    FUZZY_TEAM = "fuzzy_team"


TIER_ORDER = list(MatchTier)

MADDEN_FAMILY = {
    "QB": "QB",
    "RB": "SKILL",
    "WR": "SKILL",
    "TE": "SKILL",
    "OL": "OL",
    "EDGE": "FRONT",
    "DL": "FRONT",
    "LB": "FRONT",
    "DB": "DB",
    "ST": "ST",
}
NFLVERSE_FAMILY = {
    "QB": "QB",
    "RB": "SKILL",
    "FB": "SKILL",
    "WR": "SKILL",
    "TE": "SKILL",
    "OT": "OL",
    "OL": "OL",
    "G": "OL",
    "LG": "OL",
    "RG": "OL",
    "LT": "OL",
    "RT": "OL",
    "C": "OL",
    "DE": "FRONT",
    "ED": "FRONT",
    "OLB": "FRONT",
    "DT": "FRONT",
    "NT": "FRONT",
    "IDL": "FRONT",
    "DL": "FRONT",
    "LB": "FRONT",
    "ILB": "FRONT",
    "MLB": "FRONT",
    "CB": "DB",
    "DB": "DB",
    "S": "DB",
    "SAF": "DB",
    "FS": "DB",
    "SS": "DB",
    "K": "ST",
    "P": "ST",
    "LS": "ST",
}

MATCH_COLUMNS = ["madden_id", "gsis_id", "match_tier", "match_score"]


def candidate_pairs(madden: pd.DataFrame, players: pd.DataFrame, team_rosters: pd.DataFrame) -> pd.DataFrame:
    """Every plausible (madden_id, gsis_id) pair with its tier and name score.

    Args:
        madden: one snapshot, with ``madden_id, name_norm, birthday, team_abbr, position_group``.
        players: nflverse universe, with ``gsis_id, name_norm, birth_date``.
        team_rosters: who played where that season: ``gsis_id, team_abbr, position``.
    """
    threshold = get_settings().name_match_threshold
    rows: list[tuple[str, str, str, float]] = []

    # plain-Python lookup tables: (gsis_id, name_norm, birth_date) per name and per birth date
    people: list[tuple[str, str, date]] = list(
        zip(players["gsis_id"], players["name_norm"], players["birth_date"], strict=True)
    )
    by_name: dict[str, list[tuple[str, str, date]]] = defaultdict(list)
    by_dob: dict[date, list[tuple[str, str, date]]] = defaultdict(list)
    for person in people:
        by_name[person[1]].append(person)
        by_dob[person[2]].append(person)

    madden_rows: list[tuple[str, str, date, str, str]] = list(
        zip(
            madden["madden_id"],
            madden["name_norm"],
            madden["birthday"],
            madden["team_abbr"],
            madden["position_group"],
            strict=True,
        )
    )
    for mid, name, bday, _, _ in madden_rows:
        for gid, _, dob in by_name.get(name, []):
            if dob == bday:
                rows.append((mid, gid, MatchTier.NAME_DOB, 100.0))
            elif dob_near(dob, bday):
                rows.append((mid, gid, MatchTier.NAME_DOB_NEAR, 100.0))
        for gid, other, _ in by_dob.get(bday, []):
            score = name_similarity(name, other)
            if threshold <= score < 100:
                rows.append((mid, gid, MatchTier.FUZZY_DOB, score))

    roster = team_rosters.merge(players[["gsis_id", "name_norm"]], on="gsis_id")
    by_team: dict[str, list[tuple[str, str, str | None]]] = defaultdict(list)
    for gid, team, pos, name in zip(
        roster["gsis_id"], roster["team_abbr"], roster["position"], roster["name_norm"], strict=True
    ):
        by_team[team].append((gid, name, NFLVERSE_FAMILY.get(pos)))
    for mid, name, _, team, group in madden_rows:
        family = MADDEN_FAMILY.get(group)
        for gid, other, other_family in by_team.get(team, []):
            if other_family != family:
                continue
            score = name_similarity(name, other)
            if score >= threshold:
                rows.append((mid, gid, MatchTier.FUZZY_TEAM, score))

    return pd.DataFrame(rows, columns=MATCH_COLUMNS)


def resolve(candidates: pd.DataFrame) -> pd.DataFrame:
    """Greedy one-to-one assignment: best tier first, then highest name score.

    Greedy is optimal enough here because tiers are strongly ordered by reliability
    and genuine conflicts are rare (a handful per season); a Hungarian assignment
    would add complexity for no measurable gain.
    """
    if candidates.empty:
        return candidates.copy()
    ranked = candidates.assign(_tier=candidates["match_tier"].map({t: i for i, t in enumerate(TIER_ORDER)}))
    ranked = ranked.sort_values(["_tier", "match_score"], ascending=[True, False], kind="stable")
    used_m: set[str] = set()
    used_p: set[str] = set()
    keep: list[int] = []
    for pos, (mid, gid) in enumerate(zip(ranked["madden_id"], ranked["gsis_id"], strict=True)):
        if mid in used_m or gid in used_p:
            continue
        used_m.add(mid)
        used_p.add(gid)
        keep.append(pos)
    return ranked.iloc[keep].drop(columns="_tier").reset_index(drop=True)


def match_snapshot(madden: pd.DataFrame, players: pd.DataFrame, team_rosters: pd.DataFrame) -> pd.DataFrame:
    matches = resolve(candidate_pairs(madden, players, team_rosters))
    if not (matches["madden_id"].is_unique and matches["gsis_id"].is_unique):
        raise AssertionError("player match is not one-to-one")
    return matches
