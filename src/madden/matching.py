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
    "QB": "QB", "RB": "SKILL", "WR": "SKILL", "TE": "SKILL", "OL": "OL",
    "EDGE": "FRONT", "DL": "FRONT", "LB": "FRONT", "DB": "DB", "ST": "ST",
}
NFLVERSE_FAMILY = {
    "QB": "QB", "RB": "SKILL", "FB": "SKILL", "WR": "SKILL", "TE": "SKILL",
    "OT": "OL", "OL": "OL", "G": "OL", "LG": "OL", "RG": "OL", "LT": "OL", "RT": "OL", "C": "OL",
    "DE": "FRONT", "ED": "FRONT", "OLB": "FRONT", "DT": "FRONT", "NT": "FRONT", "IDL": "FRONT",
    "DL": "FRONT", "LB": "FRONT", "ILB": "FRONT", "MLB": "FRONT",
    "CB": "DB", "DB": "DB", "S": "DB", "SAF": "DB", "FS": "DB", "SS": "DB",
    "K": "ST", "P": "ST", "LS": "ST",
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

    by_name = {k: g for k, g in players.groupby("name_norm")}
    by_dob = {k: g for k, g in players.groupby("birth_date")}
    for m in madden.itertuples(index=False):
        for p in by_name.get(m.name_norm, players.iloc[:0]).itertuples(index=False):
            if p.birth_date == m.birthday:
                rows.append((m.madden_id, p.gsis_id, MatchTier.NAME_DOB, 100.0))
            elif dob_near(p.birth_date, m.birthday):
                rows.append((m.madden_id, p.gsis_id, MatchTier.NAME_DOB_NEAR, 100.0))
        for p in by_dob.get(m.birthday, players.iloc[:0]).itertuples(index=False):
            score = name_similarity(m.name_norm, p.name_norm)
            if threshold <= score < 100:
                rows.append((m.madden_id, p.gsis_id, MatchTier.FUZZY_DOB, score))

    roster = team_rosters.merge(players[["gsis_id", "name_norm"]], on="gsis_id")
    roster["family"] = roster["position"].map(NFLVERSE_FAMILY)
    by_team = {k: g for k, g in roster.groupby("team_abbr")}
    for m in madden.itertuples(index=False):
        family = MADDEN_FAMILY.get(m.position_group)
        for p in by_team.get(m.team_abbr, roster.iloc[:0]).itertuples(index=False):
            if p.family != family:
                continue
            score = name_similarity(m.name_norm, p.name_norm)
            if score >= threshold:
                rows.append((m.madden_id, p.gsis_id, MatchTier.FUZZY_TEAM, score))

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
    keep = []
    for row in ranked.itertuples(index=False):
        if row.madden_id in used_m or row.gsis_id in used_p:
            continue
        used_m.add(row.madden_id)
        used_p.add(row.gsis_id)
        keep.append(row)
    out = pd.DataFrame(keep, columns=ranked.columns).drop(columns="_tier")
    return out.reset_index(drop=True)


def match_snapshot(madden: pd.DataFrame, players: pd.DataFrame, team_rosters: pd.DataFrame) -> pd.DataFrame:
    matches = resolve(candidate_pairs(madden, players, team_rosters))
    if not (matches["madden_id"].is_unique and matches["gsis_id"].is_unique):
        raise AssertionError("player match is not one-to-one")
    return matches
