"""Pandera contracts at each pipeline boundary.

These run on every build. A failure stops the pipeline instead of letting a
silent data problem (like the NY Giants/Jets team-name bug, which zeroed two
rosters' matches) flow into notebooks and models.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

from madden.ingest.madden import POSITION_GROUPS
from madden.matching import MatchTier

RATING = Column("Float64", Check.in_range(0, 99), nullable=True)

madden_ratings = DataFrameSchema(
    {
        "snapshot_id": Column(str),
        "season": Column(int, Check.in_range(2015, 2035)),
        "madden_id": Column(str, unique=True),
        "name": Column(str, Check.str_length(min_value=3)),
        "birthday": Column(object, nullable=False),
        "team_abbr": Column(str, Check.str_length(2, 3)),
        "position_group": Column(str, Check.isin(POSITION_GROUPS)),
        "rating": Column("Float64", Check.in_range(12, 99), nullable=False),
        "speed": RATING,
        "awareness": RATING,
    },
    checks=[
        # every NFL team must be present in every snapshot
        Check(
            lambda df: df.groupby("snapshot_id")["team_abbr"].nunique().eq(32).all(),
            error="a snapshot is missing teams",
        ),
        Check(
            lambda df: df.groupby("snapshot_id").size().between(1500, 3000).all(),
            error="snapshot row count outside 1500-3000",
        ),
    ],
    strict=False,
    coerce=False,
)

player_match = DataFrameSchema(
    {
        "madden_id": Column(str, unique=True),
        "gsis_id": Column(str),
        "match_tier": Column(str, Check.isin([t.value for t in MatchTier])),
        "match_score": Column(float, Check.in_range(0, 100)),
        "snapshot_id": Column(str),
    },
    checks=[
        Check(
            lambda df: ~df.duplicated(["snapshot_id", "gsis_id"]).any(),
            error="a gsis_id is matched twice within one snapshot",
        ),
    ],
)


def check_match_coverage(
    ratings_with_match: pd.DataFrame, min_overall: float = 0.95, min_team: float = 0.85
) -> None:
    """Fail the build if match coverage drops: overall or for any single team in any snapshot.

    The per-team floor is the check that would have caught the Giants/Jets bug.
    """
    matched = ratings_with_match["gsis_id"].notna()
    overall = matched.groupby(ratings_with_match["snapshot_id"]).mean()
    by_team = matched.groupby([ratings_with_match["snapshot_id"], ratings_with_match["team_abbr"]]).mean()
    problems = [
        f"{s}: overall match {r:.1%} < {min_overall:.0%}" for s, r in overall.items() if r < min_overall
    ]
    problems += [
        f"{key[0]}/{key[1]}: team match {r:.1%} < {min_team:.0%}"  # type: ignore[index]
        for key, r in by_team.items()
        if r < min_team
    ]
    if problems:
        raise pa.errors.SchemaError(None, None, "match coverage check failed:\n  " + "\n  ".join(problems))
