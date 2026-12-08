"""Invariants on the real, locally built warehouse. Skipped when it hasn't been built (e.g. in CI)."""

import pytest

from madden import warehouse
from madden.config import SNAPSHOTS, SnapshotKind
from tests.conftest import requires_warehouse

pytestmark = [pytest.mark.integration, requires_warehouse]


def test_match_rate_and_one_to_one() -> None:
    df = warehouse.query("""
        SELECT snapshot_id, COUNT(*) n, COUNT(gsis_id) matched, COUNT(DISTINCT gsis_id) distinct_ids
        FROM marts.player_snapshot GROUP BY 1
    """)
    assert (df["matched"] / df["n"] > 0.95).all()
    assert (df["matched"] == df["distinct_ids"]).all()


@pytest.mark.parametrize(
    "snap", [s for s in SNAPSHOTS if s.kind == SnapshotKind.IN_SEASON], ids=lambda s: s.snapshot_id
)
def test_features_never_see_target_weeks(snap) -> None:  # type: ignore[no-untyped-def]
    df = warehouse.query(
        "SELECT prod_ytd_games, target_games, target_weeks FROM marts.features WHERE snapshot_id = ?",
        [snap.snapshot_id],
    )
    assert (df["prod_ytd_games"].dropna() <= snap.cutoff_week).all()
    assert (df["target_games"].dropna() <= df["target_weeks"].max()).all()


def test_launch_snapshots_have_no_same_season_production() -> None:
    df = warehouse.query("""
        SELECT COUNT(prod_ytd_z) AS ytd FROM marts.features WHERE snapshot_kind = 'launch'
    """)
    assert df["ytd"].iloc[0] == 0


def test_predictions_are_out_of_time() -> None:
    preds = warehouse.query("SELECT DISTINCT snapshot_id FROM marts.predictions")["snapshot_id"].tolist()
    assert SNAPSHOTS[0].snapshot_id not in preds  # the first snapshot is never a test fold
