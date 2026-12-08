import pandas as pd
import pandera.pandas as pa
import pytest

from madden.schemas import check_match_coverage


def _ratings(team_rates: dict[str, float], per_team: int = 50) -> pd.DataFrame:
    rows = []
    for team, rate in team_rates.items():
        for i in range(per_team):
            rows.append(
                {
                    "snapshot_id": "s",
                    "team_abbr": team,
                    "gsis_id": f"{team}{i}" if i < rate * per_team else None,
                }
            )
    return pd.DataFrame(rows)


def test_coverage_passes_when_every_team_matches() -> None:
    check_match_coverage(_ratings({f"T{i}": 0.98 for i in range(32)}))


def test_coverage_catches_a_whole_roster_going_unmatched() -> None:
    # regression test for the NY Giants/Jets bug: two rosters at 0% while the league average looks fine
    rates = {f"T{i}": 1.0 for i in range(30)} | {"NYG": 0.0, "NYJ": 0.0}
    with pytest.raises(pa.errors.SchemaError, match="NYG"):
        check_match_coverage(_ratings(rates), min_overall=0.9)
