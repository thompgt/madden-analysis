import numpy as np
import pandas as pd

from madden.features.build import _composites, _draft_value
from madden.features.impact import eb_shrink


def _weekly(
    seed: int = 0, players: int = 200, weeks: int = 16, tau: float = 0.1, sigma: float = 1.0
) -> pd.DataFrame:
    """Simulate per-opportunity outcomes: player true rate ~ N(0.05, tau), outcome noise sigma per play."""
    rng = np.random.default_rng(seed)
    rows = []
    theta = rng.normal(0.05, tau, players)
    for i in range(players):
        for w in range(weeks):
            n = int(rng.integers(5, 40))
            rows.append((f"p{i}", w + 1, "QB", rng.normal(theta[i], sigma, n).sum(), float(n)))
    return pd.DataFrame(rows, columns=["gsis_id", "week", "family", "num", "den"])


def test_eb_recovers_stabilization_point() -> None:
    out = eb_shrink(_weekly(tau=0.1, sigma=1.0))
    k = out["k"].iloc[0]
    assert 70 < k < 140  # true k = sigma^2 / tau^2 = 100


def test_shrinkage_pulls_toward_mean_and_grows_with_sample() -> None:
    out = eb_shrink(_weekly())
    mu = out["mu"].iloc[0]
    assert ((out["shrunk"] - mu).abs() <= (out["rate"] - mu).abs() + 1e-12).all()
    assert out.sort_values("den")["reliability"].is_monotonic_increasing


def test_shrunk_rates_beat_raw_rates_at_recovering_truth() -> None:
    rng_truth = np.random.default_rng(0).normal(0.05, 0.1, 200)  # same draw as _weekly(seed=0)
    out = eb_shrink(_weekly(seed=0)).set_index("gsis_id").loc[[f"p{i}" for i in range(200)]]
    raw_err = np.mean((out["rate"].to_numpy() - rng_truth) ** 2)
    eb_err = np.mean((out["shrunk"].to_numpy() - rng_truth) ** 2)
    assert eb_err < raw_err


def test_draft_value_is_monotone_and_zero_for_undrafted() -> None:
    v = _draft_value(pd.Series([1, 32, 100, 250, np.nan]))
    assert v.iloc[0] == 1.0 and v.iloc[-1] == 0.0
    assert v.iloc[:4].is_monotonic_decreasing


def test_pass_rush_composite_takes_best_move() -> None:
    df = pd.DataFrame(
        {
            c: [50.0]
            for c in [
                "speed",
                "acceleration",
                "agility",
                "change_of_direction",
                "jumping",
                "awareness",
                "play_recognition",
                "throw_accuracy_short",
                "throw_accuracy_mid",
                "throw_accuracy_deep",
                "throw_power",
                "throw_under_pressure",
                "break_sack",
                "throw_on_the_run",
                "short_route_running",
                "medium_route_running",
                "deep_route_running",
                "release",
                "catching",
                "catch_in_traffic",
                "spectacular_catch",
                "juke_move",
                "spin_move",
                "trucking",
                "stiff_arm",
                "break_tackle",
                "strength",
                "ball_carrier_vision",
                "block_shedding",
                "tackle",
                "pursuit",
                "man_coverage",
                "zone_coverage",
                "press",
                "hit_power",
                "injury",
                "toughness",
                "pass_block",
                "pass_block_power",
                "pass_block_finesse",
                "run_block",
                "run_block_power",
                "run_block_finesse",
                "impact_blocking",
                "lead_block",
                "stamina",
            ]
        }
    )
    df["power_moves"], df["finesse_moves"] = 95.0, 40.0
    assert _composites(df)["pass_rush"].iloc[0] == 95.0
