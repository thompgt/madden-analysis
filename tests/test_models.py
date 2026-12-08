import numpy as np
import pandas as pd
import pytest

from madden.config import SNAPSHOTS
from madden.models.estimators import FamilyMean, LightGBMImpact, PerFamilyRidge
from madden.models.train import rolling_folds, weighted_metrics


def test_rolling_folds_never_train_on_the_future() -> None:
    order = [s.snapshot_id for s in SNAPSHOTS]
    folds = rolling_folds()
    assert len(folds) == len(order) - 1
    for f in folds:
        assert f.test not in f.train
        assert all(order.index(t) < order.index(f.test) for t in f.train)


def test_weighted_metrics_perfect_and_null() -> None:
    y = np.array([1.0, 2.0, 3.0, 4.0])
    w = np.ones(4)
    assert weighted_metrics(y, y, w)["r2"] == pytest.approx(1.0)
    assert weighted_metrics(y, np.full(4, y.mean()), w)["r2"] == pytest.approx(0.0)


def _frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "family": rng.choice(["QB", "WR"], n),
            "mad_rating_z": rng.normal(size=n),
            "prod_blend_z": rng.normal(size=n),
        }
    )
    df["y"] = 0.6 * df["mad_rating_z"] + 0.3 * df["prod_blend_z"] + rng.normal(scale=0.5, size=n)
    df.loc[df.sample(frac=0.1, random_state=1).index, "prod_blend_z"] = np.nan  # missing production
    return df


@pytest.mark.parametrize(
    "model",
    [
        PerFamilyRidge(["mad_rating_z", "prod_blend_z"]),
        LightGBMImpact(["mad_rating_z", "prod_blend_z"]),
    ],
)
def test_models_learn_signal_and_handle_missing(model: PerFamilyRidge | LightGBMImpact) -> None:
    train, test = _frame(seed=0), _frame(seed=1)
    model.fit(train, train["y"], pd.Series(1.0, index=train.index))
    p = model.predict(test)
    assert np.isfinite(p).all()
    assert weighted_metrics(test["y"].to_numpy(), p, np.ones(len(test)))["pearson"] > 0.7


def test_family_mean_predicts_zero() -> None:
    assert (FamilyMean().predict(_frame()) == 0).all()


def test_zoo_serving_candidates_never_see_own_ratings_contract_or_draft() -> None:
    from madden.models.train import SERVING_CANDIDATES, model_zoo

    feats = ["mad_rating_z", "mkt_apy_cap_pct", "bio_draft_value"]
    feats += ["bio_age", "prod_blend_z", "ctx_team_qb_rating"]
    zoo = {m.name: m for m in model_zoo(feats, time_budget=1)}
    for name in SERVING_CANDIDATES:
        used = set(zoo[name].features)  # type: ignore[attr-defined]
        assert used == {"bio_age", "prod_blend_z", "ctx_team_qb_rating"}, name
