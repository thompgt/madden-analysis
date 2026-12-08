import numpy as np
import pandas as pd

from madden.models.automl import AutoMLImpact, public_features, weighted_pearson


def test_public_features_drop_own_ratings_contract_and_draft() -> None:
    cols = ["mad_rating_z", "mkt_apy_cap_pct", "bio_draft_value", "bio_age", "prod_blend_z",
            "use_prior_wopr", "ctx_team_qb_rating"]  # fmt: skip
    assert public_features(cols) == ["bio_age", "prod_blend_z", "use_prior_wopr", "ctx_team_qb_rating"]


def test_weighted_pearson_ignores_zero_weight_rows() -> None:
    y = np.array([1.0, 2.0, 3.0, 10.0])
    p = np.array([1.0, 2.0, 3.0, -10.0])
    assert weighted_pearson(y, p, np.array([1, 1, 1, 0])) > 0.999


def _frame(snapshot: str, n: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"family": rng.choice(["QB", "WR"], n), "snapshot_id": snapshot,
                       "prod_blend_z": rng.normal(size=n), "use_ytd_wopr": np.nan})  # fmt: skip
    df["y"] = 0.8 * df["prod_blend_z"] + rng.normal(scale=0.4, size=n)
    return df


def test_automl_uses_newest_release_as_holdout_and_drops_empty_columns() -> None:
    train = pd.concat([_frame("m21_launch", seed=0), _frame("m23_launch", seed=1)], ignore_index=True)
    test = _frame("m24_wk13", seed=2).assign(use_ytd_wopr=0.5)  # present at test time only
    m = AutoMLImpact(["prod_blend_z", "use_ytd_wopr"], time_budget=3, learners=("lgbm", "rf"))
    m.fit(train, train["y"], pd.Series(1.0, index=train.index))
    assert m.columns == ["prod_blend_z"] and m.best_estimator in {"lgbm", "rf"}
    assert weighted_pearson(test["y"].to_numpy(), m.predict(test)) > 0.7
    est, design = m.explain_inputs(test.head(3))
    assert len(design) == 3 and est is not None
