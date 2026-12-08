"""Model zoo for the impact target: a ladder from trivial baselines to gradient boosting.

All estimators share one interface (``fit(X, y, w)`` / ``predict(X)``) over the
feature frame, which must include a ``family`` column. Linear models are fit
per position family because what predicts a QB's EPA and a corner's coverage
value differ; LightGBM is fit jointly with ``family`` as a categorical so small
families borrow strength from large ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from madden.features.impact import FAMILIES


class ImpactModel(Protocol):
    name: str

    def fit(self, X: pd.DataFrame, y: pd.Series, w: pd.Series) -> ImpactModel: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass
class FamilyMean:
    """Predicts the family average (0 on the z scale): the floor every model must beat."""

    name: str = "family_mean"

    def fit(self, X: pd.DataFrame, y: pd.Series, w: pd.Series) -> FamilyMean:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X))


@dataclass
class PerFamilyRidge:
    """Ridge per position family on a fixed feature list (median-imputed + missing flags)."""

    features: list[str]
    name: str = "ridge"
    alpha: float = 10.0
    models: dict[str, Pipeline] = field(default_factory=dict)

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X[self.features].astype(float)
        flags = d.isna().astype(float).add_suffix("_missing")
        return pd.concat([d, flags], axis=1)

    def fit(self, X: pd.DataFrame, y: pd.Series, w: pd.Series) -> PerFamilyRidge:
        for fam, idx in X.groupby("family").groups.items():
            pipe = make_pipeline(
                SimpleImputer(strategy="median", keep_empty_features=True),
                StandardScaler(),
                Ridge(alpha=self.alpha),
            )
            pipe.fit(self._design(X.loc[idx]), y.loc[idx], ridge__sample_weight=w.loc[idx])
            self.models[str(fam)] = pipe
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(X))
        for fam, idx in X.groupby("family").groups.items():
            if str(fam) in self.models:
                pos = X.index.get_indexer(idx)
                out[pos] = self.models[str(fam)].predict(self._design(X.loc[idx]))
        return out


@dataclass
class LightGBMImpact:
    """Gradient-boosted trees across all families, ``family`` as a categorical feature.

    Hyperparameters are deliberately conservative (shallow trees, strong row/column
    subsampling, L2) because the label is noisy: a few thousand rows whose target
    reliability is often < 0.5. Tuned once on the first rolling fold, then frozen.
    """

    features: list[str]
    name: str = "lightgbm"
    params: dict[str, object] = field(
        default_factory=lambda: {
            "objective": "regression",
            "learning_rate": 0.03,
            "n_estimators": 400,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.6,
            "reg_lambda": 5.0,
            "verbosity": -1,
            "random_state": 7,
        }
    )
    model: lgb.LGBMRegressor | None = None

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X[self.features].astype(float)
        d["family"] = pd.Categorical(X["family"], categories=list(FAMILIES))
        return d

    def fit(self, X: pd.DataFrame, y: pd.Series, w: pd.Series) -> LightGBMImpact:
        self.model = lgb.LGBMRegressor(**self.params)  # type: ignore[arg-type]
        self.model.fit(self._design(X), y, sample_weight=w, categorical_feature=["family"])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "fit first"
        return np.asarray(self.model.predict(self._design(X)))
