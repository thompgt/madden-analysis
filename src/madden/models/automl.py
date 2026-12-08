"""AutoML for the serving model: FLAML picks the learner and its hyperparameters.

Two business rules shape the search:

* **Public data only.** The serving forecast must not see the player's own Madden ratings,
  contract, or draft slot, so the Madden gap compares the rating with what public
  data alone expects. Team context stays in, including teammates' Madden ratings
  (they describe the situation, not the player). Age and body measurements stay in.
* **Ranking is the objective.** The boards sort players, so the search maximises the
  reliability-weighted Pearson correlation, not RMSE.

Time is respected inside the search too: when the training window spans several Madden
releases, the newest one is the validation set (never a random split). With one release
there is no "later" data, so a seeded 20% holdout of players is used instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from flaml import AutoML

from madden.config import SNAPSHOTS
from madden.features.impact import FAMILIES

DRAFT_FEATURES = frozenset({"bio_drafted", "bio_draft_round", "bio_draft_value", "bio_draft_value_decayed"})
EXCLUDED_PREFIXES = ("mad_", "mkt_")  # the player's own Madden ratings; contract / market
LEARNERS = ("lgbm", "xgboost", "xgb_limitdepth", "rf", "extra_tree")


def public_features(features: list[str]) -> list[str]:
    """The serving feature policy: production, usage, team context, age and size."""
    return [f for f in features if not f.startswith(EXCLUDED_PREFIXES) and f not in DRAFT_FEATURES]


def weighted_pearson(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    dy, dp = y - np.sum(w * y), p - np.sum(w * p)
    return float(np.sum(w * dp * dy) / np.sqrt(np.sum(w * dp**2) * np.sum(w * dy**2) + 1e-12))


def _flaml_metric(
    X_val: Any, y_val: Any, estimator: Any, labels: Any, X_train: Any, y_train: Any,
    weight_val: Any = None, weight_train: Any = None, *args: Any, **kwargs: Any,
) -> tuple[float, dict[str, float]]:  # fmt: skip
    """FLAML minimises, so return the negative weighted Pearson."""
    r = weighted_pearson(y_val, estimator.predict(X_val), weight_val)
    return -r, {"pearson": r}


@dataclass
class AutoMLImpact:
    """FLAML search over tree learners on the public feature set; same interface as the zoo."""

    features: list[str]
    name: str = "automl_public"
    time_budget: float = 60.0
    learners: tuple[str, ...] = LEARNERS
    seed: int = 7
    columns: list[str] = field(default_factory=list)
    automl: AutoML | None = None
    best_estimator: str = ""
    best_config: dict[str, Any] = field(default_factory=dict)
    learner_scores: dict[str, float] = field(default_factory=dict)

    def _design(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X[self.columns].astype(float)
        d["family_code"] = pd.Categorical(X["family"], categories=list(FAMILIES)).codes.astype(float)
        return d

    def fit(self, X: pd.DataFrame, y: pd.Series, w: pd.Series) -> AutoMLImpact:
        # columns with no information in training (e.g. in-season stats when only launch releases
        # are available) are dropped up front, so predict sees exactly the training columns
        self.columns = [f for f in self.features if X[f].dropna().nunique() > 1]  # noqa: PD101
        order = [s.snapshot_id for s in SNAPSHOTS]
        snaps = sorted(X["snapshot_id"].unique(), key=order.index)
        if len(snaps) > 1:
            val_mask = (X["snapshot_id"] == snaps[-1]).to_numpy()
        else:
            val_mask = np.random.default_rng(self.seed).random(len(X)) < 0.2
        fit_x, val_x = X[~val_mask], X[val_mask]
        self.automl = AutoML()
        self.automl.fit(
            self._design(fit_x), y[~val_mask], X_val=self._design(val_x), y_val=y[val_mask],
            sample_weight=w[~val_mask].to_numpy(), sample_weight_val=w[val_mask].to_numpy(),
            task="regression", metric=_flaml_metric, estimator_list=list(self.learners),
            eval_method="holdout", time_budget=self.time_budget, seed=self.seed, verbose=0,
            mlflow_logging=False,  # the training run logs the outcome itself, once per window
        )  # fmt: skip
        self.best_estimator = str(self.automl.best_estimator)
        self.best_config = {k: _plain(v) for k, v in (self.automl.best_config or {}).items()}
        self.learner_scores = {
            k: round(-float(v), 4) for k, v in self.automl.best_loss_per_estimator.items() if v is not None
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.automl is not None, "fit first"
        return np.asarray(self.automl.predict(self._design(X)), dtype=float)

    def explain_inputs(self, X: pd.DataFrame) -> tuple[Any, pd.DataFrame]:
        """(fitted tree model, design matrix it sees): what SHAP's TreeExplainer needs."""
        assert self.automl is not None, "fit first"
        design = self._design(X)
        return self.automl.model.estimator, self.automl.model._preprocess(design)

    def spec(self) -> dict[str, Any]:
        return {"kind": "automl", "learner": self.best_estimator, "config": self.best_config,
                "learner_scores": self.learner_scores, "n_features": len(self.columns)}  # fmt: skip


def _plain(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v
