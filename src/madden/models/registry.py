"""MLflow Model Registry: champion / challenger promotion with a statistical gate.

Every training run registers its selected model as a new version of ``madden-impact``.
The alias ``champion`` marks the version whose predictions the app serves. A new version
takes the alias only when it is *significantly* better at ranking players out of time
than the current champion (paired bootstrap, one-sided p < ``promotion_alpha``), or when
the champion can't be compared (none yet, or it was trained on a different feature set).
Otherwise the champion keeps serving and the new version stays registered as a challenger.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.pyfunc import PythonModel

from madden.models.stats import Comparison, paired_bootstrap

log = logging.getLogger(__name__)
ALIAS = "champion"


class ImpactPyfunc(PythonModel):
    """Registry wrapper: the joblib bundle (model + intervals + fair-value curves) as a pyfunc."""

    def load_context(self, context: Any) -> None:
        self.bundle = joblib.load(context.artifacts["bundle"])

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> Any:
        return self.bundle["model"].predict(model_input)


@dataclass(frozen=True)
class Champion:
    version: str
    run_id: str
    model_name: str
    feature_set: str


@dataclass(frozen=True)
class Decision:
    promote: bool
    reason: str
    comparison: Comparison | None


def current_champion(name: str) -> Champion | None:
    try:
        mv = MlflowClient().get_model_version_by_alias(name, ALIAS)
    except MlflowException:
        return None
    t = mv.tags
    return Champion(mv.version, mv.run_id or "", t.get("model_name", ""), t.get("feature_set", ""))


def champion_oof(champ: Champion) -> pd.DataFrame | None:
    try:
        path = mlflow.artifacts.download_artifacts(run_id=champ.run_id, artifact_path="selection/oof.parquet")
    except (MlflowException, OSError):
        return None
    return pd.read_parquet(path)


def decide(
    challenger: str, feature_set: str, oof: pd.DataFrame, labels: pd.DataFrame,
    champ: Champion | None, alpha: float,
) -> Decision:  # fmt: skip
    if champ is None:
        return Decision(True, "no champion yet", None)
    if champ.feature_set != feature_set:
        return Decision(True, "feature set changed since the champion was trained", None)
    old = champion_oof(champ)
    if old is None:
        return Decision(True, "champion has no comparable out-of-time predictions", None)
    old = old[old["model"] == champ.model_name].assign(model="__champion__")
    both = pd.concat([oof[oof["model"] == challenger], old], ignore_index=True)
    cmp = paired_bootstrap(both, labels, challenger, "__champion__")
    if cmp.p_value < alpha:
        return Decision(True, f"beats champion v{champ.version} (p={cmp.p_value})", cmp)
    return Decision(False, f"not significantly better than champion v{champ.version} (p={cmp.p_value})", cmp)


def register(name: str, bundle_path: Path, tags: dict[str, str], promote: bool) -> str:
    """Log the bundle as a pyfunc model in the active run, register it, and move the alias if promoted."""
    info = mlflow.pyfunc.log_model(
        name="impact_model", python_model=ImpactPyfunc(), artifacts={"bundle": str(bundle_path)},
        registered_model_name=name, pip_requirements=["madden"],
    )  # fmt: skip
    client = MlflowClient()
    version = str(info.registered_model_version)
    for k, v in tags.items():
        client.set_model_version_tag(name, version, k, v)
    if promote:
        client.set_registered_model_alias(name, ALIAS, version)
        log.info("registered %s v%s and promoted it to %s", name, version, ALIAS)
    else:
        client.set_model_version_tag(name, version, "role", "challenger")
        log.info("registered %s v%s as a challenger", name, version)
    return version
