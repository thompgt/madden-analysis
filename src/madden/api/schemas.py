"""Response models for the public API (also the OpenAPI contract at /docs)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: str
    warehouse: bool
    model_run_id: str | None
    snapshots_scored: list[str]


class Snapshot(BaseModel):
    snapshot_id: str
    madden_version: int
    season: int
    kind: str
    cutoff_week: int = Field(description="Last regular-season week the ratings could have seen")
    players: int
    scored_players: int


class Family(BaseModel):
    family: str
    position_groups: list[str]
    unit: str


class Factor(BaseModel):
    feature: str
    value: float | str | None
    shap: float = Field(description="Contribution to the prediction, in impact z units")


class Prediction(BaseModel):
    impact_z: float = Field(description="Forecast impact over the target window, in true-talent SDs")
    interval_80: tuple[float, float] = Field(
        description="80% split-conformal range for the noise-filtered (shrunk) impact z"
    )
    rating_implied_z: float = Field(description="What the Madden rating alone implies")
    madden_gap: float = Field(description="rating_implied_z - impact_z; positive means Madden overrates")
    top_factors: list[Factor]


class Outcome(BaseModel):
    impact_z: float | None = Field(description="Observed impact over the target window (raw, unshrunk)")
    impact_z_shrunk: float | None
    reliability: float | None = Field(description="n / (n + k): share of the observed rate that is signal")
    rate: float | None
    opportunities: float | None
    games: int | None


class Contract(BaseModel):
    apy_cap_pct: float | None
    fair_cap_pct: float | None = Field(description="Market price of the forecast impact (veteran deals)")
    surplus_cap_pct: float | None


class PlayerSummary(BaseModel):
    madden_id: str
    snapshot_id: str
    name: str
    team: str
    position: str
    position_group: str
    family: str | None
    madden_rating: float
    impact_z: float | None
    madden_gap: float | None


class PlayerDetail(PlayerSummary):
    gsis_id: str | None
    age: float | None
    unit: str | None
    attributes: dict[str, float | None]
    prediction: Prediction | None
    outcome: Outcome | None
    contract: Contract | None


class SimilarPlayer(BaseModel):
    madden_id: str
    name: str
    team: str
    position: str
    madden_rating: float
    distance: float


class ModelSummary(BaseModel):
    model: str
    folds: dict[str, float] = Field(description="Out-of-time weighted Pearson r per test snapshot")
    mean_pearson: float
    mean_rmse: float


class AutoMLChoice(BaseModel):
    fold: str
    learner: str
    validation_pearson: dict[str, float] = Field(description="Best validation Pearson r per learner tried")


class Coverage(BaseModel):
    fold: str
    family: str
    n: int
    coverage: float = Field(description="Share of outcomes inside the 80% interval, out of time")


class DriftSummary(BaseModel):
    snapshot_id: str
    checked: int
    major: int
    share: float = Field(description="Share of features with a major shift (PSI > 0.25 or missingness jump)")


class PipelineStatus(BaseModel):
    selected: str = Field(description="Model chosen by out-of-time selection this run")
    served: str = Field(description="Model whose predictions the app serves (the registry champion's spec)")
    registry_version: str
    promoted: bool
    reason: str
    comparisons: list[dict[str, float | str | int]]
    automl: list[AutoMLChoice]
    coverage: list[Coverage]
    drift: list[DriftSummary]
