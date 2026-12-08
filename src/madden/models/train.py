"""Rolling-origin evaluation, MLflow tracking, and out-of-time predictions.

Evaluation never mixes time: each fold trains only on snapshots published before
the test snapshot (2020 -> 2022 -> 2023 -> 2025). Random K-fold would let a
player's 2023 row inform his 2022 prediction, which is exactly the leakage this
project exists to remove.

The headline question is answered by an ablation: does a model that knows the
Madden ratings beat the same model without them, out of time?
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.isotonic import IsotonicRegression

from madden import warehouse
from madden.config import SNAPSHOTS, get_settings
from madden.features.build import feature_columns
from madden.models.estimators import FamilyMean, ImpactModel, LightGBMImpact, PerFamilyRidge

log = logging.getLogger(__name__)

TARGET, WEIGHT = "target_z", "target_weight"
MIN_TARGET_WEIGHT = 0.05  # below this the label is >95% noise
ORDER = [s.snapshot_id for s in SNAPSHOTS]
MADDEN_PREFIX = "mad_"


@dataclass(frozen=True)
class Fold:
    train: tuple[str, ...]
    test: str


def rolling_folds() -> list[Fold]:
    return [Fold(tuple(ORDER[:i]), ORDER[i]) for i in range(1, len(ORDER))]


def model_zoo(features: list[str]) -> list[ImpactModel]:
    no_madden = [f for f in features if not f.startswith(MADDEN_PREFIX)]
    return [
        FamilyMean(),
        PerFamilyRidge(["prod_blend_z", "prod_blend_rel"], name="production_only"),
        PerFamilyRidge(["mad_rating_z"], name="madden_rating_only"),
        PerFamilyRidge(["mad_rating_z", "prod_blend_z", "prod_blend_rel"], name="rating_plus_production"),
        PerFamilyRidge(features, name="ridge_all", alpha=50.0),
        LightGBMImpact(no_madden, name="lightgbm_no_madden"),
        LightGBMImpact(features, name="lightgbm_all"),
    ]


def weighted_metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Weighted RMSE / R² / Pearson, plus unweighted Spearman (rank agreement)."""
    w = w / w.sum()
    resid = y - p
    ybar = np.sum(w * y)
    r2 = 1 - np.sum(w * resid**2) / np.sum(w * (y - ybar) ** 2)
    pc = np.sum(w * (p - np.sum(w * p)) * (y - ybar)) / np.sqrt(
        np.sum(w * (p - np.sum(w * p)) ** 2) * np.sum(w * (y - ybar) ** 2) + 1e-12
    )
    return {
        "rmse": float(np.sqrt(np.sum(w * resid**2))),
        "r2": float(r2),
        "pearson": float(pc),
        "spearman": float(stats.spearmanr(p, y).statistic) if len(y) > 2 else np.nan,
    }


def bootstrap_ci(
    y: np.ndarray, p: np.ndarray, w: np.ndarray, metric: str = "pearson", n_boot: int = 500, seed: int = 0
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        vals.append(weighted_metrics(y[i], p[i], w[i])[metric])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def load_training_frame() -> pd.DataFrame:
    df = warehouse.query("SELECT * FROM marts.features")
    df = df[df[TARGET].notna() & (df[WEIGHT] >= MIN_TARGET_WEIGHT)].copy()
    return df.reset_index(drop=True)


def evaluate(df: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model through every rolling fold. Returns (metrics, out-of-time predictions)."""
    rows, preds = [], []
    for fold in rolling_folds():
        tr = df[df["snapshot_id"].isin(fold.train)]
        te = df[df["snapshot_id"] == fold.test]
        for model in model_zoo(features):
            model.fit(tr, tr[TARGET], tr[WEIGHT])
            p = model.predict(te)
            y, w = te[TARGET].to_numpy(), te[WEIGHT].to_numpy()
            m = weighted_metrics(y, p, w)
            lo, hi = bootstrap_ci(y, p, w)
            rows.append(
                {
                    "fold": fold.test,
                    "model": model.name,
                    "family": "ALL",
                    "n": len(te),
                    **m,
                    "pearson_lo": lo,
                    "pearson_hi": hi,
                }
            )
            for fam, g in te.assign(_p=p).groupby("family"):
                fm = weighted_metrics(g[TARGET].to_numpy(), g["_p"].to_numpy(), g[WEIGHT].to_numpy())
                rows.append({"fold": fold.test, "model": model.name, "family": fam, "n": len(g), **fm})
            preds.append(te[["madden_id", "snapshot_id", "family"]].assign(model=model.name, pred=p))
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


def conformal_halfwidth(
    oof: pd.DataFrame, df: pd.DataFrame, model: str, alpha: float = 0.2
) -> dict[str, float]:
    """Split-conformal 80% interval half-width per family, from out-of-time residuals.

    Residuals are against the *observed* (noisy) target, so intervals describe where the
    player's next-period production will land, not his latent talent.
    """
    m = oof[oof["model"] == model].merge(df[["madden_id", TARGET]], on="madden_id")
    m["abs_resid"] = (m[TARGET] - m["pred"]).abs()
    return {str(f): float(np.quantile(g["abs_resid"], 1 - alpha)) for f, g in m.groupby("family")}


def fair_value_curves(df: pd.DataFrame) -> dict[str, IsotonicRegression]:
    """Market price of impact: isotonic cap% ~ shrunk impact, per family, veteran contracts only.

    Rookie-scale deals are set by draft slot, not by performance, so they'd distort the curve.
    """
    curves = {}
    vets = df[(df["mkt_rookie_deal"] == 0) & df["mkt_apy_cap_pct"].notna() & df["target_z_shrunk"].notna()]
    for fam, g in vets.groupby("family"):
        iso = IsotonicRegression(out_of_bounds="clip", increasing=True)
        iso.fit(g["target_z_shrunk"], g["mkt_apy_cap_pct"])
        curves[str(fam)] = iso
    return curves


def _top_contributions(model: LightGBMImpact, X: pd.DataFrame, k: int = 4) -> list[str]:
    assert model.model is not None
    design = model._design(X)
    sv = shap.TreeExplainer(model.model).shap_values(design)
    cols = np.array(design.columns)
    out = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(sv[i]))[:k]
        out.append(
            json.dumps(
                [
                    {
                        "feature": str(cols[j]),
                        "value": None
                        if pd.isna(design.iloc[i, j])
                        else float(design.iloc[i, j])
                        if cols[j] != "family"
                        else str(design.iloc[i, j]),
                        "shap": round(float(sv[i, j]), 4),
                    }
                    for j in order
                ]
            )
        )
    return out


def train_and_register() -> dict[str, Any]:
    """Evaluate, log to MLflow, write out-of-time predictions to the warehouse, save the final model."""
    settings = get_settings()
    df = load_training_frame()
    features = feature_columns(df)
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if mlflow.get_experiment_by_name(settings.mlflow_experiment) is None:
        mlflow.create_experiment(settings.mlflow_experiment, artifact_location=settings.mlflow_artifact_uri)
    mlflow.set_experiment(settings.mlflow_experiment)

    with mlflow.start_run(run_name="rolling-origin-eval") as run:
        mlflow.log_params(
            {
                "n_rows": len(df),
                "n_features": len(features),
                "folds": len(rolling_folds()),
                "min_target_weight": MIN_TARGET_WEIGHT,
                "snapshots": ",".join(ORDER),
            }
        )
        metrics, oof = evaluate(df, features)
        overall = metrics[metrics["family"] == "ALL"]
        for r in overall.itertuples():
            for m in ("rmse", "r2", "pearson", "spearman"):
                mlflow.log_metric(f"{r.model}.{r.fold}.{m}", float(getattr(r, m)))
        summary = (
            overall.groupby("model")[["rmse", "r2", "pearson", "spearman"]].mean().sort_values("pearson")
        )
        for model_name, means in summary.iterrows():
            for metric_name, v in means.items():
                mlflow.log_metric(f"{model_name}.mean.{metric_name}", float(v))

        out_dir = settings.models_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(out_dir / "metrics.csv", index=False)
        mlflow.log_artifact(str(out_dir / "metrics.csv"))

        best = "lightgbm_all"
        halfwidth = conformal_halfwidth(oof, df, best)
        curves = fair_value_curves(df)

        # Final model on every labelled snapshot: what would score the next Madden release.
        final = LightGBMImpact(features).fit(df, df[TARGET], df[WEIGHT])
        rating_only = PerFamilyRidge(["mad_rating_z"], name="madden_rating_only").fit(
            df, df[TARGET], df[WEIGHT]
        )
        bundle = {
            "model": final,
            "rating_only": rating_only,
            "features": features,
            "halfwidth": halfwidth,
            "fair_value": curves,
            "mlflow_run_id": run.info.run_id,
        }
        joblib.dump(bundle, out_dir / "impact_model.joblib")
        mlflow.log_artifact(str(out_dir / "impact_model.joblib"))
        mlflow.lightgbm.log_model(final.model, name="lightgbm_all")

        write_predictions(oof, halfwidth, curves, features, run.info.run_id)
        mlflow.set_tag("best_model", best)
    log.info("\n%s", summary.round(3).to_string())
    return {"run_id": run.info.run_id, "summary": summary.round(4).to_dict(orient="index")}


def write_predictions(
    oof: pd.DataFrame,
    halfwidth: dict[str, float],
    curves: dict[str, IsotonicRegression],
    features: list[str],
    run_id: str,
) -> None:
    """marts.predictions: out-of-time predictions for every Madden player in each tested snapshot.

    Each snapshot is scored by the fold model that never saw it, so every number in the
    app is an honest forecast that could have been made at the snapshot's publication time.
    """
    allf = warehouse.query("SELECT * FROM marts.features")
    labelled = load_training_frame()
    out = []
    for fold in rolling_folds():
        tr = labelled[labelled["snapshot_id"].isin(fold.train)]
        te = allf[allf["snapshot_id"] == fold.test].reset_index(drop=True)
        model = LightGBMImpact(features).fit(tr, tr[TARGET], tr[WEIGHT])
        rating_only = PerFamilyRidge(["mad_rating_z"]).fit(tr, tr[TARGET], tr[WEIGHT])
        te["pred_z"] = model.predict(te)
        te["rating_implied_z"] = rating_only.predict(te)
        hw = te["family"].map(halfwidth)
        te["pred_lo"], te["pred_hi"] = te["pred_z"] - hw, te["pred_z"] + hw
        # positive gap: Madden's rating implies more impact than the full model expects (overrated)
        te["madden_gap"] = te["rating_implied_z"] - te["pred_z"]
        te["fair_cap_pct"] = [
            float(curves[f].predict([z])[0]) if f in curves else np.nan
            for f, z in zip(te["family"], te["pred_z"], strict=True)
        ]
        te["cap_surplus_pct"] = te["fair_cap_pct"] - te["mkt_apy_cap_pct"]
        te["top_factors"] = _top_contributions(model, te)
        te["model_run_id"] = run_id
        out.append(
            te[
                [
                    "snapshot_id",
                    "season",
                    "madden_id",
                    "gsis_id",
                    "name",
                    "team_abbr",
                    "position",
                    "position_group",
                    "family",
                    "mad_rating_raw",
                    "pred_z",
                    "pred_lo",
                    "pred_hi",
                    "rating_implied_z",
                    "madden_gap",
                    "target_z",
                    "target_z_shrunk",
                    "target_weight",
                    "target_rate",
                    "target_n",
                    "target_games",
                    "mkt_apy_cap_pct",
                    "fair_cap_pct",
                    "cap_surplus_pct",
                    "prod_blend_z",
                    "bio_age",
                    "top_factors",
                    "model_run_id",
                ]
            ]
        )
    preds = pd.concat(out, ignore_index=True)
    with warehouse.connect() as con:
        warehouse.write_table(con, "marts", "predictions", preds)
