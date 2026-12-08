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
from mlflow.data.pandas_dataset import from_pandas
from scipy import stats
from sklearn.isotonic import IsotonicRegression

from madden import warehouse
from madden.config import SNAPSHOTS, get_settings
from madden.features.build import feature_columns
from madden.models import drift, registry
from madden.models.automl import AutoMLImpact, public_features
from madden.models.estimators import FamilyMean, ImpactModel, LightGBMImpact, PerFamilyRidge
from madden.models.stats import Comparison, conformal_halfwidths, interval_coverage, paired_bootstrap
from madden.models.versioning import fingerprint

log = logging.getLogger(__name__)

TARGET, WEIGHT = "target_z", "target_weight"
INTERVAL_TARGET = "target_z_shrunk"  # what the forecast interval is calibrated to cover
MIN_TARGET_WEIGHT = 0.05  # below this the label is >95% noise
ORDER = [s.snapshot_id for s in SNAPSHOTS]
MADDEN_PREFIX = "mad_"


@dataclass(frozen=True)
class Fold:
    train: tuple[str, ...]
    test: str


def rolling_folds() -> list[Fold]:
    return [Fold(tuple(ORDER[:i]), ORDER[i]) for i in range(1, len(ORDER))]


SERVING_CANDIDATES = ("ridge_public", "lightgbm_public", "automl_public")  # simplest first


def model_zoo(features: list[str], time_budget: float | None = None) -> list[ImpactModel]:
    """Ablation ladder (Track record page) plus the public-data serving candidates."""
    no_madden = [f for f in features if not f.startswith(MADDEN_PREFIX)]
    public = public_features(features)
    budget = get_settings().automl_time_budget if time_budget is None else time_budget
    return [
        FamilyMean(),
        PerFamilyRidge(["prod_blend_z", "prod_blend_rel"], name="production_only"),
        PerFamilyRidge(["mad_rating_z"], name="madden_rating_only"),
        PerFamilyRidge(["mad_rating_z", "prod_blend_z", "prod_blend_rel"], name="rating_plus_production"),
        PerFamilyRidge(features, name="ridge_all", alpha=50.0),
        LightGBMImpact(no_madden, name="lightgbm_no_madden"),
        LightGBMImpact(features, name="lightgbm_all"),
        PerFamilyRidge(public, name="ridge_public", alpha=50.0),
        LightGBMImpact(public, name="lightgbm_public"),
        AutoMLImpact(public, time_budget=budget),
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


Fitted = dict[tuple[str, str], ImpactModel]  # (test snapshot, model name) -> model fit on its window


def evaluate(
    df: pd.DataFrame, features: list[str], time_budget: float | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, Fitted]:
    """Run every model through every rolling fold.

    Returns (metrics, out-of-time predictions, fitted fold models). The fold models are kept so
    the serving predictions reuse them instead of refitting (AutoML searches are not free).
    """
    rows, preds = [], []
    fitted: Fitted = {}
    for fold in rolling_folds():
        tr = df[df["snapshot_id"].isin(fold.train)]
        te = df[df["snapshot_id"] == fold.test]
        for model in model_zoo(features, time_budget):
            model.fit(tr, tr[TARGET], tr[WEIGHT])
            fitted[(fold.test, model.name)] = model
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
            preds.append(
                te[["madden_id", "snapshot_id", "family"]].assign(fold=fold.test, model=model.name, pred=p)
            )
    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True), fitted


def conformal_halfwidth(
    oof: pd.DataFrame, df: pd.DataFrame, model: str, alpha: float = 0.2
) -> dict[str, float]:
    """Split-conformal 80% interval half-width per family, from out-of-time residuals.

    Residuals are against the *shrunk* outcome (empirical-Bayes, noise filtered), the number the
    app shows as "actually delivered". The raw rate's error is dominated by how many snaps a
    player happens to get, which can't be known at forecast time; intervals built on it covered
    only ~71% out of time.
    """
    m = oof[oof["model"] == model].merge(df[["madden_id", INTERVAL_TARGET]], on="madden_id")
    resid = (m[INTERVAL_TARGET] - m["pred"]).abs()
    return conformal_halfwidths(resid, m["family"], alpha)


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


def _contributions(model: ImpactModel, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """(per-row contributions, column names, design values) for the model's explanation.

    Tree models: SHAP TreeExplainer. Per-family ridge: standardised value x coefficient,
    which is the exact additive contribution for a linear model.
    """
    if isinstance(model, AutoMLImpact):
        est, design = model.explain_inputs(X)
        return np.asarray(shap.TreeExplainer(est).shap_values(design)), np.array(design.columns), design
    if isinstance(model, LightGBMImpact):
        assert model.model is not None
        design = model._design(X)
        return (
            np.asarray(shap.TreeExplainer(model.model).shap_values(design)),
            np.array(design.columns),
            design,
        )
    if isinstance(model, PerFamilyRidge):
        design = model._design(X)
        sv = np.zeros(design.shape)
        for fam, idx in X.groupby("family").groups.items():
            pipe = model.models.get(str(fam))
            if pipe is None:
                continue
            pos = X.index.get_indexer(idx)
            z = pipe[:-1].transform(design.iloc[pos])
            sv[pos] = np.asarray(z) * pipe[-1].coef_
        return sv, np.array(design.columns), design
    raise TypeError(f"no explanation for {type(model).__name__}")


def _top_contributions(model: ImpactModel, X: pd.DataFrame, k: int = 4) -> list[str]:
    sv, cols, design = _contributions(model, X)
    out = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(sv[i]))[:k]
        items = []
        for j in order:
            v = design.iloc[i, j]
            value = None if pd.isna(v) else (str(v) if cols[j] == "family" else float(v))
            items.append({"feature": str(cols[j]), "value": value, "shap": round(float(sv[i, j]), 4)})
        out.append(json.dumps(items))
    return out


def select_serving(
    oof: pd.DataFrame, labels: pd.DataFrame, metrics: pd.DataFrame
) -> tuple[str, list[Comparison]]:
    """Pick the serving model: best mean out-of-time Pearson among the public-data candidates,
    unless a simpler candidate is statistically indistinguishable from it (then the simpler one)."""
    overall = metrics[(metrics["family"] == "ALL") & metrics["model"].isin(SERVING_CANDIDATES)]
    means = overall.groupby("model")["pearson"].mean()
    best = str(means.idxmax())
    comparisons = []
    for simpler in SERVING_CANDIDATES[: SERVING_CANDIDATES.index(best)]:
        cmp = paired_bootstrap(oof, labels, best, simpler)
        comparisons.append(cmp)
        if not cmp.a_better:
            log.info(
                "serving %s: ties with %s (diff %.3f, CI %.3f..%.3f)", simpler, best, cmp.diff, cmp.lo, cmp.hi
            )
            return simpler, comparisons
    return best, comparisons


def _labels(df: pd.DataFrame) -> pd.DataFrame:
    return df[["madden_id", TARGET, WEIGHT]].rename(columns={TARGET: "y", WEIGHT: "w"})


def _start_experiment() -> None:
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    if mlflow.get_experiment_by_name(settings.mlflow_experiment) is None:
        # a tracking server decides where artifacts go; only a local store needs a location
        remote = settings.mlflow_tracking_uri.startswith("http")
        mlflow.create_experiment(
            settings.mlflow_experiment, artifact_location=None if remote else settings.mlflow_artifact_uri
        )
    mlflow.set_experiment(settings.mlflow_experiment)


def check_drift(features: list[str], max_share: float) -> tuple[pd.DataFrame, list[drift.DriftVerdict]]:
    allf = warehouse.query("SELECT * FROM marts.features")
    reports = [drift.feature_drift(allf, features, list(f.train), f.test) for f in rolling_folds()]
    return pd.concat(reports, ignore_index=True), [drift.verdict(r, max_share) for r in reports]


def train_and_register(allow_drift: bool = False, time_budget: float | None = None) -> dict[str, Any]:
    """Evaluate, select, gate on drift, register in MLflow, and write the served predictions.

    MLflow layout: one parent run per training, with nested runs
    ``data`` (fingerprints, drift), ``evaluate`` (every model x fold), ``automl`` (learner
    chosen per window), ``selection`` (tests, calibration, out-of-time predictions) and the
    registered model version.
    """
    settings = get_settings()
    df = load_training_frame()
    features = feature_columns(df)
    public = public_features(features)
    out_dir = settings.models_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _start_experiment()

    with mlflow.start_run(run_name="train") as run:
        fp = fingerprint(df, public, [TARGET, WEIGHT])
        mlflow.set_tags({f"data.{k}": str(v) for k, v in fp.items()})

        with mlflow.start_run(run_name="data", nested=True):
            mlflow.log_input(from_pandas(df[[*public, TARGET, WEIGHT]], name="marts.features"))
            mlflow.log_params({f"fp_{k}": v for k, v in fp.items()})
            drift_report, verdicts = check_drift(public, settings.drift_max_share)
            drift_report.to_csv(out_dir / "drift.csv", index=False)
            mlflow.log_artifact(str(out_dir / "drift.csv"))
            for v in verdicts:
                mlflow.log_metrics({f"drift.{v.snapshot_id}.major_share": v.share})
            latest = verdicts[-1]
            if not latest.passed and not allow_drift:
                mlflow.set_tag("status", "blocked_by_drift")
                raise drift.DriftError(
                    f"{latest.snapshot_id}: {latest.major}/{latest.checked} features shifted majorly "
                    f"(share {latest.share} > {settings.drift_max_share}); worst: {', '.join(latest.worst)}. "
                    "Rerun with --allow-drift to score anyway."
                )

        with mlflow.start_run(run_name="evaluate", nested=True):
            params = {"n_rows": len(df), "n_features": len(features), "n_public_features": len(public),
                      "folds": len(rolling_folds()), "min_target_weight": MIN_TARGET_WEIGHT}  # fmt: skip
            mlflow.log_params({**params, "snapshots": ",".join(ORDER)})
            metrics, oof, fitted = evaluate(df, features, time_budget)
            overall = metrics[metrics["family"] == "ALL"]
            for r in overall.itertuples():
                for m in ("rmse", "r2", "pearson", "spearman"):
                    mlflow.log_metric(f"{r.model}.{r.fold}.{m}", float(getattr(r, m)))
            summary = overall.groupby("model")[["rmse", "r2", "pearson", "spearman"]].mean()
            summary = summary.sort_values("pearson")
            for model_name, means in summary.iterrows():
                mlflow.log_metrics({f"{model_name}.mean.{k}": float(v) for k, v in means.items()})
            metrics.to_csv(out_dir / "metrics.csv", index=False)
            mlflow.log_artifact(str(out_dir / "metrics.csv"))

        with mlflow.start_run(run_name="automl", nested=True):
            automl_rows = []
            for (fold, _), fm in fitted.items():
                if isinstance(fm, AutoMLImpact):
                    automl_rows.append({"fold": fold, "learner": fm.best_estimator, **fm.learner_scores})
                    mlflow.log_dict({"learner": fm.best_estimator, "config": fm.best_config,
                                     "validation_pearson": fm.learner_scores}, f"{fold}.json")  # fmt: skip
            automl_df = pd.DataFrame(automl_rows)
            automl_df.to_csv(out_dir / "automl.csv", index=False)
            mlflow.log_artifact(str(out_dir / "automl.csv"))

        with mlflow.start_run(run_name="selection", nested=True):
            labels = _labels(df)
            serving, comparisons = select_serving(oof, labels, metrics)
            shrunk = df[["madden_id", INTERVAL_TARGET]].rename(columns={INTERVAL_TARGET: "y"})
            coverage = interval_coverage(oof, shrunk, serving)
            coverage.to_csv(out_dir / "calibration.csv", index=False)
            oof.to_parquet(out_dir / "oof.parquet", index=False)
            mlflow.log_artifact(str(out_dir / "calibration.csv"))
            mlflow.log_dict({"serving": serving, "comparisons": [c.as_dict() for c in comparisons]},
                            "comparisons.json")  # fmt: skip
            if len(coverage):
                mlflow.log_metric(
                    "interval80.coverage", float(np.average(coverage["coverage"], weights=coverage["n"]))
                )

        # on the parent run, next to the registered model: the next run's promotion gate reads it there
        mlflow.log_artifact(str(out_dir / "oof.parquet"), artifact_path="selection")
        champ = registry.current_champion(settings.registered_model)
        decision = registry.decide(serving, fp["feature_set"], oof, labels, champ, settings.promotion_alpha)
        served = serving
        if not decision.promote and champ is not None and any(n == champ.model_name for _, n in fitted):
            served = champ.model_name  # the champion's spec keeps serving, refit on this run's folds
        log.info("selected %s; %s; serving %s", serving, decision.reason, served)

        curves = fair_value_curves(df)
        final = next(m for m in model_zoo(features, time_budget) if m.name == served)
        final.fit(df, df[TARGET], df[WEIGHT])
        rating_only = PerFamilyRidge(["mad_rating_z"], name="madden_rating_only").fit(
            df, df[TARGET], df[WEIGHT]
        )
        bundle = {"model": final, "model_name": served, "rating_only": rating_only, "features": public,
                  "halfwidth": conformal_halfwidth(oof, df, served), "fair_value": curves,
                  "fingerprint": fp, "mlflow_run_id": run.info.run_id}  # fmt: skip
        joblib.dump(bundle, out_dir / "impact_model.joblib")
        version = registry.register(
            settings.registered_model, out_dir / "impact_model.joblib",
            {"model_name": serving, "feature_set": fp["feature_set"], "features_hash": fp["features"],
             "raw_hash": fp["raw"], "decision": decision.reason},
            decision.promote,
        )  # fmt: skip
        write_predictions(fitted, served, bundle["halfwidth"], curves, run.info.run_id)
        selection = {"selected": serving, "served": served, "registry_version": version,
                     "promoted": decision.promote, "reason": decision.reason,
                     "comparisons": [c.as_dict() for c in comparisons]}  # fmt: skip
        (out_dir / "selection.json").write_text(json.dumps(selection, indent=2))
        mlflow.set_tags({"selected_model": serving, "served_model": served, "registry_version": version,
                         "promoted": str(decision.promote), "status": "ok"})  # fmt: skip

    log.info("\n%s", summary.round(3).to_string())
    return {
        "run_id": run.info.run_id,
        "selected": serving,
        "served": served,
        "registry": {"version": version, "promoted": decision.promote, "reason": decision.reason},
        "automl_learners": automl_df.to_dict(orient="records"),
        "interval80_coverage": coverage.to_dict(orient="records"),
        "drift": [v.__dict__ for v in verdicts],
        "summary": summary.round(4).to_dict(orient="index"),
    }


def write_predictions(
    fitted: Fitted,
    served: str,
    halfwidth: dict[str, float],
    curves: dict[str, IsotonicRegression],
    run_id: str,
) -> None:
    """marts.predictions: out-of-time predictions for every Madden player in each tested snapshot.

    Each snapshot is scored by the fold model that never saw it, so every number in the
    app is an honest forecast that could have been made at the snapshot's publication time.
    """
    allf = warehouse.query("SELECT * FROM marts.features")
    out = []
    for fold in rolling_folds():
        te = allf[allf["snapshot_id"] == fold.test].reset_index(drop=True)
        model, rating_only = fitted[(fold.test, served)], fitted[(fold.test, "madden_rating_only")]
        te["pred_z"] = model.predict(te)
        te["rating_implied_z"] = rating_only.predict(te)
        hw = te["family"].map(halfwidth)
        te["pred_lo"], te["pred_hi"] = te["pred_z"] - hw, te["pred_z"] + hw
        # positive gap: Madden's rating implies more impact than public data forecasts (overrated)
        te["madden_gap"] = te["rating_implied_z"] - te["pred_z"]
        te["fair_cap_pct"] = [
            float(curves[f].predict([z])[0]) if f in curves else np.nan
            for f, z in zip(te["family"], te["pred_z"], strict=True)
        ]
        te["cap_surplus_pct"] = te["fair_cap_pct"] - te["mkt_apy_cap_pct"]
        te["top_factors"] = _top_contributions(model, te)
        te["model_run_id"] = run_id
        te["model_name"] = served
        out.append(te[PREDICTION_COLUMNS])
    preds = pd.concat(out, ignore_index=True)
    with warehouse.connect() as con:
        warehouse.write_table(con, "marts", "predictions", preds)


PREDICTION_COLUMNS = [
    "snapshot_id", "season", "madden_id", "gsis_id", "name", "team_abbr", "position", "position_group",
    "family", "mad_rating_raw", "pred_z", "pred_lo", "pred_hi", "rating_implied_z", "madden_gap",
    "target_z", "target_z_shrunk", "target_weight", "target_rate", "target_n", "target_games",
    "mkt_apy_cap_pct", "fair_cap_pct", "cap_surplus_pct", "prod_blend_z", "bio_age", "top_factors",
    "model_run_id", "model_name",
]  # fmt: skip
