import mlflow
import numpy as np
import pandas as pd

from madden.models import registry


def _oof(model: str, noise: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    ids = [f"p{i}" for i in range(400)]
    y = rng.normal(size=400)
    p = y + np.random.default_rng(seed).normal(scale=noise, size=400)
    oof = pd.DataFrame({"madden_id": ids, "fold": np.repeat(["f1", "f2"], 200), "family": "QB",
                        "model": model, "pred": p})  # fmt: skip
    return oof, pd.DataFrame({"madden_id": ids, "y": y, "w": 1.0})


def test_gate_reads_champion_predictions_from_the_registered_run(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    mlflow.set_experiment("t")
    champ_oof, labels = _oof("lightgbm_public", noise=0.5, seed=1)
    with mlflow.start_run() as run:
        champ_oof.to_parquet(tmp_path / "oof.parquet")
        mlflow.log_artifact(str(tmp_path / "oof.parquet"), artifact_path="selection")
    champ = registry.Champion("1", run.info.run_id, "lightgbm_public", "fs")
    assert registry.champion_oof(champ) is not None

    worse, _ = _oof("automl_public", noise=3.0, seed=2)
    better, _ = _oof("automl_public", noise=0.1, seed=3)
    keep = registry.decide("automl_public", "fs", worse, labels, champ, 0.05)
    take = registry.decide("automl_public", "fs", better, labels, champ, 0.05)
    assert not keep.promote and keep.comparison is not None
    assert take.promote and "beats champion" in take.reason
    assert registry.decide("automl_public", "other", worse, labels, champ, 0.05).promote  # schema changed
    mlflow.set_tracking_uri("")
