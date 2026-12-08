import numpy as np
import pandas as pd

from madden.models.drift import feature_drift, psi, reference_snapshots, verdict


def test_psi_small_for_same_distribution_large_for_shift() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=2000), rng.normal(size=2000)
    assert psi(a, b) < 0.05
    assert psi(a, b + 1.5) > 0.25


def test_reference_prefers_same_release_kind() -> None:
    assert reference_snapshots(["m21_launch", "m23_launch", "m24_wk13"], "m26_wk15") == ["m24_wk13"]
    assert reference_snapshots(["m21_launch"], "m24_wk13") == ["m21_launch"]


def test_gate_fails_when_most_features_shift() -> None:
    rng = np.random.default_rng(1)
    n = 500
    ref = pd.DataFrame({"snapshot_id": "m21_launch", "a": rng.normal(size=n), "b": rng.normal(size=n)})
    ok = pd.DataFrame({"snapshot_id": "m23_launch", "a": rng.normal(size=n), "b": rng.normal(size=n)})
    bad = ok.assign(a=ok["a"] + 3, b=np.nan)  # shifted values and a feed that went empty
    good = verdict(feature_drift(pd.concat([ref, ok]), ["a", "b"], ["m21_launch"], "m23_launch"), 0.35)
    broken = verdict(feature_drift(pd.concat([ref, bad]), ["a", "b"], ["m21_launch"], "m23_launch"), 0.35)
    assert good.passed and good.major == 0
    assert not broken.passed and broken.major == 2
