import numpy as np
import pandas as pd

from madden.models.stats import conformal_halfwidths, interval_coverage, paired_bootstrap


def _oof(seed: int = 0, n: int = 300) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for fold in ("f1", "f2", "f3"):
        ids = [f"{fold}:{i}" for i in range(n)]
        y = rng.normal(size=n)
        labels.append(pd.DataFrame({"madden_id": ids, "y": y, "w": 1.0}))
        for model, noise in (("good", 0.5), ("bad", 3.0), ("good_twin", 0.5)):
            p = y + rng.normal(scale=noise, size=n)
            rows.append(
                pd.DataFrame({"madden_id": ids, "fold": fold, "family": "QB", "model": model, "pred": p})
            )
    return pd.concat(rows, ignore_index=True), pd.concat(labels, ignore_index=True)


def test_paired_bootstrap_detects_real_difference_and_not_a_tie() -> None:
    oof, labels = _oof()
    real = paired_bootstrap(oof, labels, "good", "bad", n_boot=200)
    tie = paired_bootstrap(oof, labels, "good", "good_twin", n_boot=200)
    assert real.a_better and real.p_value < 0.01 and real.n == 900
    assert not tie.a_better and tie.lo < 0 < tie.hi


def test_interval_coverage_close_to_nominal_for_stable_errors() -> None:
    oof, labels = _oof(seed=3, n=2000)
    cov = interval_coverage(oof, labels, "good")
    assert list(cov["fold"]) == ["f2", "f3"]
    assert ((cov["coverage"] - 0.8).abs() < 0.04).all()


def test_conformal_halfwidths_keep_family_spread_with_pooled_level() -> None:
    rng = np.random.default_rng(0)
    fam = pd.Series(["QB"] * 2000 + ["WR"] * 2000)
    resid = pd.Series(np.abs(np.r_[rng.normal(scale=1.0, size=2000), rng.normal(scale=3.0, size=2000)]))
    hw = conformal_halfwidths(resid, fam)
    assert 2.7 < hw["WR"] / hw["QB"] < 3.3
    assert abs(float((resid <= fam.map(hw)).mean()) - 0.8) < 0.02
