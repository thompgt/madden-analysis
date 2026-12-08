"""Statistical tests for model choice and interval calibration.

Model comparisons are *paired*: both models are scored on the same players in the same
out-of-time folds, and the bootstrap resamples players within each fold, so the
noise that both models share (a hard-to-predict season, a noisy family) cancels.
The statistic is the mean over folds of the difference in weighted Pearson r.

Interval calibration is measured honestly: the 80% half-width used for fold k comes
only from the residuals of folds before k, exactly as it would have in real time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from madden.models.automl import weighted_pearson


@dataclass(frozen=True)
class Comparison:
    a: str
    b: str
    diff: float  # mean over folds of r(a) - r(b)
    lo: float
    hi: float
    p_value: float  # one-sided: P(diff <= 0)
    n: int

    @property
    def a_better(self) -> bool:
        return self.lo > 0

    def as_dict(self) -> dict[str, float | str | int]:
        return asdict(self)


def _per_fold(frame: pd.DataFrame, idx: list[np.ndarray] | None = None) -> float:
    diffs = []
    for k, (_, g) in enumerate(frame.groupby("fold", sort=True)):
        g = g.iloc[idx[k]] if idx is not None else g
        y, w = g["y"].to_numpy(), g["w"].to_numpy()
        diffs.append(weighted_pearson(y, g["pa"].to_numpy(), w) - weighted_pearson(y, g["pb"].to_numpy(), w))
    return float(np.mean(diffs))


def paired_bootstrap(
    oof: pd.DataFrame, labels: pd.DataFrame, a: str, b: str, n_boot: int = 1000, seed: int = 0
) -> Comparison:
    """Is model ``a`` better at ranking players than model ``b``, out of time?

    ``oof`` has columns madden_id, fold, model, pred; ``labels`` has madden_id, y, w.
    """
    wide = oof[oof["model"].isin([a, b])].pivot_table(
        index=["fold", "madden_id"], columns="model", values="pred"
    )
    frame = wide.rename(columns={a: "pa", b: "pb"}).reset_index().merge(labels, on="madden_id").dropna()
    sizes = frame.groupby("fold", sort=True).size().to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([_per_fold(frame, [rng.integers(0, s, s) for s in sizes]) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return Comparison(a, b, round(_per_fold(frame), 4), round(float(lo), 4), round(float(hi), 4),
                      round(float(np.mean(boots <= 0)), 4), len(frame))  # fmt: skip


def conformal_halfwidths(resid: pd.Series, family: pd.Series, alpha: float = 0.2) -> dict[str, float]:
    """Split-conformal half-width per family: the family's typical error x one pooled quantile.

    Each family keeps its own spread (median absolute residual), but the calibration level is
    estimated on all families together, so small families don't get erratic widths.
    """
    scale = resid.groupby(family).median()
    q = float(np.quantile(resid / family.map(scale), 1 - alpha))
    return {str(f): float(v * q) for f, v in scale.items()}


def interval_coverage(
    oof: pd.DataFrame, labels: pd.DataFrame, model: str, alpha: float = 0.2
) -> pd.DataFrame:
    """Out-of-time coverage of the intervals, per fold and family.

    Fold k's half-widths come only from the residuals of folds before k, as in real time.
    ``labels.y`` is the outcome the interval is for. Returns rows (fold, family, n, halfwidth,
    coverage); target coverage is 1 - alpha.
    """
    m = oof[oof["model"] == model].merge(labels, on="madden_id")
    m["abs_resid"] = (m["y"] - m["pred"]).abs()
    folds = sorted(m["fold"].unique(), key=list(oof["fold"].drop_duplicates()).index)
    rows = []
    for k, fold in enumerate(folds[1:], start=1):
        past, now = m[m["fold"].isin(folds[:k])], m[m["fold"] == fold]
        hw = conformal_halfwidths(past["abs_resid"], past["family"], alpha)
        for fam, g in now.groupby("family"):
            if str(fam) not in hw:
                continue
            rows.append({"fold": fold, "family": fam, "n": len(g), "halfwidth": round(hw[str(fam)], 3),
                         "coverage": round(float((g["abs_resid"] <= hw[str(fam)]).mean()), 3)})  # fmt: skip
    return pd.DataFrame(rows, columns=["fold", "family", "n", "halfwidth", "coverage"])
