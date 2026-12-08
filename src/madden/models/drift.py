"""Feature drift between a new Madden release and the releases the model was trained on.

For each feature, the Population Stability Index (PSI) compares the new release's
distribution with the training releases' (deciles of the reference). Conventional reading:
< 0.10 stable, 0.10-0.25 moderate, > 0.25 major shift. A jump in the missing-value rate
is reported separately, because PSI only sees non-missing values.

Launch and in-season releases differ by design (year-to-date stats don't exist before
week 1), so a release is compared against training releases of the same kind when there
are any. The gate fails scoring when too large a share of features shifts majorly:
that usually means a changed data feed or a broken join, not football.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from madden.config import SNAPSHOTS_BY_ID

MAJOR_PSI = 0.25
MIN_ROWS = 50  # below this on either side, PSI is too noisy to judge


class DriftError(RuntimeError):
    """Raised when a release drifts past the gate; rerun with --allow-drift to override."""


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant feature: compare the share at the constant instead
        edges = np.array([-np.inf, edges[0], np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def reference_snapshots(train: list[str], test: str) -> list[str]:
    same = [s for s in train if SNAPSHOTS_BY_ID[s].kind == SNAPSHOTS_BY_ID[test].kind]
    return same or list(train)


def feature_drift(df: pd.DataFrame, features: list[str], train: list[str], test: str) -> pd.DataFrame:
    ref_ids = reference_snapshots(train, test)
    ref, cur = df[df["snapshot_id"].isin(ref_ids)], df[df["snapshot_id"] == test]
    rows = []
    for f in features:
        r, c = ref[f].to_numpy(float), cur[f].to_numpy(float)
        nr, nc = int(np.isfinite(r).sum()), int(np.isfinite(c).sum())
        value = psi(r, c) if min(nr, nc) >= MIN_ROWS else np.nan
        miss_r, miss_c = 1 - nr / max(len(r), 1), 1 - nc / max(len(c), 1)
        rows.append({"snapshot_id": test, "reference": ",".join(ref_ids), "feature": f, "psi": value,
                     "missing_ref": miss_r, "missing_cur": miss_c})  # fmt: skip
    out = pd.DataFrame(rows)
    out["missing_shift"] = (out["missing_cur"] - out["missing_ref"]).abs()
    out["major"] = (out["psi"] > MAJOR_PSI) | (out["missing_shift"] > 0.5)
    return out


@dataclass(frozen=True)
class DriftVerdict:
    snapshot_id: str
    checked: int
    major: int
    share: float
    passed: bool
    worst: list[str]


def verdict(report: pd.DataFrame, max_share: float) -> DriftVerdict:
    checked = report[report["psi"].notna() | (report["missing_shift"] > 0.5)]
    major = checked[checked["major"]]
    share = len(major) / max(len(checked), 1)
    worst = major.sort_values("psi", ascending=False)["feature"].head(5).tolist()
    return DriftVerdict(str(report["snapshot_id"].iloc[0]), len(checked), len(major), round(share, 3),
                        share <= max_share, worst)  # fmt: skip
