import pandas as pd

from madden.models.versioning import fingerprint, frame_hash


def test_frame_hash_ignores_row_order_but_not_values() -> None:
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4, 5, 6]})
    assert frame_hash(a) == frame_hash(a.iloc[::-1])
    assert frame_hash(a) != frame_hash(a.assign(x=[1.0, 2.0, 3.5]))


def test_fingerprint_changes_with_feature_set(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("MADDEN_DATA_DIR", str(tmp_path))
    from madden.config import get_settings

    get_settings.cache_clear()
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "t": [0.1, 0.2]})
    f1, f2 = fingerprint(df, ["a"], ["t"]), fingerprint(df, ["a", "b"], ["t"])
    assert f1["feature_set"] != f2["feature_set"] and f1["raw_files"] == 0
    get_settings.cache_clear()
