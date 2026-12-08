"""Read-through cache for API results that only change when the pipeline rewrites its outputs.

Leaderboards, snapshot lists and model summaries are pure functions of the warehouse file (and of the
training outputs in ``models_dir``), so a result is cached under its arguments plus the size and
modification time of those files. Rebuilding or retraining changes the stamp, which invalidates
every entry at once: no TTLs to tune and no stale reads after ``madden all``.
"""

from __future__ import annotations

import functools
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

import duckdb

from madden.config import get_settings

P = ParamSpec("P")
R = TypeVar("R")

MAX_ENTRIES = 512

_lock = threading.Lock()
_entries: OrderedDict[Hashable, Any] = OrderedDict()
stats = {"hits": 0, "misses": 0}


def _stamp(path: Path) -> tuple[str, int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (str(path), st.st_mtime_ns, st.st_size)


def data_stamp() -> tuple[Any, ...]:
    """Identity of the data every cached result is derived from."""
    s = get_settings()
    files = [s.warehouse_path, *(s.models_dir / f for f in ("metrics.csv", "selection.json", "drift.csv"))]
    return tuple(_stamp(p) for p in files)


def _key_arg(x: Any) -> Any:
    # connections/cursors are per-request plumbing, not part of what is being asked for
    return None if isinstance(x, duckdb.DuckDBPyConnection) else x


def cached(fn: Callable[P, R]) -> Callable[P, R]:
    """Cache ``fn`` by its (non-connection) arguments and the current data stamp.

    Returned objects are shared between callers, so callers must not mutate them.
    ``functools.wraps`` keeps the signature visible to FastAPI for parameter parsing.
    """

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        key = (
            fn.__qualname__,
            data_stamp(),
            tuple(_key_arg(a) for a in args),
            tuple(sorted((k, _key_arg(v)) for k, v in kwargs.items())),
        )
        with _lock:
            if key in _entries:
                _entries.move_to_end(key)
                stats["hits"] += 1
                return _entries[key]  # type: ignore[no-any-return]
        value = fn(*args, **kwargs)
        with _lock:
            stats["misses"] += 1
            _entries[key] = value
            while len(_entries) > MAX_ENTRIES:
                _entries.popitem(last=False)
        return value

    return wrapper


def clear() -> None:
    with _lock:
        _entries.clear()
        stats.update(hits=0, misses=0)
