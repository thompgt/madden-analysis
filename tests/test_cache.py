"""API result cache: hits on repeat calls, invalidated when the warehouse changes."""

from __future__ import annotations

import os

from fastapi.testclient import TestClient

from madden.api import cache
from madden.config import get_settings


def test_repeat_requests_hit_cache_and_rebuild_invalidates(client: TestClient) -> None:
    cache.clear()
    url = "/leaderboards/madden-gap?direction=underrated&min_rating=0"
    first = client.get(url).json()
    misses = cache.stats["misses"]
    assert client.get(url).json() == first
    assert cache.stats["hits"] >= 1 and cache.stats["misses"] == misses

    wh = get_settings().warehouse_path
    st = wh.stat()
    os.utime(wh, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))  # simulate `madden build`
    client.get(url)
    assert cache.stats["misses"] > misses
