"""Structured logging: JSON lines with request ids, and the X-Request-ID round trip."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi.testclient import TestClient

from madden.logs import JsonFormatter, request_id


def test_json_formatter_includes_extras_and_request_id() -> None:
    rec = logging.LogRecord("madden.x", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    rec.rows = 3
    token = request_id.set("abc")
    try:
        out = json.loads(JsonFormatter().format(rec))
    finally:
        request_id.reset(token)
    assert out["msg"] == "hello world" and out["rows"] == 3 and out["request_id"] == "abc"
    assert out["level"] == "INFO" and out["logger"] == "madden.x"


def test_request_id_echoed_and_access_logged(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="madden.access"):
        r = client.get("/health", headers={"X-Request-ID": "req-42"})
        generated = client.get("/health").headers["x-request-id"]
    assert r.headers["x-request-id"] == "req-42" and generated and generated != "req-42"
    access = [rec for rec in caplog.records if rec.name == "madden.access"]
    assert access[0].status == 200 and access[0].path == "/health" and access[0].duration_ms >= 0
