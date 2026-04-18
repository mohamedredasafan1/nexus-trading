import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from nexus.api.server import app


def test_health() -> None:
    with TestClient(app) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_tools_list() -> None:
    with TestClient(app) as client:
        r = client.get("/tools")
    assert r.status_code == 200
    names = r.json()["tools"]
    assert "get_spread_state" in names
    assert len(names) == 17
