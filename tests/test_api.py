from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core import config
from backend.app.main import create_app


def test_api_health(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AIIR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AIIR_DATABASE_PATH", str(tmp_path / "data" / "platform.db"))
    config.get_settings.cache_clear()
    with TestClient(create_app()) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
