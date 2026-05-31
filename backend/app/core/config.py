from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    app_name: str
    host: str
    port: int
    project_root: Path
    data_dir: Path
    database_path: Path
    api_base_url: str


def _resolve_path(value: str | None, default: Path) -> Path:
    raw = Path(value) if value else default
    if not raw.is_absolute():
        raw = PROJECT_ROOT / raw
    return raw.resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data_dir = _resolve_path(os.getenv("AIIR_DATA_DIR"), PROJECT_ROOT / "data")
    database_path = _resolve_path(os.getenv("AIIR_DATABASE_PATH"), data_dir / "platform.db")
    return Settings(
        app_name="AI Image Recognition Training and Inference Platform",
        host=os.getenv("AIIR_HOST", "0.0.0.0"),
        port=int(os.getenv("AIIR_PORT", "8000")),
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        database_path=database_path,
        api_base_url=os.getenv("AIIR_API_BASE_URL", "http://localhost:8000"),
    )


def ensure_runtime_directories() -> None:
    settings = get_settings()
    for folder in (
        settings.data_dir,
        settings.data_dir / "raw",
        settings.data_dir / "processed",
        settings.data_dir / "runs",
        settings.data_dir / "models",
        settings.data_dir / "inference",
    ):
        folder.mkdir(parents=True, exist_ok=True)
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
