from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class TaskType(str, Enum):
    detection = "detection"
    classification = "classification"


class DatasetStatus(str, Enum):
    created = "created"
    scanned = "scanned"
    split = "split"


class ExperimentStatus(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class DatasetCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    task_type: TaskType = TaskType.detection
    classes: List[str] = Field(default_factory=lambda: ["object"])
    train_ratio: float = Field(default=0.8, gt=0.0, lt=1.0)
    seed: int = Field(default=42, ge=0)

    @field_validator("classes")
    @classmethod
    def classes_must_not_be_empty(cls, value: List[str]) -> List[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("classes must contain at least one class name")
        return cleaned


class DatasetRead(BaseModel):
    id: str
    name: str
    task_type: TaskType
    image_dir: str
    label_dir: Optional[str]
    classes: List[str]
    train_ratio: float
    val_ratio: float
    status: DatasetStatus
    stats: Dict[str, Any]
    created_at: str
    updated_at: str


class DatasetScanResult(BaseModel):
    dataset: DatasetRead
    stats: Dict[str, Any]


class SplitResult(BaseModel):
    dataset: DatasetRead
    processed_dir: str
    manifest_path: str
    data_yaml_path: str
    counts: Dict[str, int]


class TrainingRequest(BaseModel):
    dataset_id: str
    name: str = Field(..., min_length=1, max_length=80)
    model_type: str = Field(default="yolov8")
    model_size: str = Field(default="n")
    epochs: int = Field(default=10, ge=1, le=500)
    image_size: int = Field(default=640, ge=64, le=1536)
    batch_size: int = Field(default=8, ge=1, le=128)
    device: str = "cpu"
    dry_run: bool = True


class ExperimentRead(BaseModel):
    id: str
    dataset_id: str
    name: str
    model_type: str
    model_size: str
    params: Dict[str, Any]
    status: ExperimentStatus
    metrics: Dict[str, Any]
    artifact_dir: str
    model_path: Optional[str]
    onnx_path: Optional[str]
    logs: str
    created_at: str
    updated_at: str


class Detection(BaseModel):
    label: str
    confidence: float
    box: List[float] = Field(description="[x1, y1, x2, y2] in source image pixels")


class InferenceResult(BaseModel):
    id: str
    experiment_id: str
    input_path: str
    visualization_path: Optional[str]
    engine: str
    detections: List[Detection]
    latency_ms: float
    created_at: str


def model_to_dict(model: BaseModel) -> Dict[str, Any]:
    if hasattr(model, "model_dump"):
        return model.model_dump()
    return model.dict()


def path_to_str(path: str | Path | None) -> Optional[str]:
    if path is None:
        return None
    return str(path)
