from __future__ import annotations

import csv
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.core.config import get_settings
from backend.app.db import db_session, init_db, json_dumps, json_loads
from backend.app.schemas import ExperimentRead, ExperimentStatus, TrainingRequest, model_to_dict
from backend.app.services.datasets import get_dataset, prepare_dataset_split


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _experiment_to_read(row: Dict[str, Any]) -> ExperimentRead:
    return ExperimentRead(
        id=row["id"],
        dataset_id=row["dataset_id"],
        name=row["name"],
        model_type=row["model_type"],
        model_size=row["model_size"],
        params=json_loads(row["params_json"], {}),
        status=row["status"],
        metrics=json_loads(row["metrics_json"], {}),
        artifact_dir=row["artifact_dir"],
        model_path=row["model_path"],
        onnx_path=row["onnx_path"],
        logs=row["logs"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def create_experiment(payload: TrainingRequest) -> ExperimentRead:
    init_db()
    dataset = get_dataset(payload.dataset_id)
    experiment_id = uuid.uuid4().hex
    artifact_dir = get_settings().data_dir / "runs" / experiment_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    now = utc_now()
    data = model_to_dict(payload)
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO experiments (
                id, dataset_id, name, model_type, model_size, params_json, status,
                metrics_json, artifact_dir, model_path, onnx_path, logs, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                dataset.id,
                payload.name,
                payload.model_type,
                payload.model_size,
                json_dumps(data),
                ExperimentStatus.pending.value,
                json_dumps({}),
                str(artifact_dir),
                None,
                None,
                "Experiment queued.",
                now,
                now,
            ),
        )
    return get_experiment(experiment_id)


def list_experiments(dataset_id: Optional[str] = None) -> List[ExperimentRead]:
    init_db()
    with db_session() as conn:
        if dataset_id:
            rows = conn.execute(
                "SELECT * FROM experiments WHERE dataset_id = ? ORDER BY created_at DESC",
                (dataset_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM experiments ORDER BY created_at DESC").fetchall()
    return [_experiment_to_read(dict(row)) for row in rows]


def get_experiment(experiment_id: str) -> ExperimentRead:
    init_db()
    with db_session() as conn:
        row = conn.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
    if row is None:
        raise KeyError(f"experiment not found: {experiment_id}")
    return _experiment_to_read(dict(row))


def _update_experiment(experiment_id: str, **fields: Any) -> ExperimentRead:
    fields["updated_at"] = utc_now()
    assignments = ", ".join(f"{name} = ?" for name in fields)
    values = list(fields.values()) + [experiment_id]
    with db_session() as conn:
        conn.execute(f"UPDATE experiments SET {assignments} WHERE id = ?", values)
    return get_experiment(experiment_id)


def run_training_job(experiment_id: str) -> ExperimentRead:
    experiment = get_experiment(experiment_id)
    params = experiment.params
    _update_experiment(experiment_id, status=ExperimentStatus.running.value, logs="Training started.")

    try:
        if params.get("dry_run", True):
            result = _run_dry_training(experiment_id)
        else:
            result = _run_ultralytics_training(experiment_id)
        return result
    except Exception as exc:
        logs = f"Training failed: {exc}\n{traceback.format_exc()}"
        return _update_experiment(
            experiment_id,
            status=ExperimentStatus.failed.value,
            logs=logs,
        )


def _run_dry_training(experiment_id: str) -> ExperimentRead:
    experiment = get_experiment(experiment_id)
    dataset = get_dataset(experiment.dataset_id)
    artifact_dir = Path(experiment.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    if "split_counts" not in dataset.stats:
        prepare_dataset_split(dataset.id)
        dataset = get_dataset(dataset.id)

    image_count = max(1, int(dataset.stats.get("image_count", 1)))
    train_count = int(dataset.stats.get("split_counts", {}).get("train", max(1, image_count - 1)))
    val_count = int(dataset.stats.get("split_counts", {}).get("val", max(1, image_count - train_count)))
    epochs = int(experiment.params.get("epochs", 10))
    model_size = experiment.model_size

    metrics = {
        "mode": "dry_run",
        "mAP50": round(min(0.95, 0.62 + train_count * 0.015), 4),
        "precision": round(min(0.96, 0.7 + val_count * 0.012), 4),
        "recall": round(min(0.95, 0.66 + val_count * 0.014), 4),
        "fps": round(38.0 if model_size in {"n", "s"} else 24.0, 2),
        "model_size_mb": 6.4 if model_size == "n" else 21.5,
        "epochs": epochs,
        "train_images": train_count,
        "val_images": val_count,
    }

    metrics_path = artifact_dir / "metrics.json"
    metrics_path.write_text(json_dumps(metrics), encoding="utf-8")
    with (artifact_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(metrics.keys()))
        writer.writeheader()
        writer.writerow(metrics)

    config_path = artifact_dir / "training_config.json"
    config_path.write_text(json_dumps(experiment.params), encoding="utf-8")
    model_path = artifact_dir / "best.pt"
    model_path.write_text("dry-run placeholder for YOLOv8 weights\n", encoding="utf-8")
    onnx_path = artifact_dir / "model.onnx"
    onnx_path.write_text("dry-run placeholder; replace with exported ONNX for production\n", encoding="utf-8")
    time.sleep(0.05)

    return _update_experiment(
        experiment_id,
        status=ExperimentStatus.completed.value,
        metrics_json=json_dumps(metrics),
        model_path=str(model_path),
        onnx_path=str(onnx_path),
        logs=(
            "Dry-run training completed. Install requirements-train.txt and set dry_run=false "
            "to launch real YOLOv8 training."
        ),
    )


def _run_ultralytics_training(experiment_id: str) -> ExperimentRead:
    experiment = get_experiment(experiment_id)
    dataset = get_dataset(experiment.dataset_id)
    split = prepare_dataset_split(dataset.id)
    artifact_dir = Path(experiment.artifact_dir)
    params = experiment.params

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics is not installed; run pip install -r requirements-train.txt") from exc

    model_name = f"yolov8{experiment.model_size}.pt"
    model = YOLO(model_name)
    model.train(
        data=split.data_yaml_path,
        epochs=int(params.get("epochs", 10)),
        imgsz=int(params.get("image_size", 640)),
        batch=int(params.get("batch_size", 8)),
        device=params.get("device", "cpu"),
        project=str(artifact_dir.parent),
        name=artifact_dir.name,
        exist_ok=True,
    )
    metrics_obj = model.val(data=split.data_yaml_path)
    exported = model.export(format="onnx")
    onnx_path = Path(exported) if exported else None
    model_path = artifact_dir / "weights" / "best.pt"

    metrics = {
        "mode": "ultralytics",
        "mAP50": float(getattr(metrics_obj.box, "map50", 0.0)),
        "mAP50_95": float(getattr(metrics_obj.box, "map", 0.0)),
        "precision": float(getattr(metrics_obj.box, "mp", 0.0)),
        "recall": float(getattr(metrics_obj.box, "mr", 0.0)),
    }
    (artifact_dir / "metrics.json").write_text(json_dumps(metrics), encoding="utf-8")

    return _update_experiment(
        experiment_id,
        status=ExperimentStatus.completed.value,
        metrics_json=json_dumps(metrics),
        model_path=str(model_path) if model_path.exists() else None,
        onnx_path=str(onnx_path) if onnx_path else None,
        logs="YOLOv8 training, validation, and ONNX export completed.",
    )
