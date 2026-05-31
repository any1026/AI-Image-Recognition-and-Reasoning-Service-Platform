from __future__ import annotations

import csv
import random
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from backend.app.core.config import get_settings
from backend.app.db import db_session, init_db, json_dumps, json_loads, row_to_dict
from backend.app.schemas import (
    DatasetCreate,
    DatasetRead,
    DatasetStatus,
    SplitResult,
    TaskType,
    model_to_dict,
)
from backend.app.services.file_utils import IMAGE_EXTENSIONS, LABEL_EXTENSIONS, copy_file, save_bytes


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dataset_to_read(row: Dict[str, Any]) -> DatasetRead:
    return DatasetRead(
        id=row["id"],
        name=row["name"],
        task_type=row["task_type"],
        image_dir=row["image_dir"],
        label_dir=row["label_dir"],
        classes=json_loads(row["classes_json"], []),
        train_ratio=row["train_ratio"],
        val_ratio=row["val_ratio"],
        status=row["status"],
        stats=json_loads(row["stats_json"], {}),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def create_dataset(payload: DatasetCreate) -> DatasetRead:
    init_db()
    settings = get_settings()
    dataset_id = uuid.uuid4().hex
    root = settings.data_dir / "raw" / dataset_id
    image_dir = root / "images"
    label_dir = root / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    now = utc_now()
    data = model_to_dict(payload)
    val_ratio = round(1.0 - float(data["train_ratio"]), 4)

    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO datasets (
                id, name, task_type, image_dir, label_dir, classes_json, train_ratio,
                val_ratio, status, stats_json, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                data["name"],
                data["task_type"].value if hasattr(data["task_type"], "value") else data["task_type"],
                str(image_dir),
                str(label_dir),
                json_dumps(data["classes"]),
                float(data["train_ratio"]),
                val_ratio,
                DatasetStatus.created.value,
                json_dumps({}),
                now,
                now,
            ),
        )
    return get_dataset(dataset_id)


def list_datasets() -> List[DatasetRead]:
    init_db()
    with db_session() as conn:
        rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
    return [_dataset_to_read(dict(row)) for row in rows]


def get_dataset(dataset_id: str) -> DatasetRead:
    init_db()
    with db_session() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if row is None:
        raise KeyError(f"dataset not found: {dataset_id}")
    return _dataset_to_read(dict(row))


def _update_dataset(dataset_id: str, **fields: Any) -> DatasetRead:
    fields["updated_at"] = utc_now()
    assignments = ", ".join(f"{name} = ?" for name in fields)
    values = list(fields.values()) + [dataset_id]
    with db_session() as conn:
        conn.execute(f"UPDATE datasets SET {assignments} WHERE id = ?", values)
    return get_dataset(dataset_id)


def save_dataset_uploads(
    dataset_id: str,
    images: Sequence[Tuple[str, bytes]],
    labels: Optional[Sequence[Tuple[str, bytes]]] = None,
) -> Dict[str, int]:
    dataset = get_dataset(dataset_id)
    image_dir = Path(dataset.image_dir)
    label_dir = Path(dataset.label_dir or image_dir.parent / "labels")
    image_count = 0
    label_count = 0

    for filename, content in images:
        if Path(filename).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        save_bytes(image_dir, filename, content)
        image_count += 1

    for filename, content in labels or []:
        if Path(filename).suffix.lower() not in LABEL_EXTENSIONS:
            continue
        save_bytes(label_dir, filename, content)
        label_count += 1

    return {"images": image_count, "labels": label_count}


def import_local_dataset(dataset_id: str, image_dir: Path, label_dir: Optional[Path] = None) -> Dict[str, int]:
    dataset = get_dataset(dataset_id)
    imported_images = 0
    imported_labels = 0
    for image in _iter_files(image_dir, IMAGE_EXTENSIONS):
        copy_file(image, Path(dataset.image_dir))
        imported_images += 1
    if label_dir and label_dir.exists() and dataset.label_dir:
        for label in _iter_files(label_dir, LABEL_EXTENSIONS):
            copy_file(label, Path(dataset.label_dir))
            imported_labels += 1
    return {"images": imported_images, "labels": imported_labels}


def scan_dataset(dataset_id: str) -> Dict[str, Any]:
    dataset = get_dataset(dataset_id)
    image_paths = list(_iter_files(Path(dataset.image_dir), IMAGE_EXTENSIONS))
    label_paths = list(_iter_files(Path(dataset.label_dir), LABEL_EXTENSIONS)) if dataset.label_dir else []
    label_stems = {path.stem for path in label_paths}
    missing_labels = [path.name for path in image_paths if path.stem not in label_stems]
    stats = {
        "image_count": len(image_paths),
        "label_count": len(label_paths),
        "missing_label_count": len(missing_labels),
        "missing_label_examples": missing_labels[:10],
        "classes": dataset.classes,
        "task_type": dataset.task_type.value,
    }
    _update_dataset(dataset_id, status=DatasetStatus.scanned.value, stats_json=json_dumps(stats))
    return stats


def prepare_dataset_split(dataset_id: str, seed: int = 42, val_ratio: Optional[float] = None) -> SplitResult:
    dataset = get_dataset(dataset_id)
    image_paths = list(_iter_files(Path(dataset.image_dir), IMAGE_EXTENSIONS))
    if not image_paths:
        raise ValueError("dataset has no images to split")

    ratio = dataset.val_ratio if val_ratio is None else val_ratio
    rng = random.Random(seed)
    shuffled = image_paths[:]
    rng.shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * ratio))) if len(shuffled) > 1 else 0
    val_images = set(shuffled[:val_count])

    processed_dir = get_settings().data_dir / "processed" / dataset_id
    if processed_dir.exists():
        shutil.rmtree(processed_dir)

    train_image_dir = processed_dir / "images" / "train"
    val_image_dir = processed_dir / "images" / "val"
    train_label_dir = processed_dir / "labels" / "train"
    val_label_dir = processed_dir / "labels" / "val"
    for folder in (train_image_dir, val_image_dir, train_label_dir, val_label_dir):
        folder.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    counts = {"train": 0, "val": 0}
    for image in shuffled:
        split_name = "val" if image in val_images else "train"
        target_image_dir = val_image_dir if split_name == "val" else train_image_dir
        copied_image = copy_file(image, target_image_dir)
        copied_label = _copy_matching_label(dataset, image, val_label_dir if split_name == "val" else train_label_dir)
        rows.append(
            {
                "split": split_name,
                "image": str(copied_image),
                "label": str(copied_label) if copied_label else "",
            }
        )
        counts[split_name] += 1

    manifest_path = processed_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["split", "image", "label"])
        writer.writeheader()
        writer.writerows(rows)

    data_yaml_path = processed_dir / "data.yaml"
    data_yaml_path.write_text(_build_yolo_data_yaml(processed_dir, dataset.classes), encoding="utf-8")

    stats = dict(dataset.stats)
    stats.update({"split_counts": counts, "processed_dir": str(processed_dir)})
    updated = _update_dataset(
        dataset_id,
        status=DatasetStatus.split.value,
        stats_json=json_dumps(stats),
    )
    return SplitResult(
        dataset=updated,
        processed_dir=str(processed_dir),
        manifest_path=str(manifest_path),
        data_yaml_path=str(data_yaml_path),
        counts=counts,
    )


def _copy_matching_label(dataset: DatasetRead, image_path: Path, target_dir: Path) -> Optional[Path]:
    if not dataset.label_dir:
        return None
    for extension in LABEL_EXTENSIONS:
        candidate = Path(dataset.label_dir) / f"{image_path.stem}{extension}"
        if candidate.exists():
            return copy_file(candidate, target_dir)
    return None


def _build_yolo_data_yaml(processed_dir: Path, classes: Sequence[str]) -> str:
    names = "\n".join(f"  {index}: {name}" for index, name in enumerate(classes))
    return (
        f"path: {processed_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(classes)}\n"
        "names:\n"
        f"{names}\n"
    )


def _iter_files(folder: Path, extensions: Iterable[str]) -> List[Path]:
    if not folder.exists():
        return []
    lowered = {item.lower() for item in extensions}
    return sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in lowered)
