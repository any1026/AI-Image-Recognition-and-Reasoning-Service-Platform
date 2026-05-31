from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from backend.app.core import config
from backend.app.db import init_db
from backend.app.schemas import DatasetCreate, TrainingRequest
from backend.app.services.datasets import create_dataset, import_local_dataset, prepare_dataset_split, scan_dataset
from backend.app.services.inference import infer_local_image
from backend.app.services.training import create_experiment, run_training_job


def _configure_tmp_runtime(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AIIR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AIIR_DATABASE_PATH", str(tmp_path / "data" / "platform.db"))
    config.get_settings.cache_clear()
    init_db()


def _make_sample_dataset(root: Path, count: int = 6) -> tuple[Path, Path]:
    image_dir = root / "images"
    label_dir = root / "labels"
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    for index in range(count):
        width, height = 160, 120
        image = Image.new("RGB", (width, height), (245, 245, 245))
        draw = ImageDraw.Draw(image)
        x1, y1, x2, y2 = 30 + index, 25, 95 + index, 80
        draw.rectangle((x1, y1, x2, y2), fill=(220, 50, 50))
        image.save(image_dir / f"sample_{index}.jpg")
        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        (label_dir / f"sample_{index}.txt").write_text(
            f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n",
            encoding="utf-8",
        )
    return image_dir, label_dir


def test_dataset_split_training_and_inference(tmp_path: Path, monkeypatch) -> None:
    _configure_tmp_runtime(tmp_path, monkeypatch)
    image_dir, label_dir = _make_sample_dataset(tmp_path / "source")

    dataset = create_dataset(DatasetCreate(name="pytest-demo", classes=["shape"], train_ratio=0.67))
    imported = import_local_dataset(dataset.id, image_dir, label_dir)
    assert imported == {"images": 6, "labels": 6}

    stats = scan_dataset(dataset.id)
    assert stats["image_count"] == 6
    assert stats["missing_label_count"] == 0

    split = prepare_dataset_split(dataset.id, seed=123)
    assert split.counts["train"] > 0
    assert split.counts["val"] > 0
    assert Path(split.data_yaml_path).exists()

    experiment = create_experiment(
        TrainingRequest(dataset_id=dataset.id, name="pytest-dry-run", epochs=2, dry_run=True)
    )
    experiment = run_training_job(experiment.id)
    assert experiment.status == "completed"
    assert experiment.metrics["mode"] == "dry_run"
    assert Path(experiment.onnx_path).exists()

    result = infer_local_image(experiment.id, next(image_dir.glob("*.jpg")))
    assert result.engine in {"heuristic", "heuristic_fallback"}
    assert result.detections
    assert Path(result.visualization_path).exists()
