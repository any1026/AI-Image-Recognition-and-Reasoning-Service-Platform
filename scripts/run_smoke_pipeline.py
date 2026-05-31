from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas import DatasetCreate, TrainingRequest
from backend.app.services.datasets import create_dataset, import_local_dataset, prepare_dataset_split, scan_dataset
from backend.app.services.inference import infer_local_image
from backend.app.services.training import create_experiment, run_training_job
from scripts.create_demo_dataset import generate_source_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local end-to-end smoke pipeline.")
    parser.add_argument("--work-dir", type=Path, default=Path("data/smoke_source"))
    args = parser.parse_args()

    image_dir, label_dir = generate_source_dataset(args.work_dir, count=10)
    dataset = create_dataset(
        DatasetCreate(name="smoke-shape-detection", task_type="detection", classes=["shape"])
    )
    imported = import_local_dataset(dataset.id, image_dir, label_dir)
    stats = scan_dataset(dataset.id)
    split = prepare_dataset_split(dataset.id)
    experiment = create_experiment(
        TrainingRequest(
            dataset_id=dataset.id,
            name="smoke-yolov8n-dry-run",
            model_size="n",
            epochs=3,
            dry_run=True,
        )
    )
    experiment = run_training_job(experiment.id)
    result = infer_local_image(experiment.id, next(image_dir.glob("*.jpg")))
    print(
        {
            "dataset_id": dataset.id,
            "imported": imported,
            "stats": stats,
            "split_counts": split.counts,
            "experiment_id": experiment.id,
            "metrics": experiment.metrics,
            "inference": result.model_dump(),
        }
    )


if __name__ == "__main__":
    main()
