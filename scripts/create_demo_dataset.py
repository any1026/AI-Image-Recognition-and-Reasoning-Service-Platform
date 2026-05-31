from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas import DatasetCreate
from backend.app.services.datasets import create_dataset, import_local_dataset, prepare_dataset_split, scan_dataset


def generate_source_dataset(output_dir: Path, count: int = 12, seed: int = 42) -> Tuple[Path, Path]:
    rng = random.Random(seed)
    image_dir = output_dir / "images"
    label_dir = output_dir / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        width, height = 320, 240
        image = Image.new("RGB", (width, height), color=(245, 245, 245))
        draw = ImageDraw.Draw(image)
        x1 = rng.randint(35, 150)
        y1 = rng.randint(30, 110)
        box_w = rng.randint(70, 120)
        box_h = rng.randint(50, 90)
        x2 = min(width - 20, x1 + box_w)
        y2 = min(height - 20, y1 + box_h)
        color = rng.choice([(220, 60, 60), (40, 140, 220), (40, 170, 90)])
        draw.rectangle((x1, y1, x2, y2), fill=color)
        image_path = image_dir / f"demo_{index:03d}.jpg"
        image.save(image_path, quality=92)

        cx = ((x1 + x2) / 2) / width
        cy = ((y1 + y2) / 2) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        (label_dir / f"demo_{index:03d}.txt").write_text(
            f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n",
            encoding="utf-8",
        )
    return image_dir, label_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a tiny local YOLO-format demo dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/demo_source"))
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()

    image_dir, label_dir = generate_source_dataset(args.output_dir, count=args.count)
    dataset = create_dataset(
        DatasetCreate(
            name="demo-shape-detection",
            task_type="detection",
            classes=["shape"],
            train_ratio=0.8,
        )
    )
    imported = import_local_dataset(dataset.id, image_dir, label_dir)
    stats = scan_dataset(dataset.id)
    split = prepare_dataset_split(dataset.id)
    print({"dataset_id": dataset.id, "imported": imported, "stats": stats, "split": split.counts})


if __name__ == "__main__":
    main()
