from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

from backend.app.core.config import get_settings
from backend.app.db import db_session, init_db, json_dumps
from backend.app.schemas import Detection, InferenceResult
from backend.app.services.datasets import get_dataset
from backend.app.services.file_utils import save_bytes
from backend.app.services.training import get_experiment


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def infer_uploaded_image(
    experiment_id: str,
    filename: str,
    content: bytes,
    confidence_threshold: float = 0.25,
) -> InferenceResult:
    job_id = uuid.uuid4().hex
    job_dir = get_settings().data_dir / "inference" / job_id
    input_path = save_bytes(job_dir, filename, content)
    return infer_local_image(experiment_id, input_path, confidence_threshold=confidence_threshold, job_id=job_id)


def infer_local_image(
    experiment_id: str,
    image_path: Path,
    confidence_threshold: float = 0.25,
    job_id: str | None = None,
) -> InferenceResult:
    init_db()
    start = time.perf_counter()
    experiment = get_experiment(experiment_id)
    dataset = get_dataset(experiment.dataset_id)
    job_id = job_id or uuid.uuid4().hex
    job_dir = get_settings().data_dir / "inference" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    engine = "heuristic"
    detections: List[Detection]
    onnx_path = Path(experiment.onnx_path) if experiment.onnx_path else None
    if onnx_path and onnx_path.exists() and onnx_path.stat().st_size > 256:
        try:
            detections = _predict_with_onnx_yolo(onnx_path, image_path, dataset.classes, confidence_threshold)
            engine = "onnxruntime"
        except Exception:
            detections = _predict_with_heuristic(image_path, dataset.classes)
            engine = "heuristic_fallback"
    else:
        detections = _predict_with_heuristic(image_path, dataset.classes)

    visual_path = job_dir / f"{Path(image_path).stem}_visualized.jpg"
    _draw_detections(image_path, detections, visual_path)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    created_at = utc_now()
    result_payload = {
        "engine": engine,
        "detections": [item.model_dump() for item in detections],
        "latency_ms": latency_ms,
    }

    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO inference_jobs (
                id, experiment_id, input_path, visualization_path, result_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                job_id,
                experiment_id,
                str(image_path),
                str(visual_path),
                json_dumps(result_payload),
                created_at,
            ),
        )

    return InferenceResult(
        id=job_id,
        experiment_id=experiment_id,
        input_path=str(image_path),
        visualization_path=str(visual_path),
        engine=engine,
        detections=detections,
        latency_ms=latency_ms,
        created_at=created_at,
    )


def _predict_with_heuristic(image_path: Path, classes: Sequence[str]) -> List[Detection]:
    image = Image.open(image_path).convert("RGB")
    original_width, original_height = image.size
    thumb = image.copy()
    thumb.thumbnail((640, 640))
    width, height = thumb.size
    pixels = thumb.load()

    corners = [
        pixels[0, 0],
        pixels[width - 1, 0],
        pixels[0, height - 1],
        pixels[width - 1, height - 1],
    ]
    background = tuple(int(sum(color[channel] for color in corners) / len(corners)) for channel in range(3))
    threshold = 45
    min_x, min_y = width, height
    max_x, max_y = 0, 0
    changed = 0

    for y in range(height):
        for x in range(width):
            pixel = pixels[x, y]
            diff = sum(abs(int(pixel[channel]) - int(background[channel])) for channel in range(3))
            if diff > threshold:
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                max_x = max(max_x, x)
                max_y = max(max_y, y)
                changed += 1

    if changed < max(20, width * height * 0.002):
        return []

    scale_x = original_width / width
    scale_y = original_height / height
    box = [min_x * scale_x, min_y * scale_y, max_x * scale_x, max_y * scale_y]
    label = classes[0] if classes else "object"
    confidence = min(0.98, 0.45 + changed / float(width * height))
    return [Detection(label=label, confidence=round(confidence, 4), box=[round(v, 2) for v in box])]


def _predict_with_onnx_yolo(
    model_path: Path,
    image_path: Path,
    classes: Sequence[str],
    confidence_threshold: float,
) -> List[Detection]:
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    _, _, input_height, input_width = session.get_inputs()[0].shape
    input_height = int(input_height or 640)
    input_width = int(input_width or 640)

    image = Image.open(image_path).convert("RGB")
    original_width, original_height = image.size
    resized = image.resize((input_width, input_height))
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[None, ...]
    outputs = session.run(None, {input_name: tensor})
    prediction = outputs[0]
    if prediction.ndim == 3 and prediction.shape[1] < prediction.shape[2]:
        prediction = np.transpose(prediction, (0, 2, 1))
    rows = prediction[0]

    candidates: List[Tuple[List[float], float, int]] = []
    for row in rows:
        scores = row[4:]
        if scores.size == 0:
            continue
        class_id = int(np.argmax(scores))
        confidence = float(scores[class_id])
        if confidence < confidence_threshold:
            continue
        cx, cy, width, height = row[:4]
        x1 = (cx - width / 2) * original_width / input_width
        y1 = (cy - height / 2) * original_height / input_height
        x2 = (cx + width / 2) * original_width / input_width
        y2 = (cy + height / 2) * original_height / input_height
        candidates.append(([float(x1), float(y1), float(x2), float(y2)], confidence, class_id))

    kept = _nms(candidates, iou_threshold=0.45)[:50]
    detections = []
    for box, confidence, class_id in kept:
        label = classes[class_id] if 0 <= class_id < len(classes) else f"class_{class_id}"
        detections.append(
            Detection(
                label=label,
                confidence=round(confidence, 4),
                box=[round(max(0.0, value), 2) for value in box],
            )
        )
    return detections


def _nms(
    candidates: Sequence[Tuple[List[float], float, int]],
    iou_threshold: float,
) -> List[Tuple[List[float], float, int]]:
    sorted_candidates = sorted(candidates, key=lambda item: item[1], reverse=True)
    kept: List[Tuple[List[float], float, int]] = []
    while sorted_candidates:
        best = sorted_candidates.pop(0)
        kept.append(best)
        sorted_candidates = [
            item for item in sorted_candidates if item[2] != best[2] or _iou(best[0], item[0]) < iou_threshold
        ]
    return kept


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def _draw_detections(image_path: Path, detections: Sequence[Detection], output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        draw.rectangle((x1, y1, x2, y2), outline=(0, 180, 90), width=3)
        label = f"{detection.label} {detection.confidence:.2f}"
        text_box = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle(text_box, fill=(0, 180, 90))
        draw.text((x1, y1), label, fill=(255, 255, 255), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=92)
