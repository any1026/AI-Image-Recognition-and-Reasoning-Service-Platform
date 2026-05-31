# Project Workflow

## 1. Prepare Dataset

Images are stored under `data/raw/{dataset_id}/images`; labels are stored under `data/raw/{dataset_id}/labels`.

For detection, labels follow YOLO text format:

```text
class_id center_x center_y width height
```

Coordinates are normalized to `[0, 1]`.

## 2. Scan and Split

Scanning validates image and label counts. Splitting creates:

- `data/processed/{dataset_id}/images/train`
- `data/processed/{dataset_id}/images/val`
- `data/processed/{dataset_id}/labels/train`
- `data/processed/{dataset_id}/labels/val`
- `data/processed/{dataset_id}/manifest.csv`
- `data/processed/{dataset_id}/data.yaml`

`data.yaml` can be used directly by Ultralytics YOLOv8.

## 3. Train and Export

The service supports two modes:

- `dry_run=true`: creates deterministic metrics and placeholder artifacts for quick demos.
- `dry_run=false`: uses Ultralytics YOLOv8, evaluates metrics, and exports ONNX.

Install full training dependencies with:

```powershell
py -m pip install -r requirements-train.txt
```

## 4. Inference

When a valid ONNX model exists, inference uses ONNX Runtime with a YOLOv8-style output parser. When no model is available, the service falls back to a simple image-difference detector so the upload, result JSON, and visualization flow remain testable.
