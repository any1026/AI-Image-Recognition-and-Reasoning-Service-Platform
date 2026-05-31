# API Reference

Base URL: `http://localhost:8000`

## Health

`GET /api/health`

Returns service health.

## Dataset Flow

`POST /api/datasets`

Creates a dataset metadata record and storage directories.

```json
{
  "name": "factory-defect-demo",
  "task_type": "detection",
  "classes": ["defect"],
  "train_ratio": 0.8
}
```

`POST /api/datasets/{dataset_id}/files`

Multipart upload. Use field name `images` for images and `labels` for YOLO label files.

`POST /api/datasets/{dataset_id}/scan`

Counts images, labels, missing labels, and class metadata.

`POST /api/datasets/{dataset_id}/split`

Creates YOLO-style `images/train`, `images/val`, `labels/train`, `labels/val`, `manifest.csv`, and `data.yaml`.

## Training

`POST /api/experiments`

Creates an experiment and starts training in a FastAPI background task.

```json
{
  "dataset_id": "DATASET_ID",
  "name": "yolov8n-baseline",
  "model_type": "yolov8",
  "model_size": "n",
  "epochs": 10,
  "image_size": 640,
  "batch_size": 8,
  "device": "cpu",
  "dry_run": true
}
```

Set `dry_run` to `false` after installing `requirements-train.txt` to launch real YOLOv8 training and ONNX export.

## Inference

`POST /api/experiments/{experiment_id}/infer`

Multipart upload with field name `image`. Returns detection labels, confidence, bounding boxes, latency, and visualization path.
