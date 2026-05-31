from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from backend.app.schemas import (
    DatasetCreate,
    DatasetRead,
    DatasetScanResult,
    ExperimentRead,
    InferenceResult,
    SplitResult,
    TrainingRequest,
)
from backend.app.services.datasets import (
    create_dataset,
    get_dataset,
    list_datasets,
    prepare_dataset_split,
    save_dataset_uploads,
    scan_dataset,
)
from backend.app.services.inference import infer_uploaded_image
from backend.app.services.training import create_experiment, get_experiment, list_experiments, run_training_job


router = APIRouter(prefix="/api")


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.post("/datasets", response_model=DatasetRead)
def api_create_dataset(payload: DatasetCreate) -> DatasetRead:
    return create_dataset(payload)


@router.get("/datasets", response_model=List[DatasetRead])
def api_list_datasets() -> List[DatasetRead]:
    return list_datasets()


@router.get("/datasets/{dataset_id}", response_model=DatasetRead)
def api_get_dataset(dataset_id: str) -> DatasetRead:
    try:
        return get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/files")
async def api_upload_dataset_files(
    dataset_id: str,
    images: List[UploadFile] = File(...),
    labels: Optional[List[UploadFile]] = File(default=None),
) -> dict:
    try:
        image_payloads = [(file.filename or "image", await file.read()) for file in images]
        label_payloads = [(file.filename or "label", await file.read()) for file in labels or []]
        return save_dataset_uploads(dataset_id, image_payloads, label_payloads)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/scan", response_model=DatasetScanResult)
def api_scan_dataset(dataset_id: str) -> DatasetScanResult:
    try:
        stats = scan_dataset(dataset_id)
        return DatasetScanResult(dataset=get_dataset(dataset_id), stats=stats)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/split", response_model=SplitResult)
def api_split_dataset(dataset_id: str, seed: int = 42) -> SplitResult:
    try:
        return prepare_dataset_split(dataset_id, seed=seed)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/experiments", response_model=ExperimentRead)
def api_create_experiment(payload: TrainingRequest, background_tasks: BackgroundTasks) -> ExperimentRead:
    try:
        experiment = create_experiment(payload)
        background_tasks.add_task(run_training_job, experiment.id)
        return experiment
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/experiments", response_model=List[ExperimentRead])
def api_list_experiments(dataset_id: Optional[str] = None) -> List[ExperimentRead]:
    return list_experiments(dataset_id=dataset_id)


@router.get("/experiments/{experiment_id}", response_model=ExperimentRead)
def api_get_experiment(experiment_id: str) -> ExperimentRead:
    try:
        return get_experiment(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/experiments/{experiment_id}/infer", response_model=InferenceResult)
async def api_infer(
    experiment_id: str,
    image: UploadFile = File(...),
    confidence_threshold: float = 0.25,
) -> InferenceResult:
    try:
        content = await image.read()
        return infer_uploaded_image(
            experiment_id,
            image.filename or "image.jpg",
            content,
            confidence_threshold=confidence_threshold,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
