"""FastAPI application for image prediction and model retraining."""
from __future__ import annotations

import csv
import json
import logging
import threading
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .data_cleaning import is_valid_image_bytes
from .model import MODELS_DIR, ROOT
from .prediction import get_model, predict
from .preprocessing import count_images, save_upload
from .retrain import UPLOAD_DIR, read_state, retrain_from_uploads, should_retrain

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_UPLOAD_FILES = 200
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

app = FastAPI(
    title="Plant Disease Classifier",
    description="Image classification, dataset insights, and model retraining.",
    version="1.0.0",
)

_retrain_lock = threading.Lock()
_retrain_status: dict[str, object] = {"state": "idle", "started_at": None, "error": None}


def _class_names() -> list[str]:
    path = MODELS_DIR / "class_names.json"
    if not path.is_file():
        raise HTTPException(status_code=503, detail="Model class labels are missing.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    try:
        get_model()
    except Exception as exc:
        logger.exception("Model health check failed")
        raise HTTPException(status_code=503, detail="Model is unavailable.") from exc
    return {"status": "ok", "model_loaded": True}


@app.post("/api/predict")
async def predict_image(file: UploadFile = File(...)) -> dict:
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Upload a JPG, JPEG, PNG, or BMP image.")
    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 12 MB limit.")
    valid, reason = is_valid_image_bytes(content)
    if not valid:
        raise HTTPException(status_code=400, detail=f"Invalid image: {reason}")
    try:
        return await run_in_threadpool(predict, content)
    except Exception as exc:
        logger.exception("Image prediction failed")
        raise HTTPException(status_code=503, detail="Prediction failed; check model availability.") from exc


@app.get("/api/insights")
def insights() -> dict:
    classes = _class_names()
    train_dir = ROOT / "data" / "train"
    image_counts: dict[str, int] = {}
    if train_dir.is_dir():
        for folder in train_dir.iterdir():
            if folder.is_dir() and folder.name in classes:
                image_counts[folder.name] = count_images(folder)

    source_label = "Original training images (data/train)"
    if not any(image_counts.values()):
        image_counts.clear()
        archive_dir = ROOT / "data" / "retrain_archive"
        if archive_dir.is_dir():
            for batch_dir in archive_dir.iterdir():
                if not batch_dir.is_dir():
                    continue
                for folder in batch_dir.iterdir():
                    if folder.is_dir() and folder.name in classes:
                        image_counts[folder.name] = (
                            image_counts.get(folder.name, 0) + count_images(folder)
                        )
        source_label = (
            "Archived labeled retraining images (data/retrain_archive)"
            if any(image_counts.values())
            else "No labeled image folders found"
        )

    class_counts = [
        {"class": class_name, "count": count}
        for class_name, count in image_counts.items()
    ]
    class_counts.sort(key=lambda item: (-item["count"], item["class"]))

    crop_counts: dict[str, int] = {}
    condition_counts: dict[str, int] = {}
    health_counts = {"Healthy": 0, "Diseased": 0}
    for item in class_counts:
        crop, _, condition = item["class"].partition("___")
        crop_counts[crop] = crop_counts.get(crop, 0) + item["count"]
        condition_counts[condition or "Unknown"] = (
            condition_counts.get(condition or "Unknown", 0) + item["count"]
        )
        health_status = "Healthy" if condition.lower() == "healthy" else "Diseased"
        health_counts[health_status] += item["count"]

    experiments = []
    results_file = MODELS_DIR / "experiment_results.csv"
    if results_file.is_file():
        with results_file.open(newline="", encoding="utf-8") as csv_file:
            for row in csv.DictReader(csv_file):
                experiments.append({
                    "name": row.get("experiment", ""),
                    "test_accuracy": _number_or_none(row.get("test_accuracy")),
                    "test_f1_macro": _number_or_none(row.get("test_f1_macro")),
                })

    return {
        "total_images": sum(item["count"] for item in class_counts),
        "supported_classes": len(classes),
        "data_source": source_label,
        "class_counts": class_counts,
        "crop_counts": [{"name": key, "count": value} for key, value in
                        sorted(crop_counts.items(), key=lambda item: (-item[1], item[0]))],
        "condition_counts": [{"name": key, "count": value} for key, value in
                             sorted(condition_counts.items(), key=lambda item: (-item[1], item[0]))],
        "health_counts": [{"name": key, "count": value} for key, value in health_counts.items()],
        "experiments": experiments,
    }


def _number_or_none(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


@app.get("/api/retraining")
def retraining_status() -> dict:
    with _retrain_lock:
        status = dict(_retrain_status)
    pending = count_images(UPLOAD_DIR) if UPLOAD_DIR.is_dir() else 0
    should, reason = should_retrain(UPLOAD_DIR)
    try:
        state = read_state()
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not read retraining history")
        raise HTTPException(status_code=503, detail="Retraining history is unavailable.")
    return {
        **status,
        "pending_images": pending,
        "trigger_recommended": should,
        "trigger_reason": reason,
        "last_retrain": state.get("last_retrain"),
        "history": state.get("history", []),
    }


@app.post("/api/uploads")
async def upload_training_images(
    files: list[UploadFile] = File(...),
    labels: list[str] = Form(...),
) -> dict:
    if not files or len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {MAX_UPLOAD_FILES} images.")
    if len(files) != len(labels):
        raise HTTPException(status_code=400, detail="Each image must have one matching class label.")

    known_classes = set(_class_names())
    validated: list[tuple[str, str, bytes]] = []
    total_bytes = 0
    for upload, label in zip(files, labels):
        if label not in known_classes:
            raise HTTPException(status_code=400, detail=f"Unknown model class: {label}")
        extension = Path(upload.filename or "").suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=415, detail=f"Unsupported image type: {upload.filename}")
        content = await upload.read(MAX_IMAGE_BYTES + 1)
        if len(content) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"Image exceeds the 12 MB limit: {upload.filename}")
        total_bytes += len(content)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Bulk upload exceeds the 100 MB total limit.")
        valid, reason = is_valid_image_bytes(content)
        if not valid:
            raise HTTPException(status_code=400, detail=f"Invalid image {upload.filename}: {reason}")
        validated.append((label, extension, content))

    with _retrain_lock:
        if _retrain_status["state"] == "running":
            raise HTTPException(status_code=409, detail="Uploads are disabled while retraining is running.")
        for label, extension, content in validated:
            save_upload(UPLOAD_DIR, label, f"{uuid.uuid4().hex}{extension}", content)

    return {"uploaded": len(validated), "pending_images": count_images(UPLOAD_DIR)}


def _run_retraining(epochs: int) -> None:
    try:
        report = retrain_from_uploads(UPLOAD_DIR, epochs=epochs)
        get_model(reload=True)
    except Exception as exc:
        logger.exception("Retraining failed")
        with _retrain_lock:
            _retrain_status.update(state="failed", error=str(exc))
        return
    with _retrain_lock:
        _retrain_status.update(state="completed", error=None, report=report)


@app.post("/api/retrain", status_code=202)
def start_retraining(background_tasks: BackgroundTasks, epochs: int = 3) -> dict:
    if not 1 <= epochs <= 20:
        raise HTTPException(status_code=422, detail="Epochs must be between 1 and 20.")
    if not UPLOAD_DIR.is_dir() or count_images(UPLOAD_DIR) == 0:
        raise HTTPException(status_code=400, detail="Upload labeled images before retraining.")
    with _retrain_lock:
        if _retrain_status["state"] == "running":
            raise HTTPException(status_code=409, detail="Retraining is already in progress.")
        _retrain_status.update(state="running", started_at=datetime.now().isoformat(), error=None)
    background_tasks.add_task(_run_retraining, epochs)
    return {"message": "Retraining started.", "state": "running"}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
