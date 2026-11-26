"""Retraining pipeline + retraining triggers.

Pipeline:  uploaded images -> (saved to disk) -> preprocessing/remapping -> fine-tune the
existing custom model -> evaluate -> back-up old model -> save new model -> archive uploads.

Triggers (any of them can start a retraining run):
  1. Manual   - the "Retrain" button in the UI / `POST /retrain` calls retrain_from_uploads().
  2. Volume   - should_retrain() returns True once >= `min_new_images` new images are pending.
  3. Drift    - should_retrain(monitored_accuracy=...) returns True if live accuracy < floor.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

if __package__:
    from .model import (
        MODELS_DIR, MODEL_NAME, ROOT, compile_model, evaluate_model,
        load_artifacts, retrain_model, save_artifacts
    )
    from .data_cleaning import sanitize_upload_dir
    from .preprocessing import BATCH_SIZE, IMG_SIZE, count_images, load_uploaded_dataset, _make_ds
else:
    from model import (
        MODELS_DIR, MODEL_NAME, ROOT, compile_model, evaluate_model,
        load_artifacts, retrain_model, save_artifacts
    )
    from data_cleaning import sanitize_upload_dir
    from preprocessing import BATCH_SIZE, IMG_SIZE, count_images, load_uploaded_dataset, _make_ds

UPLOAD_DIR = ROOT / "data" / "uploads"
ARCHIVE_DIR = ROOT / "data" / "retrain_archive"
STATE_FILE = MODELS_DIR / "retrain_state.json"


def read_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"last_retrain": None, "history": []}


def should_retrain(upload_dir=UPLOAD_DIR, min_new_images: int = 50,
                   monitored_accuracy: float | None = None, accuracy_floor: float = 0.85):
    """Automatic retraining trigger. Returns (bool, reason)."""
    pending = count_images(upload_dir) if Path(upload_dir).exists() else 0
    if monitored_accuracy is not None and monitored_accuracy < accuracy_floor and pending > 0:
        return True, f"live accuracy {monitored_accuracy:.2%} fell below floor {accuracy_floor:.0%}"
    if pending >= min_new_images:
        return True, f"{pending} pending images >= threshold {min_new_images}"
    return False, f"only {pending}/{min_new_images} pending images"


def retrain_from_uploads(upload_dir=UPLOAD_DIR, models_dir=MODELS_DIR, replay_dir=None,
                         replay_batches: int = 40, epochs: int = 3, lr: float = 1e-5,
                         unfreeze_layers: int = 20, img_size=IMG_SIZE, batch_size=BATCH_SIZE) -> dict:
    """Fine-tune the saved model on uploaded data. Returns a report dict."""
    upload_dir, models_dir = Path(upload_dir), Path(models_dir)
    model, class_names = load_artifacts(models_dir)

    # data cleaning of the uploaded files (corrupt images / exact duplicates -> quarantine)
    cleaning = sanitize_upload_dir(upload_dir, ROOT / "data" / "quarantine")

    train_ds, val_ds, n_images = load_uploaded_dataset(upload_dir, class_names, img_size, batch_size)

    if replay_dir is not None:  # mix in old data to limit catastrophic forgetting
        replay = _make_ds(replay_dir, class_names, img_size, batch_size, True).take(replay_batches)
        train_ds = train_ds.concatenate(replay).shuffle(256)

    report = {"timestamp": datetime.now().isoformat(timespec="seconds"), "n_new_images": n_images,
              "upload_cleaning": cleaning}

    if val_ds is not None:
        compile_model(model, lr)
        report["before"] = evaluate_model(model, val_ds)

    history = retrain_model(model, train_ds, val_ds, epochs=epochs, lr=lr, unfreeze_layers=unfreeze_layers)
    report["epochs_run"] = len(history.history["loss"])
    if val_ds is not None:
        report["after"] = evaluate_model(model, val_ds)

    # back up previous model, then save the new one under the same name
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = models_dir / "archive"
    backup_dir.mkdir(exist_ok=True)
    old = models_dir / f"{MODEL_NAME}.keras"
    if old.exists():
        shutil.copy2(old, backup_dir / f"{MODEL_NAME}_{stamp}.keras")
    save_artifacts(model, class_names, models_dir)

    # archive consumed uploads (acts as our simple "database" of retraining data)
    dest = ARCHIVE_DIR / stamp
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(upload_dir, dest)
    for child in upload_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        elif child.name != ".gitkeep":
            child.unlink()

    state = read_state()
    state["last_retrain"] = report["timestamp"]
    state["history"].append(report)
    STATE_FILE.write_text(json.dumps(state, indent=2))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Retrain the plant disease model on uploaded data")
    ap.add_argument("--upload-dir", default=str(UPLOAD_DIR))
    ap.add_argument("--replay-dir", default=None, help="original train folder to mix in")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--min-new-images", type=int, default=50)
    ap.add_argument("--force", action="store_true", help="ignore the volume trigger")
    a = ap.parse_args()
    go, why = should_retrain(a.upload_dir, a.min_new_images)
    print(f"Trigger check: {go} ({why})")
    if go or a.force:
        print(json.dumps(retrain_from_uploads(a.upload_dir, replay_dir=a.replay_dir, epochs=a.epochs), indent=2))
